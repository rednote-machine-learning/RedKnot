"""Actual per-process page ownership plus a synchronized CP residency directory.

Remote directory entries describe peer-owned storage; they are never tensors
and cannot be borrowed locally. This first native CP path reuses a page only
when every participating rank already owns its real replica. Missing replicas
fall back to native compute; no unimplemented RPC is reported as a transfer.
"""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict

from ..model import PhysicalPageKey, digest
from ..pages import PageError


def _plain(value):
    if isinstance(value, Mapping):return {k:_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(v) for v in value]
    return value


class CPPageStore:
    def __init__(self, store, *, group):
        import torch.distributed as dist
        if not dist.is_initialized():raise PageError('An initialized real CP group is required')
        self.store, self.group, self.allocator = store, group, store.allocator
        self.rank, self.world_size = dist.get_rank(group), dist.get_world_size(group)
        if set(self.allocator.snapshot()['by_rank']) != set(range(self.world_size)):
            raise PageError('One explicit physical-page budget per actual CP rank required')
        if any(row['rank']!=self.rank for row in store.inventory()):
            raise PageError('A CP process may only own tensors on its local rank')
        self._directory = {}
        self._synced_local_keys = set()
        self._private_retirements = {}
        self.directory_generation = 0
        self.metadata_operations = []

    def __getattr__(self, name):
        return getattr(self.store, name)

    def _local(self, rank):
        if rank != self.rank:raise PageError('Remote CP residency is metadata, not local tensor storage')

    def publish_tensor(self, rank, *args, **kwargs):
        self._local(rank);return self.store.publish_tensor(rank,*args,**kwargs)

    def adopt_reserved_tensor(self, rank, *args, **kwargs):
        self._local(rank);return self.store.adopt_reserved_tensor(rank,*args,**kwargs)

    @contextmanager
    def borrow(self, lease):
        self._local(lease.rank)
        with self.store.borrow(lease) as values:yield values

    def write(self, manager, plan, modifier):
        self._local(plan.rank);return self.store.write(manager,plan,modifier)

    def cleanup_write(self, manager, plan):
        self._local(plan.rank);return self.store.cleanup_write(manager,plan)

    def copy_transfer(self, plan, source=None):
        raise PageError('Native CP peer-copy RPC is not installed; require ready local replicas or compute')

    def cleanup_transfer(self, plan, source=None, error=None):
        raise PageError('No CP peer copy was issued by this store')

    def synchronize_directory(self):
        """Incrementally collect newly published READY handles and sync delta across CP ranks."""
        import torch.distributed as dist
        local_delta=[]
        payloads=getattr(self.store,'_payloads',None)
        if payloads is not None:
            for (rank,key),page in list(payloads.items()):
                if rank!=self.rank:raise PageError('Foreign payload found in a local CP store')
                if key in self._synced_local_keys:continue
                resident=self.allocator.peek(self.rank,key)
                if resident is None:continue
                if resident.backend_handle!=page.handle:
                    raise PageError('Directory does not describe its actual local allocation')
                nbytes=page.tensor.untyped_storage().nbytes()
                if resident.nbytes!=nbytes:
                    raise PageError('Directory does not describe its actual local allocation')
                local_delta.append(dict(rank=self.rank,key=asdict(key),handle=page.handle,
                    physical_nbytes=nbytes,device=str(page.tensor.device),
                    producer_receipt=dict(backend_kind=resident.receipt.get('backend_kind'))))
        else:
            for row in self.store.inventory():
                if row['rank']!=self.rank:raise PageError('Foreign payload found in a local CP store')
                key=PhysicalPageKey(**row['key'])
                if key in self._synced_local_keys:continue
                resident=self.allocator.peek(self.rank,key)
                if resident is None or row.get('state')=='RETIRING':continue
                if resident.backend_handle!=row['handle'] or resident.nbytes!=row['physical_nbytes']:
                    raise PageError('Directory does not describe its actual local allocation')
                local_delta.append(dict(rank=self.rank,key=row['key'],handle=row['handle'],
                    physical_nbytes=row['physical_nbytes'],device=row.get('device'),
                    producer_receipt=dict(backend_kind=resident.receipt.get('backend_kind'))))
        packets=[None]*self.world_size
        dist.all_gather_object(packets,local_delta,group=metadata_group(self.group))
        if not any(packets):
            self.directory_generation+=1
            return dict(operation='CP_page_directory_all_gather',generation=self.directory_generation,
                        CP_rank=self.rank,CP_world_size=self.world_size,
                        local_delta_pages=0,
                        local_owned_READY_pages=len(self._synced_local_keys),
                        peer_directory_entries=len(self._directory)-len(self._synced_local_keys),
                        allocated_or_copied_tensor_bytes=0,actual_metadata_collective=True)
        for rank,rows in enumerate(packets):
            for row in rows:
                key=PhysicalPageKey(**row['key'])
                identity=rank,key
                if row['rank']!=rank:
                    raise PageError('CP directory duplicated or mislabeled an owner')
                producer=row['producer_receipt']
                if (producer.get('backend_kind') not in ('cpu_fixture','real_backend')
                        or not row['handle'] or type(row['physical_nbytes']) is not int
                        or row['physical_nbytes']<=0):
                    raise PageError('Peer READY entry lacks actual allocation provenance')
                prev=self._directory.get(identity)
                if prev is not None and prev['handle']!=row['handle']:
                    raise PageError('CP directory duplicated or mislabeled an owner')
                self._directory[identity]=row
                if rank==self.rank:
                    self._synced_local_keys.add(key)
                    continue
                existing=self.allocator.peek(rank,key)
                if existing is not None:
                    if existing.backend_handle!=row['handle'] or existing.nbytes!=row['physical_nbytes']:
                        raise PageError('Peer replaced immutable storage under the same physical key')
                    continue
                reservation=self.allocator.reserve(rank,key,row['physical_nbytes'])
                self.allocator.mark_ready(reservation,row['handle'],dict(
                    backend_kind=producer['backend_kind'],operation='CP_peer_residency_directory',
                    actual_tensor_operation=False,actual_GPU_operation=False,
                    peer_actual_producer_receipt=producer,owner_rank=rank,
                    owner_backend_handle=row['handle'],remote_directory_only=True))
        self.directory_generation+=1
        receipt=dict(operation='CP_page_directory_all_gather',generation=self.directory_generation,
                     CP_rank=self.rank,CP_world_size=self.world_size,
                     local_delta_pages=len(local_delta),
                     local_owned_READY_pages=len(self._synced_local_keys),
                     peer_directory_entries=len(self._directory)-len(self._synced_local_keys),
                     allocated_or_copied_tensor_bytes=0,actual_metadata_collective=True)
        self.metadata_operations.append(receipt)
        return receipt

    def all_ranks_ready(self, keys):
        keys=tuple(keys)
        if not keys:
            return False
        directory=self._directory
        pairs=[]
        for rank in range(self.world_size):
            for key in keys:
                entry=directory.get((rank,key))
                if entry is None:
                    return False
                pairs.append((rank,key,entry['handle']))
        if hasattr(self.allocator,'all_ready_handles'):
            return self.allocator.all_ready_handles(pairs)
        for rank,key,handle in pairs:
            res=self.allocator.peek(rank,key)
            if res is None or res.backend_handle!=handle:
                return False
        return True

    def rank_ready(self, owner_rank, keys):
        keys=tuple(keys)
        if not keys:
            return False
        directory=self._directory
        pairs=[]
        for key in keys:
            entry=directory.get((owner_rank,key))
            if entry is None:
                return False
            pairs.append((owner_rank,key,entry['handle']))
        if hasattr(self.allocator,'all_ready_handles'):
            return self.allocator.all_ready_handles(pairs)
        for rank,key,handle in pairs:
            res=self.allocator.peek(rank,key)
            if res is None or res.backend_handle!=handle:
                return False
        return True

    def evict(self, plan):
        """Collectively retire a rank's real allocation, then ACK directory views.

        All ranks call with the same owner/key/handle set; their local metadata
        plan IDs may differ. Actual storage expiry is observed only by its owner.
        A pending owner retirement preserves every rank's capacity until retry.
        """
        import torch.distributed as dist
        signature=digest(dict(rank=plan.rank,pages=[dict(key=asdict(r.key),
            handle=r.backend_handle,nbytes=r.nbytes) for r in plan.residencies]))
        signatures=[None]*self.world_size
        dist.all_gather_object(signatures,signature,group=metadata_group(self.group))
        if len(set(signatures))!=1:
            raise PageError('CP eviction participants selected different physical pages')
        message=[None]
        if self.rank==plan.rank:
            try:
                result=self.store.evict(plan)
                if isinstance(result,dict):
                    message[0]=dict(status='pending',receipt=_plain(result),signature=signature)
                else:
                    message[0]=dict(status='released',receipt=_plain(result.receipt),signature=signature)
            except BaseException as error:
                message[0]=dict(status='failed',error=type(error).__name__+': '+str(error),signature=signature)
        owner_world=dist.get_global_rank(self.group,plan.rank) if self.group is not None else plan.rank
        dist.broadcast_object_list(message,src=owner_world,group=metadata_group(self.group))
        proof=message[0]
        if proof['status']=='failed':raise PageError(proof['error'])
        if proof['signature']!=signature:raise PageError('CP physical release proof has another page set')
        if proof['status']=='pending':return proof['receipt']
        if self.rank!=plan.rank:
            result=self.allocator.acknowledge_eviction(plan.plan_id,dict(
                backend_kind=proof['receipt']['backend_kind'],operation='CP_peer_actual_release_ACK',
                remote_directory_only=True,owner_rank=plan.rank,owner_release_proof=proof['receipt'],
                physical_page_signature=signature,actual_tensor_operation=False))
        for r in plan.residencies:
            self._directory.pop((plan.rank,r.key),None)
            if plan.rank==self.rank:self._synced_local_keys.discard(r.key)
        return result

    def retire_private_keys(self, request_id, local_private_keys):
        """Collectively clean every real private replica, preserving retries."""
        import gc
        import torch.distributed as dist
        local_keys=set(local_private_keys)
        payloads=getattr(self.store,'_payloads',None)
        if payloads is not None:
            present_local=tuple(sorted(k for k in local_keys if (self.rank,k) in payloads))
        else:
            present_local=tuple(sorted(
                PhysicalPageKey(**row['key']) for row in self.store.inventory()
                if PhysicalPageKey(**row['key']) in local_keys
            ))
        # Fast parallel path for private CoW pages that were never synced into
        # peer directories: each rank directly retires its own local private
        # pages without serializing 8 rounds of cross-rank Gloo broadcasts.
        # Preserve pending local plans across retries (even after _payloads
        # popped the retiring key) and always reach all_gather_object so no
        # peer rank can hang on a rank-local error.
        unsynced_local=tuple(k for k in present_local if k not in self._synced_local_keys)
        synced_local=tuple(k for k in present_local if k in self._synced_local_keys)
        released_bytes=0
        local_pending=False
        local_error=None
        pending=self._private_retirements.setdefault(request_id,{})
        existing_local_plan=pending.get(('local',self.rank))
        if existing_local_plan is not None or unsynced_local:
            try:
                plan=existing_local_plan
                if plan is None:
                    plan=self.allocator.evict_keys(self.rank,unsynced_local)
                    pending['local',self.rank]=plan
                res=self.store.evict(plan)
                if isinstance(res,dict):
                    gc.collect(0)
                    res=self.store.evict(plan)
                if isinstance(res,dict):
                    local_pending=True
                else:
                    released_bytes+=plan.nbytes
                    pending.pop(('local',self.rank),None)
            except BaseException as exc:
                local_error=type(exc).__name__+': '+str(exc)
        rows=[dict(key=asdict(k)) for k in synced_local]
        pending_synced=tuple(sorted(o for o in pending if isinstance(o,int)))
        packets=[None]*self.world_size
        dist.all_gather_object(
            packets,(rows,local_pending,local_error,pending_synced),group=metadata_group(self.group),
        )
        errors=[(owner,err) for owner,(_,_,err,_) in enumerate(packets) if err]
        waiting=[owner for owner,(_,lp,_,_) in enumerate(packets) if lp]
        candidate_owners=sorted(
            {owner for owner in range(self.world_size) if packets[owner][0]}
            |{o for _,_,_,po in packets for o in po}
        )
        if candidate_owners:
            # Build all synchronized eviction plans first and exchange per-rank
            # plan errors collectively before entering self.evict(plan) so a
            # single-rank PageError (e.g. peer-only pin) never hangs peer ranks.
            plan_errors={}
            for owner in candidate_owners:
                plan=pending.get(owner)
                if plan is None:
                    owner_rows=packets[owner][0]
                    keys=tuple(sorted(PhysicalPageKey(**r['key']) for r in owner_rows))
                    if not keys:
                        plan_errors[owner]='PageError: missing keys for pending synced retirement'
                        continue
                    try:
                        plan=self.allocator.evict_keys(owner,keys)
                        pending[owner]=plan
                    except BaseException as exc:
                        plan_errors[owner]=type(exc).__name__+': '+str(exc)
            all_plan_errors=[None]*self.world_size
            dist.all_gather_object(all_plan_errors,plan_errors,group=metadata_group(self.group))
            failed_owners={}
            for peer_rank,peer_errs in enumerate(all_plan_errors):
                for owner,err in peer_errs.items():
                    failed_owners.setdefault(owner,[]).append((peer_rank,err))
            for owner in candidate_owners:
                if owner in failed_owners:
                    errors.append((owner,failed_owners[owner]))
                    continue
                plan=pending[owner]
                try:
                    result=self.evict(plan)
                except BaseException as exc:
                    errors.append((owner,type(exc).__name__+': '+str(exc)))
                    continue
                if isinstance(result,dict):
                    if owner not in waiting:waiting.append(owner)
                else:
                    released_bytes+=plan.nbytes;del pending[owner]
        if errors:
            raise PageError('CP private retirement failed for '+str(request_id)+' '+str(errors))
        if waiting:
            raise PageError('CP private retirement pending for '+str(request_id)+' ranks '+str(waiting))
        self._private_retirements.pop(request_id,None)
        return dict(request_id=request_id,retired_payload_bytes=released_bytes,
                    actual_owner_release_proofs=True,reserved_pool_release_claim=False)

    def release_request(self, manager, request_id):
        """Release owner pins, then use collective physical cleanup, not base LRU."""
        import torch.distributed as dist
        released=None;error=None
        try:released=manager.release_request(request_id)
        except BaseException as exc:error=type(exc).__name__+': '+str(exc)
        errors=[None]*self.world_size
        dist.all_gather_object(errors,error,group=metadata_group(self.group))
        if any(e is not None for e in errors):
            raise PageError('CP owner release is not quiescent: '+str(errors))
        self.retire_private_keys(request_id,released.private_keys)
        return released

    def release_requests_batch(self, manager_uid_pairs):
        """Release multiple request managers and retire their rank-local CoW keys in ONE collective."""
        import gc
        import torch.distributed as dist
        pairs=list(manager_uid_pairs)
        if not pairs:
            return []
        if len(pairs)==1:
            uid,manager=pairs[0]
            return [self.release_request(manager,uid)]
        released_list=[]
        all_priv_keys=[]
        rel_errors=[]
        for uid,manager in pairs:
            try:
                rel=manager.release_request(uid)
                released_list.append((uid,rel))
                all_priv_keys.extend(rel.private_keys)
            except BaseException as exc:
                rel_errors.append((uid,type(exc).__name__+': '+str(exc)))
        payloads=getattr(self.store,'_payloads',None)
        local_keys=set(all_priv_keys)
        if payloads is not None:
            present_local=tuple(sorted(k for k in local_keys if (self.rank,k) in payloads))
        else:
            present_local=tuple(sorted(
                PhysicalPageKey(**row['key']) for row in self.store.inventory()
                if PhysicalPageKey(**row['key']) in local_keys
            ))
        unsynced_local=tuple(k for k in present_local if k not in self._synced_local_keys)
        synced_local=tuple(k for k in present_local if k in self._synced_local_keys)
        local_pending=False
        local_error=None
        if not rel_errors and unsynced_local:
            try:
                plan=self.allocator.evict_keys(self.rank,unsynced_local)
                res=self.store.evict(plan)
                if isinstance(res,dict):
                    gc.collect(0)
                    res=self.store.evict(plan)
                if isinstance(res,dict):
                    local_pending=True
            except BaseException as exc:
                local_error=type(exc).__name__+': '+str(exc)
        packets=[None]*self.world_size
        dist.all_gather_object(
            packets,
            (bool(rel_errors),rel_errors,bool(synced_local),local_pending,local_error),
            group=metadata_group(self.group),
        )
        if any(p[0] for p in packets):
            raise PageError('CP batch owner release is not quiescent: '+str([p[1] for p in packets if p[0]]))
        if any(p[4] for p in packets):
            raise PageError('CP batch private retirement failed: '+str([(r,p[4]) for r,p in enumerate(packets) if p[4]]))
        if any(p[3] for p in packets):
            raise PageError('CP batch private retirement pending on ranks: '+str([r for r,p in enumerate(packets) if p[3]]))
        if any(p[2] for p in packets):
            for uid,rel in released_list:
                synced_for_uid=tuple(k for k in rel.private_keys if k in self._synced_local_keys)
                self.retire_private_keys(uid,synced_for_uid)
        return [rel for _,rel in released_list]

    def inventory(self):
        """Actual local owned allocations only; peer metadata is not storage."""
        return self.store.inventory()

from .control_plane import metadata_group
