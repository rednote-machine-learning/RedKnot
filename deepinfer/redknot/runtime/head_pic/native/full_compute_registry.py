"""Event-bound native deep state for physical decoder-row compaction.

The bank contains actual source SWA raw/normalized rows and global projected
raw / compressed-prenorm rows. It contains no fabricated hidden or FFN result.
Publication and source completion are separate: an in-flight donor never
qualifies a receiver under the completed-request statistics contract.
"""
from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
import gc
from pathlib import Path
import sys
import threading
import time

from ..model import ComponentSpec, PhysicalPageKey, digest
from ..pages import CapacityError, PageError


@dataclass(frozen=True)
class DeepStatePage:
    key: PhysicalPageKey
    kind: str
    layer: int
    material_start: int
    material_end: int
    row_material_positions: tuple
    tokens_per_row: int
    backend_handle: str
    nbytes: int
    producer_event_ref: str
    source_positions: object
    owner_rank: int | None = None


@dataclass(frozen=True)
class DeepStateBundle:
    bundle_id: str
    request_uid: str
    native_request_id: str
    run_id: str
    mechanism_material_key: str
    material_version: str
    material_start: int
    material_end: int
    input_start: int
    input_end: int
    token_ids: tuple
    source_event_ref: str
    pages: list | tuple


def _frame_prompt_len(frame):
    plen = frame.get('prompt_len')
    if plen is not None:
        return int(plen)
    return len(frame.get('input_ids') or ())


def _doc_tokens(frame, doc):
    toks = doc.get('_token_ids')
    if toks is not None:
        return toks if isinstance(toks, tuple) else tuple(toks)
    raw_u32 = doc.get('_token_ids_u32')
    if raw_u32 is not None:
        import array as _arr
        arr = _arr.array('I')
        arr.frombytes(raw_u32)
        toks = tuple(arr)
        doc['_token_ids'] = toks
        return toks
    return tuple(frame['input_ids'][doc['input_start']:doc['input_end']])


def covered(intervals, start, end):
    """Exact interval union; no length threshold or string matching."""
    cursor=start
    for a,z in sorted(intervals):
        if a>cursor:return False
        if z>cursor:cursor=z
        if cursor>=end:return True
    return cursor>=end


class FullComputeRegistry:
    def __init__(self, allocator, store, *, model_id, rank, first_layer,
                 last_layer, window_size, retained_tail_tokens, global_sources,
                 retained_head_tokens=0,
                 cross_run_reuse=True, share_c1_global_raw=True,
                 content_dedup=True, page_rows=128, sharded_capture=False,
                 ssd_dir=None, ssd_idle_ttl_s=1800.0, ssd_quota_bytes=200<<30,
                 device=None):
        if not model_id or not 0<=first_layer<=last_layer:
            raise ValueError('Actual model/deep-layer interval required')
        if type(page_rows) is not int or page_rows<128 or page_rows%128!=0:
            raise ValueError('page_rows must be a positive multiple of 128')
        self.allocator=allocator;self.store=store;self.model_id=model_id;self.rank=rank
        self.first_layer=first_layer;self.last_layer=last_layer
        self.window_size=window_size;self.head=int(retained_head_tokens);self.tail=retained_tail_tokens
        self.global_sources=dict(global_sources)  # actual source layer -> ratio
        self.cross_run_reuse=bool(cross_run_reuse)
        self.share_c1_global_raw=bool(share_c1_global_raw)
        self.content_dedup=bool(content_dedup)
        self.page_rows=int(page_rows)
        self.sharded_capture=bool(sharded_capture)
        self.device=device
        self._bundles={};self._completed={};self._bundle_last_use={};self._bundle_hit_count={}
        self._draining_runs=set();self._pending_eviction_plans={};self._pending_run_evictions={}
        self._logical_step=0;self.events=[]
        self._bundle_page_index={}
        self._state_pages_cache={};self._bundle_keys={};self._bundles_by_key={}
        self._alt_phase_prenorm_cache={}
        self._token_match_cache={}
        self._content_dedup_skipped=0;self._c1_shared_skipped=0
        self._directory_dirty=True
        # Per-rank SSD tier (Layer 1 SSDHBMKVCacheManager + Layer 3 KVLifecycleReaper)
        self.ssd_dir=str(ssd_dir) if ssd_dir else None
        self.ssd_idle_ttl_s=float(ssd_idle_ttl_s)
        self.ssd_quota_bytes=int(ssd_quota_bytes)
        self._ssd_cache=None
        self._ssd_reaper=None
        self._ssd_offloaded={}  # bundle_id -> metadata dict
        self._ssd_by_key={}     # (mech_key, material_version) -> set(bundle_id)
        self._ssd_offload_count=0
        self._ssd_restore_count=0
        self._ssd_gc_deleted_count=0
        self._ssd_io_lock=threading.Lock()
        self._ssd_io_pool=None
        self._ssd_pending_writes={}  # hack_id -> (Future, bundle_id)
        if self.ssd_dir:
            self._init_ssd_tier()

    def _init_ssd_tier(self):
        try:
            repo_root=str(Path(__file__).resolve().parents[5])
            if repo_root not in sys.path:
                sys.path.insert(0,repo_root)
            from deepinfer.redknot.TransparentModule.ssd_kv_cache import SSDHBMKVCacheManager
            from deepinfer.redknot.KVCacheManager.gc_reaper import KVLifecycleReaper, LifecyclePolicy
            rank_dir=Path(self.ssd_dir)/f'rank_{self.rank}'
            self._ssd_cache=SSDHBMKVCacheManager(
                rank_dir,
                hbm_budget_bytes=2<<30,  # Host pinned/RAM warm cache; never steals GPU HBM
                target_device='cpu',
                max_workers=2,
            )
            self._ssd_reaper=KVLifecycleReaper(
                hbm_pool=None,
                ssd_cache=self._ssd_cache,
                policy=LifecyclePolicy(
                    ssd_idle_ttl_s=self.ssd_idle_ttl_s,
                    ssd_quota_bytes=self.ssd_quota_bytes,
                ),
            )
            self._ssd_reaper.cleanup_orphan_tmp_files()
            self._ssd_io_pool=concurrent.futures.ThreadPoolExecutor(
                max_workers=2,thread_name_prefix=f'rk-ssd-io-r{self.rank}')
        except Exception as exc:
            self.events.append(dict(event='worker_ssd_tier_init_skipped',error=repr(exc)))
            self._ssd_cache=None;self._ssd_reaper=None;self._ssd_io_pool=None

    def wait_pending_ssd_writes(self, hack_ids=None):
        """Ensure in-flight background `.safetensors` writes finish before read/restore/GC (zero race)."""
        with self._ssd_io_lock:
            if hack_ids is None:
                items=list(self._ssd_pending_writes.items())
                self._ssd_pending_writes.clear()
            else:
                want=set(hack_ids)
                items=[(hid,self._ssd_pending_writes.pop(hid)) for hid in list(want) if hid in self._ssd_pending_writes]
        completed=0
        for hid,(fut,bid) in items:
            try:
                st=fut.result(timeout=120.0)
                if isinstance(st,dict) and bid in self._ssd_offloaded:
                    actual_b=int(st.get('nbytes_ssd',0))
                    if actual_b>0:
                        self._ssd_offloaded[bid]['ssd_bytes_local']=actual_b
                    self._ssd_offloaded[bid]['write_pending']=False
            except Exception as exc:
                self.events.append(dict(event='worker_ssd_async_write_failed',hack_id=hid,bundle_id=bid,error=repr(exc)))
                if bid in self._ssd_offloaded:
                    self._ssd_offloaded[bid]['write_pending']=False
            completed+=1
        return completed

    def _drop_ssd_bundle_entry(self, bid, *, delete_blob=True):
        rec=self._ssd_offloaded.pop(bid,None)
        if rec is None:
            return 0
        self.wait_pending_ssd_writes([rec['hack_id']])
        ks=self._ssd_by_key.get((rec['mechanism_material_key'],rec['material_version']))
        if ks is not None:
            ks.discard(bid)
            if not ks:
                self._ssd_by_key.pop((rec['mechanism_material_key'],rec['material_version']),None)
        freed=int(rec.get('ssd_bytes_local',0))
        if delete_blob and self._ssd_cache is not None:
            hid=rec['hack_id']
            self._ssd_cache.evict_hack_ids([hid],delete_ssd=True)
            if hasattr(self._ssd_cache.registry,'evict_hack_id'):
                self._ssd_cache.registry.evict_hack_id(hid)
        return freed

    def offload_run_to_ssd(self, run_id, *, evict_from_hbm=True, async_write=True):
        """Offload all completed, unpinned HBM bundles of `run_id` to per-rank SSD `.safetensors`.

        When `async_write=True`, GPU pages are synchronously copied to host memory and immediately
        evicted from GPU HBM, while `.safetensors` disk serialization runs asynchronously on a
        dedicated background IO thread pool (eliminating ~438 ms/GB control-plane blocking).
        """
        target=str(run_id)
        if self._ssd_cache is None:
            return dict(run_id=target,ssd_enabled=False,offloaded_bundles=0,
                        ssd_bytes_local=0,released_hbm_bytes_local=0,async_write=bool(async_write),
                        pending_ssd_writes=0)
        world=getattr(self.store,'world_size',1)
        candidates=sorted(
            (bid,b) for bid,b in self._bundles.items()
            if b.run_id==target and (b.request_uid,b.native_request_id) in self._completed
            and not self._bundle_is_pinned(b,world)
        )
        use_async=bool(async_write) and self._ssd_io_pool is not None
        offloaded_ids=[];ssd_bytes_local=0;async_submitted=0
        for bid,bundle in candidates:
            local_indexed=[
                (idx,p) for idx,p in enumerate(bundle.pages)
                if p.owner_rank is None or p.owner_rank==self.rank
            ]
            local_keys=tuple(dict.fromkeys(p.key for _,p in local_indexed))
            flat_tensors={}
            if local_keys:
                lease=self.allocator.acquire_view(self.rank,{0:local_keys},f'ssd-offload:{bid[:12]}:{self.rank}')
                try:
                    with self.store.borrow(lease) as vals:
                        for idx,p in local_indexed:
                            # Copy directly to CPU inside borrow scope so ZERO GPU tensor
                            # references remain alive when evict_run checks StorageWeakRef!
                            flat_tensors[f'pg_{idx}']=vals[p.key].detach().to(device='cpu').contiguous()
                            if p.source_positions is not None:
                                flat_tensors[f'pos_{idx}']=p.source_positions.detach().to(device='cpu').contiguous()
                        vals.clear()
                finally:
                    self.allocator.release_lease(lease.lease_id)
            hack_id=f'hk_bndl_{bid[:24]}'
            nbytes_ssd=0
            has_local_blob=bool(flat_tensors)
            write_pending=False
            if has_local_blob:
                if use_async:
                    est_bytes=sum(int(t.numel()*t.element_size()) for t in flat_tensors.values())
                    nbytes_ssd=est_bytes
                    payload_ref=flat_tensors
                    flat_tensors=None  # transfer ownership to background IO thread
                    cache_ref=self._ssd_cache
                    rid_ref=bundle.run_id
                    def _bg_store(c=cache_ref,hid=hack_id,tens=payload_ref,rid=rid_ref):
                        try:
                            return c.store(hid,tens,run_id=rid,kind='bndl')
                        finally:
                            tens.clear()
                    fut=self._ssd_io_pool.submit(_bg_store)
                    with self._ssd_io_lock:
                        self._ssd_pending_writes[hack_id]=(fut,bid)
                    write_pending=True
                    async_submitted+=1
                else:
                    st=self._ssd_cache.store(hack_id,flat_tensors,run_id=bundle.run_id,kind='bndl')
                    nbytes_ssd=int(st.get('nbytes_ssd',0))
                    flat_tensors.clear()
            del flat_tensors
            pages_meta=[
                dict(
                    idx=idx,key=p.key,kind=p.kind,layer=p.layer,
                    material_start=p.material_start,material_end=p.material_end,
                    row_material_positions=p.row_material_positions,
                    tokens_per_row=p.tokens_per_row,nbytes=p.nbytes,
                    producer_event_ref=p.producer_event_ref,
                    owner_rank=p.owner_rank,
                    has_pos=(p.source_positions is not None),
                )
                for idx,p in enumerate(bundle.pages)
            ]
            now=time.time_ns()
            rec=dict(
                bundle_id=bid,request_uid=bundle.request_uid,native_request_id=bundle.native_request_id,
                run_id=bundle.run_id,mechanism_material_key=bundle.mechanism_material_key,
                material_version=bundle.material_version,material_start=bundle.material_start,
                material_end=bundle.material_end,input_start=bundle.input_start,input_end=bundle.input_end,
                token_ids=bundle.token_ids,source_event_ref=bundle.source_event_ref,
                completed_ns=int(self._completed[(bundle.request_uid,bundle.native_request_id)]),
                pages_meta=pages_meta,hack_id=hack_id,has_local_blob=has_local_blob,
                ssd_bytes_local=nbytes_ssd,offloaded_epoch_ns=now,last_access_ns=now,
                write_pending=write_pending,
            )
            self._ssd_offloaded[bid]=rec
            self._ssd_by_key.setdefault((bundle.mechanism_material_key,bundle.material_version),set()).add(bid)
            offloaded_ids.append(bid)
            ssd_bytes_local+=nbytes_ssd
            self._ssd_offload_count+=1
        candidates.clear();del candidates
        ev_rec=None
        if evict_from_hbm and offloaded_ids:
            gc.collect(0)
            ev_rec=self.evict_run(target,include_uncompleted=False,delete_ssd=False)
        self.events.append(dict(
            event='worker_hbm_demoted_to_ssd',run_id=target,rank=self.rank,
            offloaded_bundles=len(offloaded_ids),ssd_bytes_local=ssd_bytes_local,
            released_hbm_bytes_local=int(ev_rec['released_bytes_local']) if ev_rec else 0,
            async_write=use_async,async_submitted=async_submitted,
        ))
        return dict(
            run_id=target,ssd_enabled=True,offloaded_bundles=len(offloaded_ids),
            offloaded_bundle_ids=tuple(offloaded_ids),ssd_bytes_local=ssd_bytes_local,
            released_hbm_bytes_local=int(ev_rec['released_bytes_local']) if ev_rec else 0,
            evicted_hbm_pages=int(ev_rec['evicted_pages']) if ev_rec else 0,
            async_write=use_async,pending_ssd_writes=async_submitted,
        )

    def prefetch_ssd_run(self, run_id):
        """Asynchronously prefetch SSD `.safetensors` blobs for `run_id` into host staging."""
        target=str(run_id)
        if self._ssd_cache is None:
            return dict(run_id=target,ssd_enabled=False,tickets=0)
        hids=[
            rec['hack_id'] for rec in self._ssd_offloaded.values()
            if rec['run_id']==target and rec.get('has_local_blob')
        ]
        if not hids:
            return dict(run_id=target,ssd_enabled=True,tickets=0)
        self.wait_pending_ssd_writes(hids)
        tickets=self._ssd_cache.prefetch_batch(hids)
        return dict(run_id=target,ssd_enabled=True,tickets=len(tickets),
                    statuses=[t.status for t in tickets])

    def restore_bundle_from_ssd(self, bid, *, target_device=None):
        """Restore one offloaded DeepStateBundle from per-rank SSD `.safetensors` back to GPU HBM."""
        import torch
        rec=self._ssd_offloaded.get(bid)
        if rec is None or self._ssd_cache is None:
            return None
        if bid in self._bundles:
            return self._bundles[bid]
        if rec.get('has_local_blob'):
            self.wait_pending_ssd_writes([rec['hack_id']])
        dev=target_device if target_device is not None else self.device
        if dev is None:
            dev=getattr(self.store,'device',None) or torch.device('cpu')
        flat=self._ssd_cache.get_hbm(rec['hack_id']) if rec.get('has_local_blob') else {}
        if rec.get('has_local_blob') and flat is None:
            return None

        # Ensure sufficient global HBM budget across all CP ranks in lockstep
        # (under sharded_capture, per-rank shard bytes and free_bytes can differ).
        world=getattr(self.store,'world_size',1)
        est_need=max(
            (sum(int(pm['nbytes']) for pm in rec['pages_meta']
                 if pm['owner_rank'] is None or pm['owner_rank']==r)
             for r in range(world)),
            default=0,
        )
        if est_need>0:
            if self.global_min_free_bytes()<est_need:
                self.evict_lru_to_free(est_need)

        target_store=getattr(self.store,'store',self.store)
        published_by_key={}
        restored_pages=[]
        for pm in rec['pages_meta']:
            idx=pm['idx'];key=pm['key'];owner_rank=pm['owner_rank']
            if owner_rank is None or owner_rank==self.rank:
                if key in published_by_key:
                    resident=published_by_key[key]
                else:
                    raw_t=flat[f'pg_{idx}']
                    t_dev=raw_t.to(device=dev,non_blocking=True).contiguous()
                    spec=ComponentSpec(key.component,1,(0,),t_dev.shape[1],t_dev.element_size(),
                        kind='state',bank='auxiliary',position_policy='native-source-state')
                    target_store.specs[key]=spec
                    resident=self.store.publish_tensor(self.rank,key,spec,t_dev)
                    published_by_key[key]=resident
                    del raw_t,t_dev
                src_pos=(flat[f'pos_{idx}'].to(device=dev,non_blocking=True)
                         if pm.get('has_pos') and f'pos_{idx}' in flat else None)
                restored_pages.append(DeepStatePage(
                    key,pm['kind'],pm['layer'],pm['material_start'],pm['material_end'],
                    pm['row_material_positions'],pm['tokens_per_row'],resident.backend_handle,
                    resident.nbytes,pm['producer_event_ref'],src_pos,owner_rank=owner_rank,
                ))
            else:
                restored_pages.append(DeepStatePage(
                    key,pm['kind'],pm['layer'],pm['material_start'],pm['material_end'],
                    (),pm['tokens_per_row'],'',pm['nbytes'],pm['producer_event_ref'],
                    None,owner_rank=owner_rank,
                ))

        if getattr(dev,'type',None)=='cuda' and torch.cuda.is_available():
            from .accel_backend import sync_accel_stream
            sync_accel_stream(dev)
        del flat

        bundle=DeepStateBundle(
            bid,rec['request_uid'],rec['native_request_id'],rec['run_id'],
            rec['mechanism_material_key'],rec['material_version'],
            rec['material_start'],rec['material_end'],rec['input_start'],rec['input_end'],
            rec['token_ids'],rec['source_event_ref'],restored_pages,
        )
        self._bundles[bid]=bundle
        self._bundles_by_key.setdefault((bundle.mechanism_material_key,bundle.material_version),set()).add(bid)
        bidx={'_obj_id':id(bundle),'_count':len(restored_pages)}
        bkeys={}
        for p in restored_pages:
            bidx.setdefault((p.kind,p.layer),[]).append(p)
            bkeys[p.key]=p
        self._bundle_page_index[bid]=bidx
        self._bundle_keys[bid]=bkeys
        self._completed[(bundle.request_uid,bundle.native_request_id)]=rec['completed_ns']
        self._bundle_last_use[bid]=self._logical_step
        self._bundle_hit_count.setdefault(bid,0)
        self._directory_dirty=True
        rec['last_access_ns']=time.time_ns()
        self._ssd_restore_count+=1
        self.events.append(dict(
            event='worker_ssd_restored_to_hbm',bundle_id=bid,run_id=bundle.run_id,
            rank=self.rank,restored_pages=len(restored_pages),
            local_published_pages=len(published_by_key),ssd_bytes_local=rec['ssd_bytes_local'],
        ))
        return bundle

    def gc_ssd(self, *, ttl_s=None, force_expire=False, now_ns=None):
        """Delete expired SSD `.safetensors` blobs and metadata via Layer-3 KVLifecycleReaper."""
        if self._ssd_cache is None:
            return dict(ssd_enabled=False,deleted_bundles=0,freed_ssd_bytes_local=0,expired_runs=())
        self.wait_pending_ssd_writes()
        ts=int(time.time_ns() if now_ns is None else now_ns)
        eff_ttl=0.0 if force_expire else float(self.ssd_idle_ttl_s if ttl_s is None else ttl_s)
        ttl_ns=int(eff_ttl*1e9)
        expired_bids=[
            bid for bid,rec in list(self._ssd_offloaded.items())
            if force_expire or (ttl_ns>0 and (ts-int(rec['last_access_ns']))>=ttl_ns)
        ]
        freed_bytes=0
        touched_runs=set()
        for bid in sorted(expired_bids):
            rec=self._ssd_offloaded.get(bid)
            if rec is not None:
                touched_runs.add(rec['run_id'])
            freed_bytes+=self._drop_ssd_bundle_entry(bid,delete_blob=True)
        # Also sweep any unreferenced blobs in SSDHBMKVCacheManager via KVLifecycleReaper
        reaper_res=None
        if self._ssd_reaper is not None:
            reaper_res=self._ssd_reaper.sweep_once(now_ns=(ts+int(1e15)) if force_expire else ts)
        self._ssd_gc_deleted_count+=len(expired_bids)
        still_present_runs={b.run_id for b in self._bundles.values()} | {r['run_id'] for r in self._ssd_offloaded.values()}
        fully_expired_runs=tuple(sorted(touched_runs-still_present_runs))
        return dict(
            ssd_enabled=True,deleted_bundles=len(expired_bids),
            freed_ssd_bytes_local=freed_bytes,
            remaining_ssd_bundles=len(self._ssd_offloaded),
            fully_expired_runs=fully_expired_runs,
            reaper=reaper_res,
        )

    def set_logical_step(self, step):
        self._logical_step = max(self._logical_step, int(step))

    def mark_run_draining(self, run_id):
        if run_id:
            self._draining_runs.add(str(run_id))

    def is_run_draining(self, run_id):
        return str(run_id) in self._draining_runs

    def apply_completions(self,sidecar):
        for row in sidecar.get('completed_requests',()):
            if row.get('success',True) is not True:continue
            uid,rid,stamp=row.get('request_uid'),row.get('native_request_id'),row.get('finished_epoch_ns')
            if not uid or not rid or type(stamp) is not int:
                raise PageError('Actual successful logical/native request completion required')
            self._completed[uid,rid]=stamp
        for run_id in sidecar.get('draining_runs',()):
            if run_id:
                self._draining_runs.add(str(run_id))

    def has_complete_document(self, run_id, document, token_ids):
        """Return True if an already completed bundle in this run covers the exact document."""
        if not self.content_dedup:
            return False
        mech=document.get('mechanism_material_key');ver=document.get('material_version')
        ma,mz=document['material_start'],document['material_end']
        candidates=self._bundles_by_key.get((mech,ver))
        if not candidates:
            return False
        tokens=tuple(token_ids)
        for bid in candidates:
            bundle=self._bundles.get(bid)
            if (bundle is None
                    or bundle.run_id!=run_id
                    or (bundle.request_uid,bundle.native_request_id) not in self._completed
                    or not (bundle.material_start<=ma<mz<=bundle.material_end)):
                continue
            off=ma-bundle.material_start
            if bundle.token_ids[off:off+(mz-ma)]!=tokens:
                continue
            if not self.missing(bundle,sub_start=ma,sub_end=mz):
                return True
        return False

    @staticmethod
    def _identity(frame,doc):
        values=(frame.get('request_uid'),frame.get('native_request_id'),frame.get('run_id'),
                doc.get('mechanism_material_key'),doc.get('material_version'),doc.get('source_event_ref'))
        if any(not isinstance(v,str) or not v for v in values):
            raise PageError('Full-compute source requires actual run/request/event/version identities')
        a,z=doc['input_start'],doc['input_end'];ma,mz=doc['material_start'],doc['material_end']
        if not 0<=a<z<=_frame_prompt_len(frame) or z-a!=mz-ma:
            raise PageError('Actual token-bound material interval required')
        return digest(dict(request_uid=values[0],native_request_id=values[1],run_id=values[2],
            mechanism=values[3],version=values[4],source_event=values[5],
            material_start=ma,material_end=mz,input_start=a,input_end=z))

    def _make_page_key(self, identity, document, kind, layer, a, z, producer_event_ref, row_count):
        component='full-pic:'+kind
        variant='native-deep:'+digest(dict(bundle=identity,kind=kind,layer=layer,
            material_start=a,material_end=z,producer_event_ref=producer_event_ref))
        return component,PhysicalPageKey(self.model_id,layer,component,0,identity,
            document['material_version'],variant,0,row_count)

    def _register_page(self, identity, frame, document, page):
        old=self._bundles.get(identity)
        if old is None:
            new_bundle=DeepStateBundle(identity,frame['request_uid'],frame['native_request_id'],frame['run_id'],
                document['mechanism_material_key'],document['material_version'],document['material_start'],
                document['material_end'],document['input_start'],document['input_end'],
                _doc_tokens(frame,document),
                document['source_event_ref'],[page])
            self._bundles[identity]=new_bundle
            self._bundles_by_key.setdefault((new_bundle.mechanism_material_key,new_bundle.material_version),set()).add(identity)
        elif isinstance(old.pages,list):
            old.pages.append(page)
            new_bundle=old
        else:
            new_bundle=DeepStateBundle(**dict(old.__dict__,pages=list(old.pages)+[page]))
            self._bundles[identity]=new_bundle
        bidx=self._bundle_page_index.setdefault(identity,{})
        bidx.setdefault((page.kind,page.layer),[]).append(page)
        bidx['_obj_id']=id(new_bundle);bidx['_count']=len(new_bundle.pages)
        self._bundle_keys.setdefault(identity,{})[page.key]=page
        self._bundle_last_use[identity]=self._logical_step
        self._bundle_hit_count.setdefault(identity,0)
        return new_bundle

    def publish_sharded_remote(self,*,frame,document,kind,layer,material_start,material_end,
                               producer_event_ref,owner_rank,nbytes_per_row=0,tokens_per_row=1):
        """Record a deterministic peer-owned shard descriptor with zero local HBM allocation."""
        if kind not in ('swa_normalized','global_raw','global_prenorm','boundary_sketch'):
            raise PageError('Unrecognized deep native state representation')
        if owner_rank is None or owner_rank==self.rank:
            raise PageError('Remote shard descriptor requires a distinct peer owner_rank')
        if not producer_event_ref:
            raise PageError('Actual native producer event required')
        total_rows=(material_end-material_start)//tokens_per_row
        if total_rows<=0 or (material_end-material_start)%tokens_per_row!=0:
            raise PageError('Actual contiguous shard material interval required')
        if total_rows>self.page_rows:
            result=None
            step=self.page_rows*tokens_per_row
            for pos in range(material_start,material_end,step):
                sub_end=min(material_end,pos+step)
                result=self.publish_sharded_remote(frame=frame,document=document,kind=kind,layer=layer,
                    material_start=pos,material_end=sub_end,producer_event_ref=producer_event_ref,
                    owner_rank=owner_rank,nbytes_per_row=nbytes_per_row,tokens_per_row=tokens_per_row)
            return result
        if not document['material_start']<=material_start<material_end<=document['material_end']:
            raise PageError('State row escapes the actual returned material')
        identity=self._identity(frame,document)
        old=self._bundles.get(identity)
        if old is None and self.content_dedup:
            doc_tokens=_doc_tokens(frame,document)
            if self.has_complete_document(frame['run_id'],document,doc_tokens):
                return None
        _,key=self._make_page_key(identity,document,kind,layer,material_start,material_end,producer_event_ref,total_rows)
        if old is not None:
            existing=self._bundle_keys.get(identity,{}).get(key)
            if existing is not None:
                return existing
        page=DeepStatePage(key,kind,layer,material_start,material_end,(),tokens_per_row,
            '',int(total_rows*nbytes_per_row),producer_event_ref,None,owner_rank=int(owner_rank))
        self._register_page(identity,frame,document,page)
        self._directory_dirty=True
        return page

    def publish(self,*,frame,document,kind,layer,payload,row_material_positions,
                source_positions,producer_event_ref,tokens_per_row=1,owner_rank=None):
        """Copy a real producer tensor into immutable, budgeted physical pages."""
        import torch
        if kind not in ('swa_normalized','global_raw','global_prenorm','boundary_sketch'):
            raise PageError('Unrecognized deep native state representation')
        if not producer_event_ref or not isinstance(payload,torch.Tensor) or payload.ndim!=2:
            raise PageError('Actual native producer rows and event required')
        if owner_rank is not None and int(owner_rank)!=self.rank:
            raise PageError('Local publish cannot own a remote CP shard')
        positions=tuple(row_material_positions)
        if len(positions)>self.page_rows:
            result=None
            for start in range(0,len(positions),self.page_rows):
                result=self.publish(frame=frame,document=document,kind=kind,layer=layer,
                    payload=payload[start:start+self.page_rows],row_material_positions=positions[start:start+self.page_rows],
                    source_positions=source_positions[start:start+self.page_rows],producer_event_ref=producer_event_ref,
                    tokens_per_row=tokens_per_row,owner_rank=owner_rank)
            return result
        if (not positions or len(positions)!=payload.shape[0]
                or any(type(p) is not int for p in positions)
                or positions!=tuple(range(positions[0],positions[0]+len(positions)*tokens_per_row,tokens_per_row))
                or not isinstance(source_positions,torch.Tensor) or source_positions.ndim!=1
                or len(source_positions)!=len(positions)):
            raise PageError('Actual contiguous native row-to-material positions required')
        if kind=='swa_normalized' and not self.first_layer<=layer<=self.last_layer:
            raise PageError('SWA state is outside the actual deep-layer interval')
        if kind.startswith('global') and layer not in self.global_sources:
            raise PageError('Global state must belong to a real physical producer')
        if kind=='boundary_sketch' and layer!=self.first_layer:
            raise PageError('Boundary sketch must belong to the compaction boundary layer')
        a,z=positions[0],positions[-1]+tokens_per_row
        if not document['material_start']<=a<z<=document['material_end']:
            raise PageError('State row escapes the actual returned material')
        identity=self._identity(frame,document)
        old=self._bundles.get(identity)
        if old is None and self.content_dedup:
            doc_tokens=_doc_tokens(frame,document)
            if self.has_complete_document(frame['run_id'],document,doc_tokens):
                self._content_dedup_skipped+=1
                self.events.append(dict(event='deep_state_publish_dedup_hit',bundle_id=identity,
                    run_id=frame['run_id'],kind=kind,layer=layer,actual_published_bytes=0))
                return None
        # Layer 20 (C1, ratio=1): Compressor.forward_pre_norm is an exact identity on BF16 raw.
        # Share the already-published global_raw physical page instead of storing a duplicate copy.
        # Check local allocator readiness directly because global_raw and global_prenorm are
        # published within the same forward step before peer directory synchronization.
        if (self.share_c1_global_raw and kind=='global_prenorm' and tokens_per_row==1
                and self.global_sources.get(layer)==1 and old is not None):
            expected_bytes=payload.numel()*payload.element_size()
            raw_candidates=self._bundle_page_index.get(identity,{}).get(('global_raw',layer),())
            for raw_page in raw_candidates:
                if (raw_page.owner_rank is None
                        and raw_page.material_start==a and raw_page.material_end==z
                        and raw_page.tokens_per_row==1 and raw_page.nbytes==expected_bytes):
                    res=self.allocator.peek(self.rank,raw_page.key)
                    if res is not None and res.backend_handle==raw_page.backend_handle:
                        self._c1_shared_skipped+=1
                        self.events.append(dict(event='deep_state_c1_shared_global_raw',bundle_id=identity,
                            layer=layer,source_material_range=[a,z],saved_bytes=expected_bytes))
                        return raw_page
        # Physical storage coordinates are actual source *state rows*. The
        # explicit row_material_positions above retains text/group coordinates.
        component,key=self._make_page_key(identity,document,kind,layer,a,z,producer_event_ref,len(positions))
        if old:
            existing=self._bundle_keys.get(identity,{}).get(key)
            if existing is not None and self._ready(existing):return existing
        spec=ComponentSpec(component,1,(0,),payload.shape[1],payload.element_size(),
            kind='state',bank='auxiliary',position_policy='native-source-state')
        target_store=getattr(self.store,'store',self.store)
        target_store.specs[key]=spec
        try:resident=self.store.publish_tensor(self.rank,key,spec,payload)
        except CapacityError:
            self.events.append(dict(event='deep_state_publish_capacity_miss',bundle_id=identity,
                kind=kind,layer=layer,actual_published_bytes=0))
            return None
        page=DeepStatePage(key,kind,layer,a,z,positions,tokens_per_row,
            resident.backend_handle,resident.nbytes,producer_event_ref,source_positions.detach().clone(),
            owner_rank=None if owner_rank is None else int(owner_rank))
        new_bundle=self._register_page(identity,frame,document,page)
        self._directory_dirty=True
        self.events.append(dict(event='actual_deep_state_publish',bundle_id=identity,kind=kind,layer=layer,
            request_uid=new_bundle.request_uid,native_request_id=new_bundle.native_request_id,
            producer_event_ref=producer_event_ref,physical_bytes=resident.nbytes,
            position_metadata_bytes=page.source_positions.numel()*page.source_positions.element_size(),
            source_material_range=[a,z],source_state_rows=len(positions),
            sharded_owner_rank=page.owner_rank,
            numerical_reference_model_passes=0))
        return page

    def _bundle_is_pinned(self, bundle, world):
        keys=tuple(sorted({p.key for p in bundle.pages}))
        for owner in range(world):
            for k in keys:
                res=self.allocator.inspect_page(owner,k)
                if res is not None and res.refcount>0:
                    return True
        return False

    def _drop_bundle_metadata(self, bid, bundle):
        self._bundles.pop(bid,None)
        key_set=self._bundles_by_key.get((bundle.mechanism_material_key,bundle.material_version))
        if key_set is not None:
            key_set.discard(bid)
            if not key_set:
                self._bundles_by_key.pop((bundle.mechanism_material_key,bundle.material_version),None)
        self._bundle_last_use.pop(bid,None)
        self._bundle_hit_count.pop(bid,None)
        self._bundle_page_index.pop(bid,None)
        if self._state_pages_cache:
            self._state_pages_cache={k:v for k,v in self._state_pages_cache.items() if k[0]!=bid}
        if getattr(self, "_alt_phase_prenorm_cache", None):
            for ak in [k for k in self._alt_phase_prenorm_cache if k[0]==bid]:
                self._alt_phase_prenorm_cache.pop(ak,None)
        self._bundle_keys.pop(bid,None)
        if self._token_match_cache:
            for ck in [k for k in self._token_match_cache if k[0]==bid]:
                self._token_match_cache.pop(ck,None)
        req_key=(bundle.request_uid,bundle.native_request_id)
        if not any((b.request_uid,b.native_request_id)==req_key for b in self._bundles.values()):
            self._completed.pop(req_key,None)

    def _evict_bundle(self, bid, bundle, world):
        """Collectively evict one bundle across all CP ranks.

        Returns ``(status, released_local_bytes, page_count)`` where status is
        ``'evicted'``, ``'pinned'``, or ``'pending'``.
        """
        keys=tuple(sorted({p.key for p in bundle.pages}))
        if any(bid in slot['bids'] for slot in self._pending_run_evictions.values()):
            return 'pending',0,len(keys)
        if self._bundle_is_pinned(bundle,world):
            return 'pinned',0,len(keys)
        all_released=True;released_local=0
        for owner in range(world):
            plan=self._pending_eviction_plans.get((bid,owner))
            if plan is None:
                present=tuple(k for k in keys if self.allocator.peek(owner,k) is not None)
                if not present:continue
                plan=self.allocator.evict_keys(owner,present)
                self._pending_eviction_plans[bid,owner]=plan
            res=self.store.evict(plan)
            if isinstance(res,dict):
                # DeepInfer disables cyclic GC on workers; run generation-0 GC once
                # so transient aliases do not keep HBM pinned in RETIRING state.
                gc.collect(0)
                res=self.store.evict(plan)
            if isinstance(res,dict):
                all_released=False
            else:
                self._pending_eviction_plans.pop((bid,owner),None)
                self._directory_dirty=True
                if owner==self.rank:
                    released_local+=plan.nbytes
        if not all_released:
            return 'pending',released_local,len(keys)
        self._drop_bundle_metadata(bid,bundle)
        return 'evicted',released_local,len(keys)

    def _drive_run_eviction_slot(self, slot, world):
        """Advance a batched run-eviction slot across all owners, preserving RETIRING plans on error."""
        for owner in range(world):
            if owner in slot['done_owners']:
                continue
            plan=slot['plans'].get(owner)
            if plan is None:
                present=tuple(k for k in slot['all_keys'] if self.allocator.peek(owner,k) is not None)
                if not present:
                    slot['done_owners'].add(owner)
                    continue
                plan=self.allocator.evict_keys(owner,present)
                slot['plans'][owner]=plan
            res=self.store.evict(plan)
            if isinstance(res,dict):
                gc.collect(0)
                res=self.store.evict(plan)
            if not isinstance(res,dict):
                slot['plans'].pop(owner,None)
                slot['done_owners'].add(owner)
                slot['released_any']=True
                if owner==self.rank:
                    slot['released_local']+=plan.nbytes
        return len(slot['done_owners'])==world and not slot['plans']

    def _cp_metadata_group(self):
        world=getattr(self.store,'world_size',1)
        grp=getattr(self.store,'group',None)
        if world<=1 or grp is None:
            return None,1
        import torch.distributed as dist
        if not dist.is_initialized():
            return None,1
        from .compute_compaction import metadata_group
        return metadata_group(grp),world

    def global_min_free_bytes(self):
        """Return bit-identical minimum free HBM bytes across all CP ranks."""
        budgets=self.allocator.rank_budgets()
        local_self=int(budgets[self.rank]['free_bytes']) if self.rank in budgets else min(int(v['free_bytes']) for v in budgets.values())
        mgrp,world=self._cp_metadata_group()
        if mgrp is not None:
            import torch.distributed as dist
            gathered=[None]*world
            dist.all_gather_object(gathered,local_self,group=mgrp)
            return min(int(x) for x in gathered)
        return min(int(v['free_bytes']) for v in budgets.values())

    def ensure_directory_synced(self, *, owner=None, batch_id=None):
        """Collectively synchronize CP page directory if ANY rank has dirty local publications."""
        if not hasattr(self.store,'synchronize_directory'):
            self._directory_dirty=False
            return False
        local_dirty=bool(getattr(self,'_directory_dirty',True))
        mgrp,world=self._cp_metadata_group()
        if mgrp is not None:
            import torch.distributed as dist
            dirty_flags=[None]*world
            dist.all_gather_object(dirty_flags,local_dirty,group=mgrp)
            need_sync=any(dirty_flags)
        else:
            need_sync=local_dirty
        if not need_sync:
            return False
        self.store.synchronize_directory()
        self._directory_dirty=False
        if owner is not None and batch_id is not None:
            owner._dir_synced_batch_id=batch_id
        return True

    def evict_run(self, run_id, *, include_uncompleted=True, delete_ssd=False):
        """Collectively release all unpinned deep-state bundles belonging to one task."""
        target=str(run_id)
        ssd_deleted_bundles=0;ssd_freed_bytes=0
        if delete_ssd and self._ssd_offloaded:
            for bid in sorted(b for b,r in self._ssd_offloaded.items() if r['run_id']==target):
                ssd_freed_bytes+=self._drop_ssd_bundle_entry(bid,delete_blob=True)
                ssd_deleted_bundles+=1
        world=getattr(self.store,'world_size',1)
        # Guarantee identical peer residency directory across all CP ranks before
        # _drive_run_eviction_slot / _evict_bundle invokes collective store.evict().
        self.ensure_directory_synced()
        evicted_ids=[];skipped_pinned=[];pending_ids=[]
        evicted_pages=0;released_local_bytes=0
        # 1) Retry any previously saved batched run-eviction slot first so RETIRING
        #    pages are never dropped or leaked across retries or backend exceptions.
        in_flight_bids=set()
        pending_slot=self._pending_run_evictions.get(target)
        if pending_slot is not None:
            if self._drive_run_eviction_slot(pending_slot,world):
                self._pending_run_evictions.pop(target,None)
                evicted_pages+=pending_slot['page_count']
                released_local_bytes+=pending_slot['released_local']
                for bid in pending_slot['bids']:
                    b=self._bundles.get(bid)
                    if b is not None:
                        self._drop_bundle_metadata(bid,b)
                    evicted_ids.append(bid)
                self.events.append(dict(event='deep_state_task_run_batched_evicted',
                    run_id=target,bundle_count=len(pending_slot['bids']),page_count=pending_slot['page_count'],
                    released_bytes_local=pending_slot['released_local'],logical_step=self._logical_step))
            else:
                in_flight_bids=set(pending_slot['bids'])
                pending_ids.extend(pending_slot['bids'])
        # 2) Collect remaining victims deterministically (sorted by bundle_id).
        victims=sorted(
            (bid,b) for bid,b in self._bundles.items()
            if b.run_id==target and bid not in in_flight_bids
            and (include_uncompleted or (b.request_uid,b.native_request_id) in self._completed)
        )
        # Fast batched path: coalesce all unpinned bundles for this run into one
        # eviction collective per rank instead of O(num_bundles * world) round-trips.
        eligible=[];has_pending=bool(in_flight_bids)
        for bid,bundle in victims:
            if self._bundle_is_pinned(bundle,world):
                skipped_pinned.append(bid)
            else:
                if any((bid,owner) in self._pending_eviction_plans for owner in range(world)):
                    has_pending=True
                eligible.append((bid,bundle))
        if eligible and not has_pending:
            all_keys=tuple(sorted({p.key for _,b in eligible for p in b.pages}))
            el_bids=tuple(bid for bid,_ in eligible)
            slot=dict(
                bids=el_bids,all_keys=all_keys,plans={},done_owners=set(),
                page_count=len(all_keys),released_local=0,released_any=False,
            )
            try:
                completed=self._drive_run_eviction_slot(slot,world)
            except BaseException:
                if slot['plans'] or slot['released_any']:
                    self._pending_run_evictions[target]=slot
                raise
            if completed:
                evicted_pages+=len(all_keys)
                released_local_bytes+=slot['released_local']
                for bid,bundle in eligible:
                    self._drop_bundle_metadata(bid,bundle)
                    evicted_ids.append(bid)
                self.events.append(dict(event='deep_state_task_run_batched_evicted',
                    run_id=target,bundle_count=len(eligible),page_count=len(all_keys),
                    released_bytes_local=slot['released_local'],logical_step=self._logical_step))
            else:
                self._pending_run_evictions[target]=slot
                pending_ids.extend(el_bids)
        else:
            for bid,bundle in eligible:
                status,freed,pages=self._evict_bundle(bid,bundle,world)
                if status=='evicted':
                    evicted_ids.append(bid);evicted_pages+=pages;released_local_bytes+=freed
                    self.events.append(dict(event='deep_state_task_bundle_evicted',
                        run_id=target,bundle_id=bid,page_count=pages,
                        released_bytes_local=freed,logical_step=self._logical_step))
                elif status=='pinned':
                    skipped_pinned.append(bid)
                else:
                    pending_ids.append(bid)
        if not any(b.run_id==target for b in self._bundles.values()):
            self._draining_runs.discard(target)
        return dict(
            run_id=target,
            evicted_bundles=len(evicted_ids),
            evicted_bundle_ids=tuple(evicted_ids),
            evicted_pages=evicted_pages,
            released_bytes_local=released_local_bytes,
            skipped_pinned=tuple(skipped_pinned),
            pending_bundles=tuple(pending_ids),
            ssd_deleted_bundles=ssd_deleted_bundles,
            ssd_freed_bytes_local=ssd_freed_bytes,
            rank_budgets=self.allocator.rank_budgets(),
        )

    def evict_lru_to_free(self, target_free_bytes, *, protect_bundle_ids=(),
                          active_run_ids=(), draining_run_ids=()):
        """Collectively evict unpinned bundles by priority until global min free >= target.

        Eviction priority (lowest tier evicted first, lockstep-synchronized across CP ranks):
          0: bundles belonging to draining/finished tasks
          1: bundles belonging to other non-active tasks
          2: bundles belonging to active tasks (lowest hit count, oldest LRU first)
        """
        protected=set(protect_bundle_ids)
        draining=self._draining_runs | {str(r) for r in draining_run_ids if r}
        active={str(r) for r in active_run_ids if r}
        mgrp,world=self._cp_metadata_group()
        # Synchronize directory before collective eviction so every rank shares an
        # identical view of peer sharded pages in cp_page_store.evict().
        self.ensure_directory_synced()
        evicted_ids=[];blocked=set()
        while True:
            budgets=self.allocator.rank_budgets()
            local_self_free=(
                int(budgets[self.rank]['free_bytes'])
                if self.rank in budgets
                else min(int(v['free_bytes']) for v in budgets.values())
            )
            candidates=[]
            cand_by_bid={}
            for bid,b in self._bundles.items():
                if bid in protected or bid in blocked:continue
                is_draining=b.run_id in draining
                if not is_draining and (b.request_uid,b.native_request_id) not in self._completed:
                    continue
                if is_draining:tier=0
                elif active and b.run_id not in active:tier=1
                else:tier=2
                entry=(tier,self._bundle_hit_count.get(bid,0),
                       self._bundle_last_use.get(bid,0),bid,b)
                candidates.append(entry)
                cand_by_bid[bid]=entry
            candidates.sort(key=lambda x:(x[0],x[1],x[2],x[3]))
            if mgrp is not None:
                import torch.distributed as dist
                local_top=candidates[0][3] if candidates else None
                local_avail=tuple(sorted(cand_by_bid.keys()))
                gathered=[None]*world
                dist.all_gather_object(gathered,(local_self_free,local_top,local_avail),group=mgrp)
                min_free=min(int(r[0]) for r in gathered)
                if min_free>=target_free_bytes:
                    break
                common=set(gathered[0][2])
                for r in gathered[1:]:
                    common.intersection_update(r[2])
                if not common:
                    break
                # Prefer rank 0 top priority victim if eligible on all ranks; else deterministic min.
                pref=gathered[0][1]
                chosen_bid=pref if (pref is not None and pref in common) else min(common)
                tier,_,_,bid,bundle=cand_by_bid[chosen_bid]
            else:
                min_free=min(int(v['free_bytes']) for v in budgets.values())
                if min_free>=target_free_bytes:
                    break
                if not candidates:
                    break
                tier,_,_,bid,bundle=candidates[0]
            status,freed,pages=self._evict_bundle(bid,bundle,world)
            if status=='pinned':
                blocked.add(bid);continue
            if status!='evicted':
                break
            evicted_ids.append(bid)
            self.events.append(dict(event='deep_state_lru_bundle_evicted',bundle_id=bid,
                run_id=bundle.run_id,eviction_tier=tier,page_count=pages,
                released_bytes_local=freed,logical_step=self._logical_step))
        return tuple(evicted_ids)

    def _ready(self,page):
        if page.owner_rank is not None:
            if page.owner_rank==self.rank:
                resident=self.allocator.peek(self.rank,page.key)
                if resident is None or resident.backend_handle!=page.backend_handle:
                    return False
                return not hasattr(self.store,'rank_ready') or self.store.rank_ready(self.rank,(page.key,))
            if hasattr(self.store,'rank_ready'):
                return self.store.rank_ready(page.owner_rank,(page.key,))
            return self.allocator.peek(page.owner_rank,page.key) is not None
        resident=self.allocator.peek(self.rank,page.key)
        return (resident is not None and resident.backend_handle==page.backend_handle
                and (not hasattr(self.store,'all_ranks_ready') or self.store.all_ranks_ready((page.key,))))

    def state_pages(self,bundle,kind,layer):
        stamp=(
            id(bundle),
            len(bundle.pages),
            getattr(self.store,'directory_generation',0),
            getattr(self.allocator,'mutation_epoch',-1),
        )
        sp_key=(bundle.bundle_id,kind,layer)
        if stamp[3]>=0:
            hit=self._state_pages_cache.get(sp_key)
            if hit is not None and hit[0]==stamp:
                return hit[1]
        cached=self._bundle_page_index.get(bundle.bundle_id)
        if cached is None or cached.get('_obj_id')!=id(bundle) or cached.get('_count')!=len(bundle.pages):
            rebuilt={'_obj_id':id(bundle),'_count':len(bundle.pages)}
            for p in bundle.pages:
                rebuilt.setdefault((p.kind,p.layer),[]).append(p)
            self._bundle_page_index[bundle.bundle_id]=rebuilt
            cached=rebuilt
        indexed=cached.get((kind,layer),())
        if not indexed and self.share_c1_global_raw and self.global_sources.get(layer)==1:
            if kind=='global_prenorm':
                indexed=cached.get(('global_raw',layer),())
            elif kind=='global_raw':
                indexed=cached.get(('global_prenorm',layer),())
        if not indexed:
            return ()
        has_all_ranks_ready=hasattr(self.store,'all_ranks_ready')
        has_rank_ready=hasattr(self.store,'rank_ready')
        rep_ready=[]
        shard_by_owner={}
        for p in indexed:
            if p.owner_rank is None:
                resident=self.allocator.peek(self.rank,p.key)
                if resident is not None and resident.backend_handle==p.backend_handle:
                    rep_ready.append(p)
            else:
                if p.owner_rank==self.rank:
                    resident=self.allocator.peek(self.rank,p.key)
                    if resident is None or resident.backend_handle!=p.backend_handle:
                        continue
                elif not has_rank_ready and self.allocator.peek(p.owner_rank,p.key) is None:
                    continue
                shard_by_owner.setdefault(p.owner_rank,[]).append(p)
        ready=[]
        if rep_ready:
            if has_all_ranks_ready:
                keys=tuple(p.key for p in rep_ready)
                if not self.store.all_ranks_ready(keys):
                    rep_ready=[p for p in rep_ready if self.store.all_ranks_ready((p.key,))]
            ready.extend(rep_ready)
        if shard_by_owner:
            for owner,pages in shard_by_owner.items():
                if has_rank_ready:
                    keys=tuple(p.key for p in pages)
                    if not self.store.rank_ready(owner,keys):
                        pages=[p for p in pages if self.store.rank_ready(owner,(p.key,))]
                ready.extend(pages)
        if not ready:
            return ()
        if len(ready)>1:
            # Fast check: pages are normally published in ascending material_start order.
            ordered=True
            prev=ready[0].material_start
            for p in ready[1:]:
                if p.material_start<prev:
                    ordered=False;break
                prev=p.material_start
            if not ordered:
                ready.sort(key=lambda p:p.material_start)
        res=tuple(ready)
        if stamp[3]>=0:
            if len(self._state_pages_cache)>16384:
                self._state_pages_cache.clear()
            self._state_pages_cache[sp_key]=(stamp,res)
        return res

    def snapshot_stats(self):
        by_run={}
        for bid,b in self._bundles.items():
            slot=by_run.setdefault(b.run_id,dict(bundles=0,pages=0,local_pages=0,remote_shard_pages=0,bytes_local=0,hits=0))
            slot['bundles']+=1
            slot['pages']+=len(b.pages)
            for p in b.pages:
                if p.owner_rank is None or p.owner_rank==self.rank:
                    slot['local_pages']+=1
                    slot['bytes_local']+=p.nbytes
                else:
                    slot['remote_shard_pages']+=1
            slot['hits']+=self._bundle_hit_count.get(bid,0)
        ssd_by_run={}
        for rec in self._ssd_offloaded.values():
            s=ssd_by_run.setdefault(rec['run_id'],dict(bundles=0,ssd_bytes_local=0))
            s['bundles']+=1
            s['ssd_bytes_local']+=int(rec.get('ssd_bytes_local',0))
        return dict(
            active_runs=len(by_run),
            draining_runs=sorted(self._draining_runs),
            total_bundles=len(self._bundles),
            sharded_capture=self.sharded_capture,
            content_dedup_skipped=self._content_dedup_skipped,
            c1_shared_skipped=self._c1_shared_skipped,
            by_run=by_run,
            ssd_tier=dict(
                enabled=bool(self._ssd_cache is not None),
                ssd_dir=self.ssd_dir,
                offloaded_bundles=len(self._ssd_offloaded),
                total_ssd_bytes_local=sum(int(r.get('ssd_bytes_local',0)) for r in self._ssd_offloaded.values()),
                offload_count=self._ssd_offload_count,
                restore_count=self._ssd_restore_count,
                gc_deleted_count=self._ssd_gc_deleted_count,
                by_run=ssd_by_run,
            ),
            rank_budgets=self.allocator.rank_budgets(),
        )

    def missing(self,bundle,*,sub_start=None,sub_end=None):
        a=bundle.material_start if sub_start is None else sub_start
        z=bundle.material_end if sub_end is None else sub_end
        if not (bundle.material_start<=a<z<=bundle.material_end):
            return (('out_of_bounds',-1,a,z),)
        # The retained tail is recomputed. Only its preceding causal window is
        # needed from the old deep SWA state. A short material simply saves 0.
        stop=max(a,z-self.tail);start=a
        missing=[]
        if stop>a:
            for layer in range(self.first_layer,self.last_layer+1):
                pages=self.state_pages(bundle,'swa_normalized',layer)
                if not covered(((p.material_start,p.material_end) for p in pages),start,stop):
                    missing.append(('swa_normalized',layer,start,stop))
        src_a=bundle.input_start+(a-bundle.material_start)
        src_z=bundle.input_start+(z-bundle.material_start)
        for layer,ratio in self.global_sources.items():
            pages=self.state_pages(bundle,'global_raw',layer)
            if not covered(((p.material_start,p.material_end) for p in pages),a,z):
                missing.append(('global_raw',layer,a,z))
            # At least every source-contained native compression group must be
            # represented. Unaligned edge groups require raw target correction.
            groups=tuple((p.material_start,p.material_end) for p in self.state_pages(bundle,'global_prenorm',layer))
            # Source phase is explicit in actual source_positions, never guessed
            # from text offsets. Full compressed source coverage is checked when
            # capture publishes its declared complete groups in its own phase.
            first=a+((-src_a)%ratio)
            stop=z-(src_z%ratio)
            if first<stop and not covered(groups,first,stop):
                missing.append(('global_prenorm',layer,first,stop))
        return tuple(missing)

    def reusable_documents(self,frames,*,now_epoch_ns=None):
        now=time.time_ns() if now_epoch_ns is None else now_epoch_ns
        # Lockstep SSD -> GPU HBM auto-restore: if a qualifying document is not resident in HBM
        # but matches an SSD-offloaded bundle (bit-identical check across all CP ranks), restore
        # it into HBM and synchronize the CP directory before qualification.
        if self._ssd_offloaded and self._ssd_cache is not None:
            restored_any=False
            for frame in frames:
                frame_run=frame.get('run_id')
                for doc in frame.get('documents',()):
                    ma,mz=doc['material_start'],doc['material_end']
                    a,z=doc['input_start'],doc['input_end']
                    eff_head=self.head if (a>0 or ma>0) else 0
                    if max(a+eff_head,frame['q_start'],frame['native_prefix_tokens'])>=min(z-self.tail,frame['q_end']):
                        continue
                    key_pair=(doc.get('mechanism_material_key'),doc['material_version'])
                    # Skip SSD restore if already resident in HBM
                    if any(
                        (hb:=self._bundles.get(hbid)) is not None
                        and (self.cross_run_reuse or hb.run_id==frame_run)
                        and hb.material_start<=ma<mz<=hb.material_end
                        for hbid in self._bundles_by_key.get(key_pair,())
                    ):
                        continue
                    ssd_cands=[]
                    for bid in sorted(self._ssd_by_key.get(key_pair,())):
                        rec=self._ssd_offloaded.get(bid)
                        if rec is None or bid in self._bundles:continue
                        same_run=1 if rec['run_id']==frame_run else 0
                        if (rec['completed_ns']>now
                                or (not self.cross_run_reuse and not same_run)
                                or rec['request_uid']==frame['request_uid']
                                or not (rec['material_start']<=ma<mz<=rec['material_end'])):
                            continue
                        vslice=doc.get('_verified_donor_slice')
                        verified_sha=doc.get('_token_ids_sha256_verified')
                        if (vslice is not None and vslice==(rec['request_uid'],ma,mz,rec['material_version'])):
                            ssd_cands.append((same_run,rec['completed_ns'],bid))
                        elif (verified_sha and ma==rec['material_start'] and mz==rec['material_end']
                                and verified_sha==rec['material_version']):
                            ssd_cands.append((same_run,rec['completed_ns'],bid))
                        else:
                            off=ma-rec['material_start']
                            if rec['token_ids'][off:off+(mz-ma)]==_doc_tokens(frame,doc):
                                ssd_cands.append((same_run,rec['completed_ns'],bid))
                    if ssd_cands:
                        _,_,best_bid=max(ssd_cands,key=lambda x:(x[0],x[1],x[2]))
                        if self.restore_bundle_from_ssd(best_bid) is not None:
                            restored_any=True
            if restored_any and hasattr(self.store,'synchronize_directory'):
                self.store.synchronize_directory()
                self._directory_dirty=False
        result=[]
        for frame in frames:
            frame_run=frame.get('run_id')
            for doc in frame.get('documents',()):
                ma,mz=doc['material_start'],doc['material_end']
                a,z=doc['input_start'],doc['input_end']
                # Mechanism identity covers the whole returned material. Only
                # this target chunk's nonprefix intersection receives credit.
                # A long material is allowed to cross any number of chunks.
                eff_head=self.head if (a>0 or ma>0) else 0
                if max(a+eff_head,frame['q_start'],frame['native_prefix_tokens'])>=min(z-self.tail,frame['q_end']):continue
                req_sha=frame.get('input_ids_sha256')
                target_tokens=None
                candidates=[]
                for bid in self._bundles_by_key.get((doc.get('mechanism_material_key'),doc['material_version']),()):
                    bundle=self._bundles.get(bid)
                    if bundle is None:continue
                    done=self._completed.get((bundle.request_uid,bundle.native_request_id))
                    same_run=1 if bundle.run_id==frame_run else 0
                    if (done is None or done>now
                            or (not self.cross_run_reuse and not same_run)
                            or bundle.request_uid==frame['request_uid']
                            or not (bundle.material_start<=ma<mz<=bundle.material_end)):continue
                    ck=(bid,ma,mz,a,z,req_sha) if req_sha else None
                    matched=self._token_match_cache.get(ck) if ck is not None else None
                    if matched is None:
                        vslice=doc.get('_verified_donor_slice')
                        verified_sha=doc.get('_token_ids_sha256_verified')
                        if (vslice is not None and vslice==(bundle.request_uid,ma,mz,bundle.material_version)):
                            matched=True
                        elif (verified_sha and ma==bundle.material_start and mz==bundle.material_end
                                and verified_sha==bundle.material_version):
                            matched=True
                        else:
                            if target_tokens is None:
                                target_tokens=_doc_tokens(frame,doc)
                            off=ma-bundle.material_start
                            matched=(bundle.token_ids[off:off+(mz-ma)]==target_tokens)
                        if ck is not None:
                            if len(self._token_match_cache)>4096:
                                self._token_match_cache.clear()
                            self._token_match_cache[ck]=matched
                    if not matched:continue
                    cand_doc=dict(doc,state_receipt_ref=bundle.bundle_id)
                    if self.missing_for_chunk(cand_doc,frame):continue
                    candidates.append((same_run,done,bundle))
                if not candidates:continue
                _,completed,bundle=max(candidates,key=lambda x:(x[0],x[1]))
                self._bundle_last_use[bundle.bundle_id]=self._logical_step
                self._bundle_hit_count[bundle.bundle_id]=self._bundle_hit_count.get(bundle.bundle_id,0)+1
                clean_doc={k:v for k,v in doc.items() if k not in ('_token_ids','_token_ids_u32','_token_ids_sha256_verified','_verified_donor_slice')}
                result.append(dict(clean_doc,request_uid=frame['request_uid'],native_request_id=frame['native_request_id'],
                    source_request_uid=bundle.request_uid,source_native_request_id=bundle.native_request_id,
                    completion_event_ref='actual-request-finish:'+bundle.request_uid+':'+str(completed),
                    source_finished_epoch_ns=completed,state_receipt_ref=bundle.bundle_id,
                    state_first_layer=self.first_layer,state_last_layer=self.last_layer,
                    source_event_ref=bundle.source_event_ref,target_event_ref=doc['source_event_ref'],
                    reuse_policy='approximate-native-state-PIC; no latent-equivalence assertion'))
        # Guarantee strictly non-overlapping skip intervals per request (prefer longest skip).
        deduped=[];claimed_by_req={}
        for item in sorted(result,key=lambda d:(-(d['input_end']-d['input_start']),d['input_start'])):
            key=(item['request_uid'],item['native_request_id'])
            occ=claimed_by_req.setdefault(key,[])
            a,z=item['input_start'],item['input_end']
            if any(x<z and a<y for x,y in occ):continue
            occ.append((a,z));deduped.append(item)
        deduped.sort(key=lambda d:(d['request_uid'],d['input_start']))
        return tuple(deduped)

    def bundle(self,receipt_ref):
        try:return self._bundles[receipt_ref]
        except KeyError:raise PageError('Unknown actual completed deep-state bundle') from None

    def pin(self,bundles,owner):
        pages=tuple(dict.fromkeys(
            p.key for b in bundles for p in b.pages
            if p.owner_rank is None or p.owner_rank==self.rank
        ))
        if not pages:return None
        return self.allocator.acquire_view(self.rank,{0:pages},owner)

    def _material_chunk_bounds(self,doc,frame):
        a=max(frame['q_start'],doc['input_start'])
        z=min(frame['q_end'],doc['input_end'])
        if a>=z:
            return None
        lo=doc['material_start']+(a-doc['input_start'])
        hi=doc['material_start']+(z-doc['input_start'])
        return lo,hi

    def missing_for_chunk(self,doc,frame):
        """Verify chunk-active SWA/global page coverage in O(chunk) instead of full bundle."""
        bundle=self.bundle(doc['state_receipt_ref'])
        bounds=self._material_chunk_bounds(doc,frame)
        if bounds is None:
            return ()
        lo,hi=bounds
        ma,mz=doc['material_start'],doc['material_end']
        if not (bundle.material_start<=ma<=lo<hi<=mz<=bundle.material_end):
            return (('out_of_bounds',-1,lo,hi),)
        missing=[]
        swa_lo=max(ma,lo-self.window_size)
        swa_stop=min(hi,max(ma,mz-self.tail))
        if swa_stop>swa_lo:
            for layer in range(self.first_layer,self.last_layer+1):
                pages=self.state_pages(bundle,'swa_normalized',layer)
                if not covered(((p.material_start,p.material_end) for p in pages
                                if p.material_start<swa_stop and p.material_end>swa_lo),swa_lo,swa_stop):
                    missing.append(('swa_normalized',layer,swa_lo,swa_stop))
        src_a=bundle.input_start+(ma-bundle.material_start)
        src_z=bundle.input_start+(mz-bundle.material_start)
        for layer,ratio in self.global_sources.items():
            raw_pages=self.state_pages(bundle,'global_raw',layer)
            if not covered(((p.material_start,p.material_end) for p in raw_pages
                            if p.material_start<hi and p.material_end>lo),lo,hi):
                missing.append(('global_raw',layer,lo,hi))
            doc_first=ma+((-src_a)%ratio)
            doc_stop=mz-(src_z%ratio)
            chk_first=max(doc_first,lo+((-((bundle.input_start+(lo-bundle.material_start))))%ratio))
            chk_stop=min(doc_stop,hi-((bundle.input_start+(hi-bundle.material_start))%ratio))
            if chk_first<chk_stop:
                gp_pages=self.state_pages(bundle,'global_prenorm',layer)
                if not covered(((p.material_start,p.material_end) for p in gp_pages
                                if p.material_start<chk_stop and p.material_end>chk_first),chk_first,chk_stop):
                    missing.append(('global_prenorm',layer,chk_first,chk_stop))
        return tuple(missing)

    def pin_for_materials(self,materials,frames,owner):
        """Pin only donor pages overlapping the active chunk (+ SWA halo & global boundary)."""
        by_uid={f['request_uid']:f for f in frames}
        max_ratio=max(self.global_sources.values(),default=2)
        keys=[]
        seen=set()
        for doc in materials:
            frame=by_uid.get(doc['request_uid'])
            if frame is None:
                continue
            bounds=self._material_chunk_bounds(doc,frame)
            if bounds is None:
                continue
            lo,hi=bounds
            bundle=self.bundle(doc['state_receipt_ref'])
            swa_lo=max(doc['material_start'],lo-self.window_size)
            for layer in range(self.first_layer,self.last_layer+1):
                for p in self.state_pages(bundle,'swa_normalized',layer):
                    if (p.owner_rank is None or p.owner_rank==self.rank) and p.material_start<hi and p.material_end>swa_lo and p.key not in seen:
                        seen.add(p.key);keys.append(p.key)
            g_lo=max(doc['material_start'],lo-max_ratio)
            g_hi=min(doc['material_end'],hi+max_ratio)
            for layer in self.global_sources:
                for kind in ('global_raw','global_prenorm'):
                    for p in self.state_pages(bundle,kind,layer):
                        if (p.owner_rank is None or p.owner_rank==self.rank) and p.material_start<g_hi and p.material_end>g_lo and p.key not in seen:
                            seen.add(p.key);keys.append(p.key)
        if not keys:
            return None
        return self.allocator.acquire_view(self.rank,{0:tuple(keys)},owner)

