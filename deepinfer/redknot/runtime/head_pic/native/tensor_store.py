"""Actual owned tensor pages behind HeadPageAllocator acknowledgements.

Logical Qhead views share physical component pages. CPU fixtures allocate real
CPU tensors; CUDA use allocates/copies real device tensors and synchronizes the
copy before READY. No prompt, model, or GPU is imported at module import time.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from threading import RLock
from uuid import uuid4
import weakref

from ..model import digest
from ..pages import PageError


@dataclass
class _TensorPage:
    tensor: object
    handle: str
    version: int
    borrows: list
    copy_event: object = None
    producer_stream: object = None
    read_fences: object = None


class TensorPageStore:
    def __init__(self, allocator, rank_devices):
        self.allocator = allocator
        self.rank_devices = dict(rank_devices)
        self.runtime_id = uuid4().hex
        self._payloads = {}
        self._retiring = {}
        self._exports = {}
        self._unpublished_retiring = {}
        self._lock = RLock()
        self.operations = []
        if not self.rank_devices or set(self.rank_devices) != set(allocator.snapshot()['by_rank']):
            raise ValueError('Explicit device for each allocator rank required')

    def _receipt(self, rank, operation, **fields):
        import torch
        from .accel_backend import is_accel_device
        device = torch.device(self.rank_devices[rank])
        is_acc = is_accel_device(device)
        return dict(backend_kind='real_backend' if is_acc else 'cpu_fixture',
                    operation=operation, runtime_id=self.runtime_id, rank=rank,
                    device=str(device), actual_tensor_operation=True,
                    actual_GPU_operation=is_acc, **fields)

    def _check(self, rank, key):
        page = self._payloads.get((rank, key))
        if page is None or page.tensor._version != page.version:
            raise PageError('Physical tensor is absent or was modified after publication')
        if page.copy_event is not None:
            from .accel_backend import current_accel_stream
            stream = current_accel_stream(page.tensor.device)
            if stream != page.producer_stream:
                stream.wait_event(page.copy_event)
                page.tensor.record_stream(stream)
        return page

    @staticmethod
    def _sync(tensor):
        from .accel_backend import is_accel_device, sync_accel_stream
        if is_accel_device(tensor):
            sync_accel_stream(tensor.device)

    @staticmethod
    def _owned_tensor_copy(payload, *, device=None):
        """Allocate persistent, version-tracked storage from native inference.

        Native model_runner executes under torch.inference_mode(). Copies made
        in that context are inference tensors and cannot expose _version.
        Only this owned storage allocation leaves that context; caller/model
        operators and CoW correction callbacks retain their original mode.
        """
        import torch
        with torch.inference_mode(False), torch.no_grad():
            source = payload.detach()
            if device is None:
                owned = source.clone(memory_format=torch.contiguous_format)
            else:
                owned = source.to(device, copy=True, memory_format=torch.contiguous_format)
        if torch.is_inference(owned) or owned.requires_grad:
            raise PageError('Owned page copies must have a normal version counter without autograd')
        # Keep the actual counter contract rather than substituting an invented
        # counter or disabling mutation detection for inference-produced input.
        _ = owned._version
        return owned

    def publish_tensor(self, rank, key, spec, payload):
        """Publish one exact physical-head page, stripped of its head axis.

        payload is [actual_storage_rows, record_elements]. For packed native
        bytes, spec.head_dim is the actual packed row width and dtype_bytes=1.
        source_layer aliases already share the same key before this call.
        """
        import torch
        with self._lock:
            if (rank, key) in self._payloads or self.allocator.lookup(rank, key) is not None:
                raise PageError('Immutable page is already resident; acquire its view instead')
            rows = spec.nbytes(key) // (spec.head_dim * spec.dtype_bytes)
            if (not isinstance(payload, torch.Tensor) or payload.ndim != 2
                    or tuple(payload.shape) != (rows, spec.head_dim)
                    or payload.element_size() != spec.dtype_bytes
                    or payload.numel() * payload.element_size() != spec.nbytes(key)
                    or (spec.source_layer is not None and key.layer != spec.source_layer)):
                raise ValueError('Payload must match actual row geometry, packed dtype and producer')
            reservation = self.allocator.reserve(rank, key, spec.nbytes(key))
            tensor = None
            try:
                # copy=True guarantees separately owned immutable storage even
                # when the producer already resides on the destination device.
                from .accel_backend import is_accel_device, current_accel_stream
                tensor = self._owned_tensor_copy(payload, device=self.rank_devices[rank])
                stream = current_accel_stream(tensor.device) if is_accel_device(tensor) else None
                event = stream.record_event() if stream is not None else None
                actual_bytes = tensor.untyped_storage().nbytes()
                if actual_bytes != spec.nbytes(key):
                    raise PageError('Actual owned storage byte count differs from reservation')
                handle = 'tensor-page-' + self.runtime_id + '-' + uuid4().hex
                receipt = self._receipt(rank, 'allocate_copy', key=asdict(key),
                    tensor_shape=list(tensor.shape), dtype=str(tensor.dtype),
                    physical_nbytes=actual_bytes, independent_owned_storage=True,
                    allocation_inference_mode_disabled=True, version_counter_available=True,
                    owned_tensor_is_inference=False, owned_tensor_requires_grad=False)
                page = _TensorPage(tensor, handle, tensor._version, [], event, stream)
                self._payloads[rank, key] = page
                ready = self.allocator.mark_ready(reservation, handle, receipt)
                self.operations.append(receipt)
                return ready
            except BaseException:
                self._payloads.pop((rank, key), None)
                del tensor
                self.allocator.cancel_reservation(reservation,
                    self._receipt(rank, 'allocation_failed_no_retained_payload'))
                raise

    @contextmanager
    def borrow(self, lease):
        """Borrow read-only aliases under an actual allocator lease.

        Retaining a borrowed tensor outside this context is detected before
        eviction, preventing false free acknowledgements while an alias lives.
        """
        with self._lock:
            if not hasattr(self.allocator, 'validate_lease'):
                raise PageError('Allocator must expose authoritative validate_lease')
            self.allocator.validate_lease(lease)
            views = {}
            borrowed_by_stream = {}
            for key in lease.keys:
                page = self._check(lease.rank, key)
                resident = self.allocator.lookup(lease.rank, key)
                if resident is None or resident.backend_handle != page.handle:
                    raise PageError('Lease no longer refers to this actual resident tensor')
                from .accel_backend import is_accel_device, current_accel_stream
                if is_accel_device(page.tensor):
                    stream = current_accel_stream(page.tensor.device)
                    if page.producer_stream != stream:
                        page.tensor.record_stream(stream)
                    borrowed_by_stream.setdefault(stream, []).append(page)
                view = page.tensor.view_as(page.tensor)
                page.borrows.append(weakref.ref(view)); views[key] = view
        try:
            yield views
        finally:
            with self._lock:
                for stream,pages in borrowed_by_stream.items():
                    finished=stream.record_event()
                    for page in pages:
                        if page.read_fences is None:page.read_fences={}
                        page.read_fences[stream]=finished
            views.clear()

    def adopt_reserved_tensor(self, rank, key, reservation_id, spec, tensor, *,
                              source_lease, source_key, receipt_fields):
        """Adopt one controlled CoW clone without copying it a second time.

        This does not mark the reservation READY. The CoW manager commits the
        returned exact handle/receipt after its own request transaction checks.
        The caller must transfer its sole mutable ownership after this call.
        """
        import torch
        with self._lock:
            lease = self.allocator.validate_lease(source_lease)
            if lease.rank != rank or source_key not in lease.keys or source_key == key:
                raise PageError('A distinct private key and exact pinned source required')
            source = self._check(rank, source_key)
            res = self.allocator.inspect_page(rank, key)
            if (res is None or res.reservation_id != reservation_id
                    or res.state != 'RESERVED' or res.refcount):
                raise PageError('Adoption requires the exact unpinned build reservation')
            if (rank, key) in self._payloads or (rank, key) in self._unpublished_retiring:
                raise PageError('Private allocation already adopted or retiring')
            nbytes = spec.nbytes(key)
            if res.nbytes != nbytes:
                raise PageError('Adopted CoW byte size differs from reservation')
            rows = nbytes // (spec.head_dim * spec.dtype_bytes)
            if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 2
                    or tuple(tensor.shape) != (rows, spec.head_dim)
                    or tensor.element_size() != spec.dtype_bytes
                    or tensor.storage_offset() != 0 or not tensor.is_contiguous()
                    or tensor.untyped_storage().nbytes() != nbytes
                    or res.nbytes != nbytes
                    or tensor.device != source.tensor.device
                    or tensor.untyped_storage().data_ptr() == source.tensor.untyped_storage().data_ptr()
                    or (spec.source_layer is not None and key.layer != spec.source_layer)):
                raise PageError('Adopted clone must own exact independent source-compatible storage')
            if torch.is_inference(tensor) or tensor.requires_grad:
                # Adoption transfers ownership and promises zero additional
                # copies. Converting an external inference tensor here would
                # silently violate that memory/copy contract. Controlled CoW
                # allocation above must create a normal tensor in the first
                # place; foreign tensors are rejected before reading _version.
                raise PageError('Adoption requires a normal version-tracked CoW clone created outside inference mode')
            from .accel_backend import is_accel_device, current_accel_stream
            stream = current_accel_stream(tensor.device) if is_accel_device(tensor) else None
            event = stream.record_event() if stream is not None else None
            handle = 'tensor-page-' + self.runtime_id + '-' + uuid4().hex
            fields = dict(receipt_fields)
            for reserved in ('backend_kind', 'operation', 'runtime_id', 'rank', 'device',
                             'actual_tensor_operation', 'actual_GPU_operation'):
                fields.pop(reserved, None)
            fields.update(key=asdict(key), tensor_shape=list(tensor.shape), dtype=str(tensor.dtype),
                          physical_nbytes=nbytes, adoption_copy_bytes=0,
                          independent_owned_storage=True, source_backend_handle=source.handle,
                          version_counter_available=True, owned_tensor_is_inference=False,
                          owned_tensor_requires_grad=False,
                          source_storage_pointer=source.tensor.untyped_storage().data_ptr(),
                          private_storage_pointer=tensor.untyped_storage().data_ptr())
            receipt = self._receipt(rank, 'adopt_reserved_CoW_tensor_without_copy', **fields)
            self._payloads[rank, key] = _TensorPage(tensor, handle, tensor._version, [], event, stream)
            self.operations.append(receipt)
            return handle, receipt

    def discard_unpublished_tensor(self, rank, key, reservation_id, backend_handle):
        """Release an uncommitted CoW allocation, retaining budget for aliases.

        Returns cleanup_complete=False while a detached/view alias still owns
        the actual storage. The manager must retain its reservation and source
        pin until a later call confirms cleanup_complete=True.
        """
        from torch.multiprocessing.reductions import StorageWeakRef
        with self._lock:
            res = self.allocator.inspect_page(rank, key)
            if (res is None or res.reservation_id != reservation_id
                    or res.state != 'RESERVED' or res.refcount):
                raise PageError('Only the exact uncommitted private reservation may be discarded')
            pages = [{'nbytes': res.nbytes}]
            identity = rank, key
            entry = self._unpublished_retiring.get(identity)
            if entry is None:
                page = self._payloads.get(identity)
                if page is None or page.handle != backend_handle:
                    raise PageError('Unpublished discard does not identify an owned allocation')
                self._check(rank,key)
                self._sync(page.tensor)
                entry = dict(handle=backend_handle, reservation_id=reservation_id,
                             weak_storage=StorageWeakRef(page.tensor.untyped_storage()))
                self._unpublished_retiring[identity] = entry
                del self._payloads[identity]
                page.tensor = None
            elif entry['handle'] != backend_handle or entry['reservation_id'] != reservation_id:
                raise PageError('Unpublished cleanup belongs to another allocation')
            complete = entry['weak_storage'].expired()
            receipt = self._receipt(rank, 'discard_unpublished_CoW_tensor',
                key=asdict(key), reservation_id=reservation_id, backend_handle=backend_handle,
                physical_nbytes=pages[0]['nbytes'], cleanup_complete=complete,
                destination_allocation_released=complete, actual_storage_expired=complete,
                CUDA_allocator_reserved_pool_released=False)
            if complete:
                del self._unpublished_retiring[identity]
                self.operations.append(receipt)
            return receipt

    def begin_export(self, lease, request_context=None):
        """Pin actual pages for tensor IPC until exact consumers are cleared."""
        with self._lock:
            active=self.allocator.validate_lease(lease)
            for key in active.keys:
                page=self._check(active.rank,key)
                if page.copy_event is not None:
                    # IPC clients have no access to this worker's local event.
                    self._sync(page.tensor)
            export_id='tensor-export-'+uuid4().hex
            pinned=self.allocator.acquire_view(active.rank,dict(active.views),export_id)
            self._exports[export_id]=dict(lease=pinned,consumers=None,issued=False,
                                         request_context=dict(request_context or {}))
            return export_id,pinned

    def register_export_consumers(self, export_id, consumers):
        from pathlib import Path
        import os
        with self._lock:
            entry=self._exports[export_id]
            if entry['consumers'] is not None or not consumers:
                raise PageError('Register exact IPC consumer identities once')
            rows=[]
            for row in consumers:
                if (type(row.get('pid')) is not int or type(row.get('start_ticks')) is not int
                        or row.get('rank')!=entry['lease'].rank):
                    raise PageError('Exact IPC rank/PID/start identity required')
                f=Path('/proc/'+str(row['pid'])+'/stat').read_text().rsplit(')',1)[1].split()
                if int(f[19])!=row['start_ticks'] or f[0]=='Z' or int(f[1])!=os.getpid():
                    raise PageError('IPC consumer is not this owner actual live child')
                rows.append(dict(rank=row['rank'],pid=row['pid'],start_ticks=row['start_ticks']))
            entry['consumers']=tuple(rows)

    def mark_export_issued(self, export_id):
        """Call before posting tensors; a raising send has unknown issue state."""
        with self._lock:
            entry=self._exports[export_id]
            if not entry['consumers']:raise PageError('Register actual consumers before tensor issue')
            if entry['issued']:raise PageError('One export must not be posted twice')
            entry['issued']=True

    def cancel_unissued_export(self, export_id):
        with self._lock:
            entry=self._exports[export_id]
            if entry['issued']:raise PageError('An issued tensor export needs actual consumer cleanup ACK')
            self.allocator.release_lease(entry['lease'].lease_id)
            del self._exports[export_id]
            return dict(export_id=export_id,export_pin_released=True,cancelled_before_IPC_issue=True)

    def acknowledge_export(self, export_id, receipt):
        from pathlib import Path
        with self._lock:
            entry=self._exports[export_id];rank=entry['lease'].rank
            if (receipt.get('all_consumers_joined') is not True
                    or receipt.get('all_aliases_released') is not True
                    or receipt.get('export_id')!=export_id or receipt.get('rank')!=rank
                    or not entry['issued'] or not entry['consumers']):
                raise PageError('Actual bound IPC rank/export/cleanup acknowledgement required')
            ACKs=receipt.get('consumer_alias_release_ACKs',())
            expected={(r['rank'],r['pid'],r['start_ticks']) for r in entry['consumers']}
            actual={(r.get('rank'),r.get('pid'),r.get('start_ticks')) for r in ACKs}
            if len(ACKs)!=len(expected) or actual!=expected:
                raise PageError('Cleanup ACK does not bind the exact registered consumers')
            for ack in ACKs:
                if (ack.get('export_id')!=export_id or ack.get('aliases_released') is not True
                        or ack.get('request_context',{})!=entry['request_context']):
                    raise PageError('Consumer cleanup belongs to another export/request or is unconfirmed')
            for row in entry['consumers']:
                try:f=Path('/proc/'+str(row['pid'])+'/stat').read_text().rsplit(')',1)[1].split()
                except FileNotFoundError:continue
                if int(f[19])==row['start_ticks'] and f[0]!='Z':
                    raise PageError('IPC consumer still exists; exported storage remains pinned')
            self.allocator.release_lease(entry['lease'].lease_id)
            del self._exports[export_id]
            import copy
            return dict(export_id=export_id,export_pin_released=True,consumer_cleanup_receipt=copy.deepcopy(receipt))

    def active_exports(self):
        import copy
        with self._lock:
            return [dict(export_id=k,rank=v['lease'].rank,keys=[asdict(x) for x in v['lease'].keys],
                         consumers=copy.deepcopy(v['consumers']),issued=v['issued'],
                         request_context=copy.deepcopy(v['request_context'])) for k,v in self._exports.items()]

    def copy_transfer(self, plan, source=None):
        """Controller callback: actual copy, no allocator acknowledgement."""
        import torch
        if plan.status != 'PLANNED':
            raise PageError('A pending allocator transfer is required')
        with self._lock:
            page = self._check(plan.src_rank, plan.key)
            if source is not None and (source.backend_handle != page.handle or source.nbytes != plan.nbytes):
                raise PageError('Transfer source residency does not name the actual tensor')
            if (plan.dst_rank, plan.key) in self._payloads:
                raise PageError('Destination tensor is already retained')
            tensor = None
            try:
                tensor = self._owned_tensor_copy(page.tensor, device=self.rank_devices[plan.dst_rank])
                self._sync(tensor)
                if tensor.untyped_storage().nbytes() != plan.nbytes:
                    raise PageError('Transferred physical bytes differ')
                handle = 'tensor-page-' + self.runtime_id + '-' + uuid4().hex
                receipt = self._receipt(plan.dst_rank, 'peer_tensor_copy',
                    transfer_id=plan.transfer_id,key=asdict(plan.key),src_rank=plan.src_rank,
                    dst_rank=plan.dst_rank, physical_nbytes=plan.nbytes,
                    allocation_inference_mode_disabled=True, version_counter_available=True,
                    owned_tensor_is_inference=False, owned_tensor_requires_grad=False,
                    distinct_destination_storage=True, transfer_complete=True)
                self._payloads[plan.dst_rank, plan.key] = _TensorPage(tensor, handle, tensor._version, [])
                self.operations.append(receipt)
                return handle, receipt
            except BaseException:
                self._payloads.pop((plan.dst_rank, plan.key), None); del tensor
                raise

    def cleanup_transfer(self, plan, source=None, error=None):
        """Controller callback: synchronize/release only this failed copy."""
        with self._lock:
            page = self._payloads.get((plan.dst_rank, plan.key))
            if page is not None:
                if any(ref() is not None for ref in page.borrows):
                    raise PageError('Cannot reclaim a failed copy with live tensor borrowers')
                self._sync(page.tensor)
                del self._payloads[plan.dst_rank, plan.key]
                page.tensor = None
            receipt = self._receipt(plan.dst_rank, 'failed_transfer_destination_cleanup',
                transfer_id=plan.transfer_id, destination_allocation_released=True,
                transfer_quiescent=True, CUDA_allocator_reserved_pool_released=False)
            self.operations.append(receipt)
            return receipt

    def execute_transfer(self, plan):
        """Convenience wrapper for a store-owned (non-controller) transfer."""
        if plan.status == 'ALREADY_RESIDENT':
            return self.allocator.lookup(plan.dst_rank, plan.key)
        try:
            handle, receipt = self.copy_transfer(plan, self.allocator.lookup(plan.src_rank, plan.key))
            return self.allocator.ack_transfer(plan.transfer_id, handle, receipt)
        except BaseException as error:
            receipt = self.cleanup_transfer(plan, error=error)
            self.allocator.fail_transfer(plan.transfer_id, receipt)
            raise

    def evict(self, plan):
        """Retire payloads, ACK only after actual C++ StorageImpl expires.

        weakref(Tensor) cannot detect detach/view aliases. StorageWeakRef wraps
        torch's storage weak pointer, so an escaped detach keeps the allocator
        RETIRING (and budget charged) even after the original Tensor is gone.
        Calling evict(plan) again polls this same retirement; it never rebuilds.
        """
        from torch.multiprocessing.reductions import StorageWeakRef
        with self._lock:
            for residency in plan.residencies:
                identity=(plan.rank,residency.key)
                if identity in self._retiring:
                    if self._retiring[identity]['plan_id']!=plan.plan_id:
                        raise PageError('Physical storage belongs to another retirement')
                    continue
                page=self._payloads.get(identity)
                if page is None or page.handle!=residency.backend_handle:
                    raise PageError('Eviction does not identify an owned physical tensor')
                from .accel_backend import is_accel_device, current_accel_stream
                if is_accel_device(page.tensor):
                    current=current_accel_stream(page.tensor.device)
                    if page.copy_event is not None:current.wait_event(page.copy_event)
                    for reader,fence in (page.read_fences or {}).items():
                        if reader != current:current.wait_event(fence)
                self._sync(page.tensor)
                entry=dict(plan_id=plan.plan_id,weak_storage=StorageWeakRef(page.tensor.untyped_storage()),
                           nbytes=page.tensor.untyped_storage().nbytes(),handle=page.handle)
                self._retiring[identity]=entry
                del self._payloads[identity]
                page.tensor=None
            pending=[self._retiring[plan.rank,r.key] for r in plan.residencies]
            expired=[entry['weak_storage'].expired() for entry in pending]
            if not all(expired):
                return self._receipt(plan.rank,'retiring_storage_aliases_live',
                    eviction_plan_id=plan.plan_id,acknowledged=False,
                    actual_storage_expired=False,retiring_physical_bytes=sum(p['nbytes'] for p in pending),
                    unexpired_storage_count=sum(not x for x in expired))
            receipt=self._receipt(plan.rank,'release_owned_tensor_storage',
                eviction_plan_id=plan.plan_id,physical_nbytes=sum(p['nbytes'] for p in pending),
                actual_storage_expired=True,payload_refs_released=True,
                CUDA_allocator_reserved_pool_released=False)
            result=self.allocator.acknowledge_eviction(plan.plan_id,receipt)
            for residency in plan.residencies:del self._retiring[plan.rank,residency.key]
            self.operations.append(receipt)
            return result

    def inventory(self):
        with self._lock:
            return [dict(rank=rank, key=asdict(key), handle=p.handle,
                         physical_nbytes=p.tensor.untyped_storage().nbytes(),
                         device=str(p.tensor.device), shape=list(p.tensor.shape))
                    for (rank, key), p in self._payloads.items()] + [
                        dict(rank=rank,key=asdict(key),handle=e['handle'],physical_nbytes=e['nbytes'],
                             state='RETIRING',actual_storage_expired=e['weak_storage'].expired())
                        for (rank,key),e in self._retiring.items()]
