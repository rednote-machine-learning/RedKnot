"""Actual page-level copy-on-write behind request-local metadata transactions.

Only the touched page is cloned. The clone is modified before publication and
adopted without a second copy; canonical pages remain read-only. This module
does not imply that bank KV sharing skips query-head attention computation.
"""
from dataclasses import asdict
import time

from ..pages import PageError
from .tensor_store import TensorPageStore


class CowCleanupPending(PageError):
    def __init__(self, operation_id, message):
        super().__init__(message)
        self.operation_id = operation_id


class CowTensorPageStore(TensorPageStore):
    """Controlled clone -> private modification -> immutable seal path.

    ``modifier`` receives only the unpublished private clone. Native model
    correctors must not retain that mutable reference after returning. A failed
    modifier with escaped aliases retains reservation/source pins until actual
    C++ storage expires and cleanup can be confirmed.
    """

    def __init__(self, allocator, rank_devices, specs):
        super().__init__(allocator, rank_devices)
        self.specs = dict(specs)
        self._cow_pending = {}
        self._cow_retirements = {}
        self._cow_released_requests = set()
        self.cow_operations = []

    def write(self, manager, plan, modifier):
        """Execute one authoritative request write; same sealed write is free."""
        with self._lock:
            active = manager.validate_plan(plan, statuses=('PREPARED', 'ISSUED', 'SEALED'))
            if active.status == 'SEALED':
                return active
            if active.operation_id in self._cow_pending:
                raise CowCleanupPending(active.operation_id, 'Previous private write needs cleanup, not recomputation')
            if active.status == 'PREPARED':
                active = manager.mark_write_issued(active.operation_id)
            self._cow_pending[active.operation_id] = dict(plan=active, tensor=None,
                adopted_handle=None, weak_storage=None, clone_issued=False, failed=False)
        try:
            import torch
            spec = self.specs.get(active.source_key,
                self.specs.get((active.source_key.layer, active.source_key.component),
                               self.specs.get(active.source_key.component)))
            if spec is None:
                raise PageError('Exact physical producer component spec is missing')
            if (spec.nbytes(active.source_key) != active.nbytes
                    or spec.nbytes(active.private_key) != active.nbytes):
                raise PageError('Actual component geometry differs from the CoW reservation')
            record = self._cow_pending[active.operation_id]
            started = time.perf_counter()
            with self.borrow(active.source_lease) as values:
                source = values[active.source_key]
                source_version = source._version
                source_pointer = source.untyped_storage().data_ptr()
                record['clone_issued'] = True
                # Only the persistent clone allocation leaves native inference
                # mode. The actual model correction below runs in its original
                # caller context, and the clone keeps a real version counter.
                record['tensor'] = self._owned_tensor_copy(source)
                if (record['tensor'].untyped_storage().nbytes() != active.nbytes
                        or record['tensor'].untyped_storage().data_ptr() == source_pointer):
                    raise PageError('First write did not create one exact independent private page')
                copy_s = time.perf_counter() - started
                modify_started = time.perf_counter()
                modifier(record['tensor'])
                modify_s = time.perf_counter() - modify_started
                if source._version != source_version:
                    raise PageError('A write modified its canonical/previous-generation source')
                del source
            fields = dict(cow_operation_id=active.operation_id, request_id=active.request_id,
                source_key=asdict(active.source_key), private_key=asdict(active.private_key),
                clone_complete=True, write_complete=True, exclusive_private_storage=True,
                sealed=True, source_unchanged=True, clone_bytes=active.nbytes,
                copy_enqueue_s=copy_s, private_modification_enqueue_s=modify_s,
                source_storage_pointer=source_pointer, mutation_before_publication=True,
                additional_copy_workspace_bytes=0, LLM_requests=0,
                allocation_inference_mode_disabled=True, version_counter_available=True,
                private_clone_is_inference=False, modifier_inference_mode=torch.is_inference_mode_enabled(),
                numerical_reference_model_passes=0)
            handle, receipt = self.adopt_reserved_tensor(active.rank, active.private_key,
                active.reservation_id, spec, record['tensor'], source_lease=active.source_lease,
                source_key=active.source_key, receipt_fields=fields)
            record['adopted_handle'] = handle
            record['tensor'] = None
            sealed = manager.commit_write(active.operation_id, handle, receipt)
            self._cow_pending.pop(active.operation_id)
            self.cow_operations.append(receipt)
            return sealed
        except BaseException as error:
            # A modifier traceback may itself retain a tensor argument. Remove
            # that traceback before testing actual storage lifetime; genuine
            # escaped aliases still keep the reservation occupied.
            failure = type(error).__name__ + ': ' + str(error)
            error.__traceback__ = None
            self._cow_pending[active.operation_id]['failed'] = True
            try:
                self.cleanup_write(manager, active)
            except BaseException as cleanup_error:
                raise CowCleanupPending(active.operation_id,
                    failure + '; cleanup pending: ' + str(cleanup_error)) from None
            raise PageError(failure) from None

    def cleanup_write(self, manager, plan):
        """Retry only resource cleanup. Never re-execute clone or modifier."""
        from torch.multiprocessing.reductions import StorageWeakRef
        active = manager.validate_plan(plan, statuses=('ISSUED',))
        record = self._cow_pending.get(active.operation_id)
        if record is None:
            raise PageError('No backend-owned pending write for this operation')
        if not record['failed']:
            raise PageError('A live writer cannot be cleaned up concurrently')
        if record['adopted_handle'] is not None:
            record['tensor'] = None
            receipt = self.discard_unpublished_tensor(active.rank, active.private_key,
                active.reservation_id, record['adopted_handle'])
            if receipt.get('cleanup_complete') is not True:
                raise CowCleanupPending(active.operation_id, 'Unpublished private storage still has aliases')
        else:
            tensor = record['tensor']
            if tensor is not None:
                self._sync(tensor)
                record['weak_storage'] = StorageWeakRef(tensor.untyped_storage())
                record['tensor'] = None
                del tensor
            weak = record['weak_storage']
            if weak is not None and not weak.expired():
                raise CowCleanupPending(active.operation_id, 'Failed private clone storage still has aliases')
            receipt = self._receipt(active.rank, 'cleanup_failed_CoW_stage',
                physical_nbytes=active.nbytes if record['clone_issued'] else 0,
                destination_allocation_released=True, cleanup_complete=True,
                actual_storage_expired=True)
        receipt = dict(receipt, cow_operation_id=active.operation_id,
            request_id=active.request_id, source_key=asdict(active.source_key),
            private_key=asdict(active.private_key), physical_nbytes=active.nbytes,
            cleanup_complete=True, destination_allocation_released=True,
            operation_quiescent=True, private_allocation_released=True)
        manager.abort_write(active.operation_id, receipt)
        self._cow_pending.pop(active.operation_id)
        self.cow_operations.append(receipt)
        return receipt

    def pending_cow_operations(self):
        return tuple(sorted(self._cow_pending))

    def release_request(self, manager, request_id):
        """Drop request pins and physically retire only this request's pages."""
        released = manager.release_request(request_id)
        if request_id in self._cow_released_requests:
            return released
        if released.private_keys:
            eviction = self._cow_retirements.get(request_id)
            if eviction is None:
                keys = tuple(k for k in released.private_keys
                             if self.allocator.inspect_page(released.rank, k) is not None)
                if keys:
                    eviction = self.allocator.evict_keys(released.rank, keys)
                    self._cow_retirements[request_id] = eviction
            if eviction is None:
                self._cow_released_requests.add(request_id)
                return released
            result = self.evict(eviction)
            if isinstance(result, dict):
                raise PageError('Released private pages retain actual aliases; retirement still occupies capacity')
            del self._cow_retirements[request_id]
        self._cow_released_requests.add(request_id)
        return released
