"""Native CP session ABI using actual Torch collectives and one byte arena.

Single-node NCCL does not require a fabricated RDMA bandwidth capability. This
fallback replaces only CPManager, in both arms, before user-buffer allocation.
It preserves original rank concatenation and callback/session lifetime rules.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math


@dataclass
class _Allocation:
    offset: int
    nbytes: int
    shape: tuple
    dtype: object
    tensor: object


class _Session:
    def __init__(self, manager):
        self.manager=manager;self.cursor=0;self.regions=[];self.works=[];self.active=True

    def allocate(self, shape, dtype):
        import torch
        shape=tuple(shape)
        if not self.active or any(type(x) is not int or x<0 for x in shape):
            raise ValueError('An active native CP session and actual tensor geometry are required')
        itemsize=dtype.itemsize
        nbytes=math.prod(shape)*itemsize
        offset=(self.cursor+255)//256*256
        if offset+nbytes>self.manager.num_bytes:
            raise RuntimeError('Native CP arena budget exhausted; no hidden extra gather buffer allocated')
        tensor=self.manager._arena[offset:offset+nbytes].view(dtype).view(shape)
        region=_Allocation(offset,nbytes,shape,dtype,tensor)
        self.regions.append(region);self.cursor=offset+nbytes
        self.manager.metrics['arena_high_water_bytes']=max(self.manager.metrics['arena_high_water_bytes'],self.cursor)
        return tensor


class TorchCPManager:
    def __init__(self, group, num_bytes):
        import torch
        import torch.distributed as dist
        if not dist.is_initialized() or type(num_bytes) is not int or num_bytes<=0:
            raise ValueError('A real initialized CP group and positive original arena budget are required')
        self.group=group;self._rank=dist.get_rank(group);self._size=dist.get_world_size(group)
        backend=str(dist.get_backend(group))
        from .accel_backend import is_accel_backend, current_accel_device
        if backend not in ('nccl','hccl','gloo'):
            raise ValueError('This fallback supports actual NCCL/HCCL accelerator or Gloo CPU collectives')
        self.device=current_accel_device() if is_accel_backend(backend) else torch.device('cpu')
        self._num_bytes=num_bytes;self._arena=torch.empty(num_bytes,dtype=torch.uint8,device=self.device)
        self._session=None;self._destroyed=False
        self.metrics=dict(schema='native-Torch-CP-arena-v1',backend=backend,
            rank=self._rank,world_size=self._size,arena_requested_bytes=num_bytes,
            arena_actual_storage_bytes=self._arena.untyped_storage().nbytes(),
            arena_high_water_bytes=0,collective_calls=0,collective_local_payload_bytes=0,
            staging_copy_bytes=0,inplace_reused_regions=0,wait_calls=0,
            extra_gather_storage_bytes=0,bandwidth_capability_constants_used=False)

    @property
    def rank(self):return self._rank

    @property
    def num_bytes(self):return self._num_bytes

    @contextmanager
    def session(self):
        if self._destroyed or self._session is not None:
            raise RuntimeError('Native CP session is destroyed or already active')
        current=_Session(self);self._session=current
        try:
            yield current
        finally:
            try:
                for work in current.works:work.wait()
            finally:
                current.active=False;self._session=None

    def get_inplace_tensor(self, shape, dtype):
        if self._session is None:raise RuntimeError('get_inplace_tensor requires an active native CP session')
        return self._session.allocate((self._size,*tuple(shape)),dtype)[self._rank]

    def all_gather(self, x):
        import torch
        import torch.distributed as dist
        session=self._session
        if (session is None or not session.active or not isinstance(x,torch.Tensor)
                or x.device!=self.device):
            raise RuntimeError('all_gather requires the actual session/device tensor')
        nbytes=x.numel()*x.element_size();region=None
        for candidate in session.regions:
            if (x.is_contiguous() and candidate.dtype==x.dtype
                    and candidate.nbytes==nbytes*self._size
                    and x.data_ptr()==candidate.tensor.data_ptr()+self._rank*nbytes):
                region=candidate;break
        if region is None:
            full=session.allocate((self._size,*x.shape),x.dtype)
            full[self._rank].copy_(x)
            self.metrics['staging_copy_bytes']+=nbytes
        else:
            full=region.tensor.view(self._size,*x.shape)
            self.metrics['inplace_reused_regions']+=1
        out=full.view(torch.uint8).reshape(-1)
        own=full[self._rank].view(torch.uint8).reshape(-1)
        # NCCL supports rank-slice in-place all-gather. Gloo qualification also
        # executes this exact alias geometry rather than a disjoint surrogate.
        work=dist.all_gather_into_tensor(out,own,group=self.group,async_op=True)
        session.works.append(work)
        self.metrics['collective_calls']+=1;self.metrics['collective_local_payload_bytes']+=nbytes
        def wait():
            if not session.active or self._session is not session:
                raise RuntimeError('Native CP wait callback escaped its allocation session')
            work.wait();self.metrics['wait_calls']+=1
            return full.flatten(0,1)
        return wait

    def copy_all_gather_result(self, wait_all_gather, out):
        """Compatibility with DeepInfer CPManager.copy_all_gather_result."""
        from .accel_backend import current_accel_stream
        gathered = wait_all_gather()
        out.copy_(gathered)
        return current_accel_stream(out.device).record_event()

    def broadcast(self, x, src):
        """Compatibility with DeepInfer CPManager.broadcast."""
        import torch.distributed as dist
        assert x.is_contiguous(), "broadcast requires contiguous input"
        handle = dist.broadcast(x, src=dist.get_global_rank(self.group, src), group=self.group, async_op=True)
        def wait():
            handle.wait()
            return x
        return wait

    def snapshot(self):
        return dict(self.metrics,destroyed=self._destroyed,session_active=self._session is not None,
            arena_owner_present=self._arena is not None)

    def destroy(self):
        if self._destroyed:return
        if self._session is not None:raise RuntimeError('Cannot destroy an active native CP session')
        self._arena=None;self._destroyed=True
        # Escaped tensor aliases may retain the PyTorch storage just as in the
        # original ABI. No claim that CUDA reserved pools were returned.


def install():
    """Install before model construction; no process group or GPU operation."""
    from .accel_backend import use_native_cp_manager
    if use_native_cp_manager():
        return dict(installed=False,preserved_native_cp_manager=True,
            implementation='native_DeepEP_CPManager',
            reason='Ascend NPU preserves native UB/SHMEM BucketBuffer CPManager',
            model_forward_passes=0)
    from deepinfer.model_executor.parallel_utils import cp
    from deepinfer.model_executor.parallel_utils import userbuffer
    cp.CPManager=TorchCPManager
    userbuffer.CPManager=TorchCPManager
    return dict(installed=True,implementation='TorchCPManager',
        patched_modules=['parallel_utils.cp.CPManager','parallel_utils.userbuffer.CPManager'],
        group_backend='actual NCCL, HCCL or Gloo determined at manager construction',
        same_original_arena_budget=True,extra_gather_storage_bytes=0,
        bandwidth_constants_fabricated=False,model_forward_passes=0)
