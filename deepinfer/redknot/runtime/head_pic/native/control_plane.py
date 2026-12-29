"""Route Python metadata through DeepInfer's matching CP Gloo group.

Device tensors retain their original NCCL process group.
"""
from functools import lru_cache


@lru_cache(maxsize=None)
def metadata_group(group):
    import torch.distributed as dist
    if dist.get_backend(group) == 'gloo':
        return group
    from deepinfer.model_executor.parallel_utils.parallel_state import PG
    control = PG.cpu_cp_group
    if (group is not PG.context_parallel_group() or dist.get_backend(control) != 'gloo'
            or dist.get_process_group_ranks(control) != dist.get_process_group_ranks(group)):
        raise RuntimeError('CPU and CUDA context-parallel rank mappings differ')
    return control


def compressed_offsets(frames, ratio):
    # Same per-sequence reservation as prepare_tensor_input_v4.cpp:428.
    offsets = [0]
    for frame in frames:
        groups = frame['q_end']//ratio - frame['q_start']//ratio
        offsets.append(offsets[-1] + max(1, groups))
    return offsets


def state_slots(frames, metadata):
    if all('engine_state_id' in f for f in frames):
        return [f['engine_state_id'] for f in frames]
    if metadata.state_block_idx.device.type == 'cpu':
        return metadata.state_block_idx.tolist()
    raise ValueError('Missing scheduled state slot in native sidecar')
