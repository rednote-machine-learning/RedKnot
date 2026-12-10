"""Hardware defaults for one host, one independent request per expert rank."""
from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    architecture: tuple
    memory_gib: float
    expert_parallel_size: int
    front_chunk_tokens: int
    offload_l2_residuals: bool

    @classmethod
    def detect(cls, expert_parallel_size=None, front_chunk_tokens=None, offload=None):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The native execution path requires a CUDA device.")
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if expert_parallel_size is None:
            if torch.distributed.is_initialized():
                from deepinfer.model_executor.parallel_utils.parallel_state import PG

                expert_parallel_size = PG.expert_parallel_group().size()
            else:
                expert_parallel_size = torch.cuda.device_count()
        return cls.for_device(
            props.name,
            (props.major, props.minor),
            props.total_memory,
            expert_parallel_size,
            front_chunk_tokens,
            offload,
        )

    @classmethod
    def for_device(cls, name, architecture, memory_bytes, ep, chunk=None, offload=None):
        if ep not in (4, 8):
            raise ValueError("Use an EP4 or EP8 allocation.")
        if architecture not in ((9, 0), (10, 3)):
            raise ValueError(f"Unsupported CUDA architecture {architecture}.")
        default = 65536 if architecture == (10, 3) else 32768
        size = default if chunk is None else chunk
        if size < 128 or size > 65536 or size % 128:
            raise ValueError("The front chunk must be page aligned and at most 65536 tokens.")
        return cls(
            name,
            architecture,
            memory_bytes / 2**30,
            ep,
            size,
            architecture == (9, 0) if offload is None else offload,
        )
