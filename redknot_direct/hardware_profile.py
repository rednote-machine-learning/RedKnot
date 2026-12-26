"""Hardware defaults and capacity preflight for single-host EP4/EP8 execution."""
from __future__ import annotations

from dataclasses import dataclass
import math
from .device_backend import detect_accelerator_kind, is_npu
from .selector import HEAD128_THRESHOLD, parse_keep_pct

ASCEND_950_DEFAULT_CHUNK = 8192
ASCEND_950_DEFAULT_STAGE_CAPACITY = 20480
ASCEND_950_DEFAULT_MEMORY_FRACTION = 0.90
ASCEND_950_DEFAULT_BANK_RESIDENCY = "host"
CUDA_DEFAULT_MEMORY_FRACTION = 0.60
CONSUMER_TAIL_ROWS = 140


def default_max_model_len(length):
    headroom = 16384 if length > 262144 else 8192
    return ((length + headroom + 127) // 128) * 128


def _is_verified_ascend_950(name, architecture):
    if isinstance(architecture, tuple) and architecture == ("ascend", 950):
        return True
    if isinstance(name, str) and "ascend" in name.lower() and "950" in name.lower():
        return True
    return False


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    architecture: tuple
    memory_gib: float
    expert_parallel_size: int
    front_chunk_tokens: int
    offload_l2_residuals: bool
    backend: str = "cuda"
    default_memory_fraction: float = CUDA_DEFAULT_MEMORY_FRACTION
    default_stage_capacity: int = 65536
    bank_residency: str = "device"

    @classmethod
    def detect(cls, expert_parallel_size=None, front_chunk_tokens=None, offload=None, *, residency=None):
        import torch

        npu_mode = is_npu(torch)
        if not npu_mode and not torch.cuda.is_available():
            raise RuntimeError("The native execution path requires a CUDA or Ascend 950DT device.")
        if npu_mode and hasattr(torch, "npu"):
            dev = torch.npu.current_device()
            props = torch.npu.get_device_properties(dev)
            dev_count = torch.npu.device_count()
        else:
            dev = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev)
            dev_count = torch.cuda.device_count()
        if expert_parallel_size is None:
            if torch.distributed.is_initialized():
                from deepinfer.model_executor.parallel_utils.parallel_state import PG

                expert_parallel_size = PG.expert_parallel_group().size()
            else:
                expert_parallel_size = dev_count
        if npu_mode or "ascend" in str(getattr(props, "name", "")).lower():
            name = str(getattr(props, "name", ""))
            if "950" not in name.lower():
                raise ValueError(
                    f"Unsupported Ascend device {name!r}; only Ascend 950DT (EP8) is verified."
                )
            arch = ("ascend", 950)
            backend = "ascend"
        else:
            name = props.name
            arch = (props.major, props.minor)
            backend = "cuda"
        return cls.for_device(
            name,
            arch,
            props.total_memory,
            expert_parallel_size,
            front_chunk_tokens,
            offload,
            backend=backend,
            residency=residency,
        )

    @classmethod
    def for_device(
        cls,
        name,
        architecture,
        memory_bytes,
        ep,
        chunk=None,
        offload=None,
        *,
        backend=None,
        residency=None,
    ):
        is_ascend = (
            backend == "ascend"
            or (isinstance(architecture, tuple) and len(architecture) >= 1 and architecture[0] == "ascend")
            or (isinstance(name, str) and "ascend" in name.lower())
        )
        if residency is not None and residency not in ("host", "device"):
            raise ValueError(f"Unsupported bank residency {residency!r}; expected 'host' or 'device'.")
        if is_ascend:
            if not _is_verified_ascend_950(name, architecture):
                raise ValueError(
                    f"Unsupported Ascend device {name!r} (architecture={architecture!r}); "
                    "only Ascend 950DT (EP8) is verified."
                )
            if ep != 8:
                raise ValueError("Ascend 950DT currently supports single-host EP8 only.")
            size = ASCEND_950_DEFAULT_CHUNK if chunk is None else chunk
            if size < 128 or size > 65536 or size % 128:
                raise ValueError("The front chunk must be page aligned and at most 65536 tokens.")
            return cls(
                name=name,
                architecture=("ascend", 950),
                memory_gib=memory_bytes / 2**30,
                expert_parallel_size=ep,
                front_chunk_tokens=size,
                offload_l2_residuals=True if offload is None else offload,
                backend="ascend",
                default_memory_fraction=ASCEND_950_DEFAULT_MEMORY_FRACTION,
                default_stage_capacity=max(ASCEND_950_DEFAULT_STAGE_CAPACITY, size),
                bank_residency=ASCEND_950_DEFAULT_BANK_RESIDENCY if residency is None else residency,
            )

        if ep not in (4, 8):
            raise ValueError("Use an EP4 or EP8 allocation.")
        if architecture not in ((9, 0), (10, 3)):
            raise ValueError(f"Unsupported CUDA architecture {architecture}.")
        default = 65536 if architecture == (10, 3) else 32768
        size = default if chunk is None else chunk
        if size < 128 or size > 65536 or size % 128:
            raise ValueError("The front chunk must be page aligned and at most 65536 tokens.")
        return cls(
            name=name,
            architecture=architecture,
            memory_gib=memory_bytes / 2**30,
            expert_parallel_size=ep,
            front_chunk_tokens=size,
            offload_l2_residuals=architecture == (9, 0) if offload is None else offload,
            backend="cuda",
            default_memory_fraction=CUDA_DEFAULT_MEMORY_FRACTION,
            default_stage_capacity=max(65536, size),
            bank_residency="device" if residency is None else residency,
        )


@dataclass(frozen=True)
class ExecutionConfig:
    backend: str
    front_chunk_tokens: int | None
    stage_capacity: int
    memory_fraction: float
    bank_residency: str


def resolve_execution_config(
    *,
    profile=None,
    backend=None,
    length=None,
    front_chunk=None,
    stage_capacity=None,
    memory_fraction=None,
    bank_residency=None,
    env=None,
):
    """Single source of truth for execution defaults across launcher, dry-run, and bench_repro."""
    if profile is not None:
        resolved_backend = profile.backend
        default_chunk = profile.front_chunk_tokens
        default_mem = profile.default_memory_fraction
        default_res = profile.bank_residency
    else:
        resolved_backend = backend or detect_accelerator_kind(env=env)
        if resolved_backend not in ("cuda", "ascend"):
            raise ValueError(f"Unsupported backend {resolved_backend!r}.")
        default_chunk = ASCEND_950_DEFAULT_CHUNK if resolved_backend == "ascend" else None
        default_mem = (
            ASCEND_950_DEFAULT_MEMORY_FRACTION if resolved_backend == "ascend" else CUDA_DEFAULT_MEMORY_FRACTION
        )
        default_res = ASCEND_950_DEFAULT_BANK_RESIDENCY if resolved_backend == "ascend" else "device"

    resolved_chunk = front_chunk if front_chunk is not None else default_chunk
    if resolved_chunk is not None and (resolved_chunk < 128 or resolved_chunk > 65536 or resolved_chunk % 128):
        raise ValueError("--front-chunk must be a multiple of 128 between 128 and 65536.")

    if stage_capacity is not None:
        resolved_cap = stage_capacity
    elif resolved_backend == "ascend":
        resolved_cap = ASCEND_950_DEFAULT_STAGE_CAPACITY
    else:
        resolved_cap = 106496 if (length is not None and length > 262144) else 65536
    if resolved_chunk is not None and resolved_cap < resolved_chunk:
        if stage_capacity is not None:
            raise ValueError(
                f"Resolved stage_capacity={resolved_cap} must be >= front_chunk={resolved_chunk}."
            )
        resolved_cap = resolved_chunk
    if resolved_cap < 128 or resolved_cap % 128:
        raise ValueError("stage_capacity must be a positive multiple of 128.")

    resolved_mem = default_mem if memory_fraction is None else memory_fraction
    if not (0.0 < resolved_mem <= 1.0):
        raise ValueError(f"memory_fraction must be in (0, 1], got {resolved_mem!r}.")

    if bank_residency is None or bank_residency == "auto":
        resolved_res = default_res
    elif bank_residency in ("host", "device"):
        resolved_res = bank_residency
    else:
        raise ValueError(f"Unsupported bank_residency {bank_residency!r}; expected 'auto', 'host', or 'device'.")

    return ExecutionConfig(
        backend=resolved_backend,
        front_chunk_tokens=resolved_chunk,
        stage_capacity=resolved_cap,
        memory_fraction=resolved_mem,
        bank_residency=resolved_res,
    )


def estimate_max_stage_rows(length, documents, keep_pct, *, online_head=None, complete_consumer=True):
    """Return upper bound on selected rows for one sparse arm (body + heads + tail + non-doc + consumer)."""
    if not documents:
        return length
    spec = parse_keep_pct(keep_pct)
    body_tokens = sum(int(d["input_end"]) - int(d["input_start"]) for d in documents)
    non_doc_tokens = length - body_tokens
    head_width = online_head if online_head is not None else (128 if length >= HEAD128_THRESHOLD else 64)
    head_tokens = sum(min(head_width, int(d["input_end"]) - int(d["input_start"])) for d in documents)
    tail_tokens = len(documents) * 128
    final_fraction = spec.cumulative_fractions[-1]
    eligible = max(0, math.ceil(final_fraction * body_tokens) - tail_tokens)
    selected_body = min(body_tokens, tail_tokens + eligible + head_tokens)
    suffix_tokens = length - int(documents[-1]["input_end"])
    consumer_extra = max(0, CONSUMER_TAIL_ROWS - suffix_tokens) if complete_consumer else 0
    return min(length, non_doc_tokens + selected_body + consumer_extra)


def check_stage_capacity(
    group_name,
    rows,
    arms,
    stage_capacity,
    *,
    online_head=None,
    complete_consumer=True,
):
    """Fail fast before offline bank build when a group's sparse arm exceeds stage_capacity."""
    for arm in arms:
        if arm == "full":
            continue
        for row in rows:
            length = len(row["input_ids"])
            head_val = online_head if online_head is not None else row.get("online_head")
            needed = estimate_max_stage_rows(
                length,
                row.get("documents", ()),
                arm,
                online_head=head_val,
                complete_consumer=complete_consumer,
            )
            if needed > stage_capacity:
                raise ValueError(
                    f"Group {group_name!r} arm {arm!r} case {row.get('index')} requires up to {needed} selected rows "
                    f"(length={length}, docs={len(row.get('documents', ()))}) exceeding stage_capacity={stage_capacity}. "
                    "Reduce --keep-pct or pass a larger --stage-capacity if device HBM permits."
                )
