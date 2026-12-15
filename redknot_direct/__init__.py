"""Zero-shell direct-stage non-prefix KV reuse for DeepSeek-V4.1-Flash (CUDA & Ascend 950DT)."""
from .hardware_profile import ExecutionConfig, HardwareProfile, check_stage_capacity, estimate_max_stage_rows, resolve_execution_config
from .selector import (
    DEFAULT_BENCH_KEEP_PCTS,
    DEFAULT_KEEP_PCT,
    FULL_LABEL,
    STAGE_LAYERS,
    Document,
    KeepPctSpec,
    Selector,
    keep_pct_tag,
    parse_keep_pct,
    parse_keep_pct_list,
)

__all__ = [
    "DEFAULT_BENCH_KEEP_PCTS",
    "DEFAULT_KEEP_PCT",
    "FULL_LABEL",
    "STAGE_LAYERS",
    "BankStore",
    "BoundBank",
    "DirectPrefill",
    "Document",
    "ExecutionConfig",
    "HOST_POOL",
    "HardwareProfile",
    "HostTransferPool",
    "KeepPctSpec",
    "PinnedHostPool",
    "Selector",
    "check_stage_capacity",
    "document_capture",
    "estimate_max_stage_rows",
    "keep_pct_tag",
    "parse_keep_pct",
    "parse_keep_pct_list",
    "resolve_execution_config",
]


def __getattr__(name):
    if name in ("BankStore", "BoundBank", "document_capture"):
        from . import bank_store

        return getattr(bank_store, name)
    if name in ("DirectPrefill", "HOST_POOL", "HostTransferPool", "PinnedHostPool"):
        from . import direct_prefill

        return getattr(direct_prefill, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
