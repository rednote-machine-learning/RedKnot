"""Accelerator backend helpers shared across CUDA (SM90/SM10.3) and Ascend 950DT NPU."""
import os
import sys


def _loaded_platform():
    mod = sys.modules.get("deepinfer")
    return getattr(mod, "PLATFORM", None) if mod is not None else None


def detect_accelerator_kind(*, env=None):
    """Detect 'ascend' or 'cuda' without importing torch (safe before ACL device binding)."""
    plat = _loaded_platform()
    if plat is not None:
        return "ascend" if bool(getattr(plat, "is_npu", False)) else "cuda"
    src_env = os.environ if env is None else env
    accel = src_env.get("DEEPINFER_ACCELERATOR", "").strip().lower()
    if accel in ("ascend", "npu"):
        return "ascend"
    if accel in ("cuda", "gpu"):
        return "cuda"
    if env is None:
        try:
            from deep_cluster.hardware import accelerator_kind

            kind = str(accelerator_kind()).strip().lower()
            if kind in ("ascend", "cuda"):
                return kind
        except Exception:
            pass
        if os.path.exists("/dev/davinci_manager"):
            return "ascend"
    return "cuda"


def is_npu(torch_module=None):
    plat = _loaded_platform()
    if plat is not None:
        return bool(getattr(plat, "is_npu", False))
    if torch_module is not None and hasattr(torch_module, "npu"):
        try:
            if torch_module.npu.is_available():
                return True
        except Exception:
            pass
    return detect_accelerator_kind() == "ascend"


def is_device_tensor(value):
    dev_type = getattr(getattr(value, "device", None), "type", None)
    return dev_type in ("cuda", "npu")


def device_capability(torch_module=None):
    """Return (major, minor) on CUDA or None on Ascend NPU."""
    if is_npu(torch_module):
        return None
    if torch_module is None:
        import torch as torch_module
    return torch_module.cuda.get_device_capability() if torch_module.cuda.is_available() else None


def fp8_sf_dtype(torch_module=None):
    """Return native packed scale-factor dtype: int16 on Ascend NPU, int32 on CUDA."""
    if torch_module is None:
        import torch as torch_module
    return torch_module.int16 if is_npu(torch_module) else torch_module.int32


def sf_column_stride(num_tokens, sf_dtype, *, is_gpu=None, align_bytes=None):
    """Return channel stride for packed SF [tokens, packed_channels] layout.

    CUDA SM90/SM10.3 TMA expects 16-byte column alignment (4 int32 elements).
    Ascend NPU aligns to 16 bytes when specified (8 int16 elements) or tightly packs.
    """
    itemsize = getattr(sf_dtype, "itemsize", 4)
    gpu_mode = (not is_npu()) if is_gpu is None else bool(is_gpu)
    if align_bytes is None:
        align_bytes = 16 if gpu_mode else 0
    if align_bytes <= 0:
        return max(1, num_tokens) if num_tokens > 0 else max(1, 16 // max(1, itemsize))
    align_elems = max(1, align_bytes // max(1, itemsize))
    if num_tokens <= 0:
        return align_elems
    return ((num_tokens + align_elems - 1) // align_elems) * align_elems


def resolve_fused_transform(module=None):
    """Resolve the active DeepInfer fused_norm_rope_*_cast_store_kvcache entrypoint."""
    if module is None:
        from deepinfer.model_executor.layers.tilelang_ops import fused_transform as module
    for name in ("fused_norm_rope_hadamard_cast_store_kvcache", "fused_norm_rope_cast_store_kvcache"):
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    raise ImportError("Could not locate fused_norm_rope_*_cast_store_kvcache in deepinfer.")


def assert_device_true(condition, message, *, torch_module=None):
    """Verify a required boolean tensor invariant on CUDA, Ascend NPU, or CPU.

    CUDA uses zero-sync async device assertions; Ascend NPU and CPU evaluate
    unconditionally so required runtime invariants never fail silently.
    """
    if torch_module is None:
        import torch as torch_module
    cond_all = condition.all()
    if getattr(cond_all.device, "type", None) == "cuda" and hasattr(torch_module, "_assert_async"):
        torch_module._assert_async(cond_all, message)
        return
    if not bool(cond_all.item()):
        raise RuntimeError(message)


def new_event(torch_module=None):
    if torch_module is None:
        import torch as torch_module
    if is_npu(torch_module) and hasattr(torch_module, "npu"):
        return torch_module.npu.Event()
    return torch_module.cuda.Event()


def current_stream(device=None, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    if is_npu(torch_module) and hasattr(torch_module, "npu"):
        return torch_module.npu.current_stream(device)
    return torch_module.cuda.current_stream(device)


def synchronize(torch_module=None):
    if torch_module is None:
        import torch as torch_module
    if is_npu(torch_module) and hasattr(torch_module, "npu"):
        torch_module.npu.synchronize()
    elif torch_module.cuda.is_available():
        torch_module.cuda.synchronize()


def mem_get_info(device=None, torch_module=None):
    """Return (free_bytes, total_bytes) for the active CUDA or Ascend NPU device."""
    if torch_module is None:
        import torch as torch_module
    if is_npu(torch_module) and hasattr(torch_module, "npu"):
        dev = torch_module.npu.current_device() if device is None else device
        return torch_module.npu.mem_get_info(dev)
    dev = torch_module.cuda.current_device() if device is None else device
    return torch_module.cuda.mem_get_info(dev)


def norm_weight_or_ones(weight, dim, dtype, device, *, torch_module=None):
    """Return existing RMSNorm weight or an explicit all-ones tensor when unweighted."""
    if weight is not None:
        return weight
    if torch_module is None:
        import torch as torch_module
    return torch_module.ones(dim, dtype=dtype, device=device)
