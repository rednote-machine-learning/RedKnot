"""RedKnot-MLA Cross-Prefix Multi-Agent KV Cache Reuse Subsystem for DeepInfer.

Four-layer decoupled layout:
  - Layer 1 (`deepinfer.redknot.TransparentModule`): Agent-transparent semantic unit gateway & SSD prefetch
  - Layer 2 (`deepinfer.model_executor.layers.redknot_attention`): Selectable DeepSeek-V4.1-Flash RedKnotAttention
  - Layer 3 (`deepinfer.redknot.KVCacheManager`): Head-level Local/Global paging, TP balancer, NCCL/HCCL transfer & GC
  - Layer 4 (`deepinfer.model_executor.layers.sm90.redknot_dual_bank` & `deepinfer.npu_ops.redknot_ascend_backend`)
  - Runtime (`deepinfer.redknot.runtime.{head_pic,service}`): Engine/worker & serving hooks
"""
from . import KVCacheManager, TransparentModule

__all__ = ["KVCacheManager", "TransparentModule"]
