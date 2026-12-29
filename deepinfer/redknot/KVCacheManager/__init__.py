"""RedKnot-MLA KV Cache Management Layer (`redknot_kvcache_management`).

Decoupled Layer-3 infrastructure providing:
  - Head-Level Paging & Sparse Page-Level Copy-on-Write (`HeadPagePool`, `CoWRequestView`)
  - Static & Dynamic TP Head Load Balancing (`compute_balanced_tp_permutation`, `DynamicTPHeadScheduler`)
  - Benefit-Cost KV Brick Routing & Real Multi-Rank P2P Transfer (`BenefitCostTransferRouter`,
    `CompactionAwareAdmissionQueue`, `DistributedKVTransferEngine`)
  - Thin SSD <-> PagePool <-> DonorKVView bridge (`SSDBackedPagePoolBridge`)
"""
from .adapters import SSDBackedPagePoolBridge
from .gc_reaper import KVLifecycleReaper, LifecyclePolicy
from .paging import (
    CapacityError,
    CoWRequestView,
    HeadPagePool,
    PagedDonorKVView,
    PageKey,
    PageLease,
    PageRecord,
    PagingError,
)
from .tp_balancer import (
    DynamicTPHeadScheduler,
    HeadWorkItem,
    RankBudget,
    ScheduledPageTransfer,
    TPWorkPlan,
    apply_head_permutation,
    compute_balanced_tp_permutation,
    tp_load_imbalance_report,
)
from .transfer import (
    DEEPSEEK_V41_FLASH_MEMORY_LAYOUT,
    HARDWARE_PROFILES,
    BenefitCostTransferRouter,
    BrickDescriptor,
    CompactionAwareAdmissionQueue,
    DistributedKVTransferEngine,
    HardwareLinkProfile,
    ModelKVMemoryLayout,
    PeerTransferOp,
    TransferDecision,
)

__all__ = [
    "PagingError",
    "CapacityError",
    "PageKey",
    "PageRecord",
    "PageLease",
    "HeadPagePool",
    "CoWRequestView",
    "PagedDonorKVView",
    "compute_balanced_tp_permutation",
    "tp_load_imbalance_report",
    "apply_head_permutation",
    "RankBudget",
    "HeadWorkItem",
    "ScheduledPageTransfer",
    "TPWorkPlan",
    "DynamicTPHeadScheduler",
    "HardwareLinkProfile",
    "HARDWARE_PROFILES",
    "ModelKVMemoryLayout",
    "DEEPSEEK_V41_FLASH_MEMORY_LAYOUT",
    "BrickDescriptor",
    "TransferDecision",
    "BenefitCostTransferRouter",
    "CompactionAwareAdmissionQueue",
    "PeerTransferOp",
    "DistributedKVTransferEngine",
    "SSDBackedPagePoolBridge",
    "LifecyclePolicy",
    "KVLifecycleReaper",
]
