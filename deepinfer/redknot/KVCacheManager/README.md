# `deepinfer/redknot/KVCacheManager/` — Head-Level Paging, Sparse CoW, TP Balancing & KV Transfer

Decoupled Layer-3 KV Cache Management package sitting cleanly between **Layer 1 (`deepinfer/redknot/TransparentModule/`)** and **Layer 2 (`deepinfer/model_executor/layers/redknot_attention/`)** with zero circular dependencies.

## Module Layout

| File | Responsibility |
|---|---|
| `paging.py` | `HeadPagePool` (separate Local SWA / Global C2-C1 / JL-Sketch head-level paging, lease-protected byte-budgeted LRU, deterministic `release_run`), `CoWRequestView` (zero-copy shared canonical donor pages + sparse single-page CoW clone on write), and `PagedDonorKVView`. |
| `tp_balancer.py` | Static zero-runtime-overhead load-time head permutation (`compute_balanced_tp_permutation`, `tp_load_imbalance_report`) + dynamic LPT cost-aware head scheduler with shared page-transfer deduplication (`DynamicTPHeadScheduler`). |
| `transfer.py` | Analytical `BenefitCostTransferRouter` ($\rho^* = 1 - S_b / (\text{BW} \cdot T_{\text{rebuild}})$, P1–P4 critical-path tiers, deadline fallback), `CompactionAwareAdmissionQueue`, and real multi-rank asynchronous P2P transfer executor `DistributedKVTransferEngine` (`dist.batch_isend_irecv` across Gloo / NCCL / HCCL). |
| `adapters.py` | Thin `SSDBackedPagePoolBridge` bridging `TransparentModule` `SSDHBMKVCacheManager` ↔ `HeadPagePool` ↔ `redknot_attention` `DonorKVView`. |
