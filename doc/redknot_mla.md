# RedKnot-MLA Native Integration in DeepInfer

> **Quickstart & Key Results**: See [`README_REDKNOT_MLA.md`](../README_REDKNOT_MLA.md) for the logo, 3-panel hero figure (Cost / Accuracy / QPS), technical report summary tables, and one-command 8x Huawei Ascend 950DT benchmark guide (`eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh`).


This branch (`feat/redknot-mla`) natively integrates the four-layer **RedKnot-MLA** agent-transparent cross-prefix KV cache reuse architecture for **DeepSeek-V4.1-Flash** into **DeepInfer** across both **NVIDIA SM80/SM89/SM90 (L20Y / H200)** and **Huawei Ascend 950DT (CANN 9.3, `dav-3510`)**.

---

## Native Package Layout

```text
DeepInfer/
├── csrc/
│   └── ascend/
│       └── redknot_mqa_logits_fp32.hpp              # Ascend C SIMD FP32 MQA indexer kernel (vf_mqa_logits_reduce)
├── deepinfer/
│   ├── entrypoints/
│   │   └── redknot_gateway.py                       # Agent-transparent OpenAI HTTP proxy (zero harness changes)
│   ├── model_executor/
│   │   └── layers/
│   │       ├── redknot_attention/                   # Layer 2: Decoupled selectable Attention backend
│   │       │   ├── config.py                        #   DeepSeek-V4.1-Flash 40L topology & RedKnotConfig
│   │       │   ├── protocol.py                      #   Zero-coupling attention protocol & donor views
│   │       │   ├── compaction.py                    #   L2 JL-sketch divergence selection & L3 128/128 compaction
│   │       │   ├── attention.py                     #   Selectable registry: StandardV41Attention | RedKnotAttention
│   │       │   └── kernels.py                       #   Unified dual-platform kernel dispatch & startup warmup
│   │       └── sm90/
│   │           └── redknot_dual_bank.py             # Layer 4 (NVIDIA): Zero-concat dynamic dual-bank Triton kernel
│   ├── npu_ops/
│   │   └── redknot_ascend_backend.py                # Layer 4 (Ascend): Single-base sparse MLA, FP32 MQA, CP8 unremap, ACLNN guards
│   └── redknot/
│       ├── TransparentModule/                       # Layer 1: Semantic unit splitter, HashMap registry, SSD prefetch, auto-GC
│       │   ├── message_unit_gateway.py
│       │   ├── hack_id_registry.py
│       │   ├── hack_kv_backend.py
│       │   ├── prefetch_proxy.py
│       │   ├── ssd_kv_cache.py
│       │   └── base.py
│       ├── KVCacheManager/                          # Layer 3: Head-level Local/Global paging, TP balancer, NCCL/HCCL router, GC
│       │   ├── paging.py
│       │   ├── tp_balancer.py
│       │   ├── transfer.py
│       │   ├── gc_reaper.py
│       │   └── adapters.py
│       └── runtime/                                 # Production DeepInfer engine/worker & serving runtime
│           ├── head_pic/                            #   O(1) page tracking, CP8 lockstep eviction, selective SWA/MLA hooks
│           └── service/                             #   Native serving owner, delta sidecar, worker bootstrap & HTTP API
├── eval/
│   └── redknot_multiagent/                          # 10-framework multi-agent harnesses, reproducible suite & receipts
│       ├── harnesses/                               #   OpenCode, Pi Agent, GPT-Researcher, Claude Code, RepoQA, ChatDev, ChatEval, AutoGen, SoM, CAMEL
│       ├── benchmarks/                              #   28K 3-agent A/B, SWE-Pro V2 100+100, PD disaggregation, Ascend 950DT simulator
│       └── reproducible_suite/                      #   One-command runner + SHA-256 manifest + verified results/
├── scripts/
│   └── redknot/                                     # Self-contained NVIDIA & Ascend 950DT env scripts & launchers
│       ├── env_nvidia.sh
│       ├── env_ascend950.sh
│       ├── launch_nvidia.py
│       └── launch_ascend950.py
└── tests/
    └── redknot/                                     # Isolated unit & regression tests across all 4 layers
        ├── test_redknot_attention.py
        ├── test_ascend_backend.py
        ├── test_kvcache_management.py
        ├── test_transparent_gateway_and_gc.py
        ├── test_multi_agents_harness.py
        └── test_cp_eviction_lockstep.py
```

---

## Quick Verification

```bash
# 1) Configure environment (NVIDIA or Ascend 950DT)
source scripts/redknot/env_nvidia.sh
# or: source scripts/redknot/env_ascend950.sh

# 2) Run full 4-layer offline regression suite (zero GPU required)
CUDA_VISIBLE_DEVICES="" pytest tests/redknot/ -v

# 3) Run Ascend 950DT receipt-calibrated multi-agent simulation
CUDA_VISIBLE_DEVICES="" python eval/redknot_multiagent/benchmarks/simulate_ascend950dt_multiagent.py

# 4) Reproduce live 8x NVIDIA L20Y multi-agent A/B benchmarks
bash eval/redknot_multiagent/reproducible_suite/run_repro_benchmark.sh --track 3agents_2x --restore-gpu-keeper
```
