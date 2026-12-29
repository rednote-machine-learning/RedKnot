<div align="center">

<img src="doc/assets/redknot_mla_logo.png" alt="RedKnot-MLA Logo" width="540" />

<h3>Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash</h3>

[![Platform](https://img.shields.io/badge/Hardware-8%C3%97%20Huawei%20Ascend%20950DT%20%7C%20NVIDIA%20H200%2FL20Y-E63946?style=flat-square)](eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh)
[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash-2563EB?style=flat-square)](doc/redknot_mla.md)
[![CANN](https://img.shields.io/badge/Ascend%20Stack-CANN%209.3%20%7C%20DeepInfer-0F172A?style=flat-square)](scripts/redknot/env_ascend950.sh)
[![Cost](https://img.shields.io/badge/SWE--Pro%20Cost-%240.025%2Ftask%20(35%C3%97--205%C3%97%E2%86%93)-16A34A?style=flat-square)](#key-results)
[![Accuracy](https://img.shields.io/badge/8--Suite%20Accuracy-82.0%25%20vs.%2082.0%25%20(0.00%20pp)-2563EB?style=flat-square)](#key-results)
[![QPS](https://img.shields.io/badge/Serving%20QPS-1.99%C3%97--4.12%C3%97%20(Mean%202.64%C3%97)-E63946?style=flat-square)](#key-results)

**RedKnot Team · AI Infrastructure & Distributed Systems Group, REDnote AI (Xiaohongshu)**  
[Technical Architecture](doc/redknot_mla.md) · [Ascend 950DT Benchmark Guide](eval/redknot_multiagent/reproducible_suite/README.md) · [Verified Live Receipts](eval/redknot_multiagent/reproducible_suite/results/) · [Unit Tests](tests/redknot/) · [RedKnot+DeepInfer README](README.md)

</div>

---

## Overview

Multi-agent LLM workflows—spanning autonomous software engineering (**OpenCode**, **Claude Code**, **Pi Agent**, **ChatDev**), repository localization (**RepoQA**), multi-hop reasoning (**AutoGen**, **Society-of-Mind**), deep web research (**GPT-Researcher**), and collaborative evaluation (**ChatEval**, **CAMEL**)—execute as DAGs of specialized subagents that repeatedly consume identical source files, tool outputs, and retrieved corpora behind distinct role prompts. Conventional exact-prefix KV caching misses **44%–69%** of uncached prefill tokens overall (**54%–87%** along the DAG critical path), driving per-task inference costs on frontier commercial APIs to **$0.88–$5.12/task**.

**RedKnot-MLA** is a non-invasive, agent-transparent cross-prefix deep-state reuse runtime built natively atop **DeepInfer** for **DeepSeek-V4.1-Flash** and optimized for **8× Huawei Ascend 950DT (96 GiB, CANN 9.3)** (with full companion operator support for NVIDIA Hopper/Ada GPUs). By physically decoupling prefix-insensitive **Local Sliding-Window Attention (SWA, W=128)** states (shared read-only zero-copy) from prefix-sensitive **Global C2/C1 Compressed MLA** states (recovered via `L0–L2` dense warmup, symmetric `128/128` guards, `L2` 64-D JL-sketch top-6% interior blocks, and C2 parity-aware sparse CoW), RedKnot-MLA physically compacts matched interior rows at **Layer 3** and executes surviving queries through mask-free fused dual-bank sparse MLA kernels (`flash_mla_sparse_fwd`) under one unified online softmax.

---

<a id="key-results"></a>
## Key Results (8× Huawei Ascend 950DT · DeepSeek-V4.1-Flash + DeepInfer)

<div align="center">
  <img src="doc/assets/redknot_mla_hero_3panel.png" alt="RedKnot-MLA Cost, Lossless Accuracy, and QPS Speedup on 8x Huawei Ascend 950DT" width="100%" />
  <p><em><strong>Figure 1 (3-Panel Overview):</strong> (a) Per-task multi-agent SWE-Pro coding cost (600K input + 25K output; 3.2× below Prefix Caching and 35×–205× below frontier commercial APIs), (b) end-to-end task accuracy fidelity across all 8 multi-agent suites (exact 82.0% = 82.0% macro parity, 0.00 pp net shift), and (c) multi-agent serving QPS speedup across 10 frameworks (1.99×–4.12×, macro mean 2.64×) on 8× Huawei Ascend 950DT. Regenerate via <code>python3 eval/redknot_multiagent/reproducible_suite/plot_redknot_hero_figures.py</code>.</em></p>
</div>

### 1. Technical Report Headline Metrics (8× Huawei Ascend 950DT)

| Dimension | Metric / Scope | Prefix Caching (8× 950DT) | **RedKnot-MLA (8× 950DT)** | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **Inference Cost** | Per-Task SWE-Pro Cost (600K in + 25K out) | \$0.080/task *(Frontier APIs: \$0.88–\$5.12)* | **\$0.025/task** *(OpenCode: **\$0.019**)* | **3.2× cheaper** *(35×–205× vs. APIs)* |
| **Task Accuracy** | 8-Framework Macro Mean (`temp=0.0`) | 82.0% | **82.0%** *(Code Agents: 95.0%–100%)* | **0.00 pp net shift (Lossless)** |
| **Serving QPS (`B=1`)** | 10-Framework Full-DAG Throughput | 1.00× | **1.99× – 4.12×** *(Mean **2.64×**)* | **Up to 4.12×** *(OpenCode)* |
| **High-Concurrency Latency** | `B=32` Wave Mean Latency (8 Frameworks) | 65.6 s | **44.9 s** | **−31.8%** *(−20.3% to −45.4%)* |
| **Fixed-Window Throughput** | Completed Tasks in 10 min (`B=16`, 8 FWs) | 285.9 tasks | **415.6 tasks** | **+45.1%** *(+25.1% to +72.0%)* |
| **HBM & KV Transfer** | Per-Rank KV HBM (`B=16`) / Single-Node Transfer | 14.7–27.2 GiB / 100% | **5.5–10.8 GiB** / **39.2%–44.3%** | **−60.5% to −64.0% HBM (3.2× cap.)** / **−55.7% to −60.8% xfer** |
| **Control-Plane Pinning** | 64K Bank Host Pin + Borrow (`page_rows=4096`) | 4.30 s *(128-row paging)* | **0.033 s** *(4.2% frag.)* | **128.4× faster** |

<details>
<summary><strong>Full Per-Framework Cost, Accuracy (8 Suites), and QPS Speedup (10 Suites) Breakdown</strong></summary>

| Framework (Dataset) | Prefix Caching Acc (%) | **RedKnot-MLA Acc (%)** | Acc Shift | **B=1 QPS Speedup** | B=32 Latency Drop | B=16 10-Min Tasks Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCode** (SWE-Pro V2) | 100.0 | **99.6** | −0.4 pp | **4.12×** | −28.3% | +41.8% (`295 → 418`) |
| **RepoQA** (ReactPy) | 100.0 | **100.0** | 0.0 pp | **3.11×** | −25.5% | +32.5% (`203 → 269`) |
| **Pi Agent** (SWE-Pro V2) | 100.0 | **99.4** | −0.6 pp | **2.87×** | −32.7% | +45.6% (`286 → 416`) |
| **ChatDev** (DevBench) | — | — | — | **2.65×** | −34.0% | +49.6% (`296 → 443`) |
| **Claude Code** (SWE-Pro V2) | 96.7 | **95.0** | −1.7 pp | **2.55×** | −25.3% | +31.8% (`311 → 410`) |
| **GPT-Researcher** (DeepResearch) | — | — | — | **2.46×** | −20.3% | +25.1% (`310 → 388`) |
| **AutoGen** (LongBench) | 69.2 | **69.0** | −0.2 pp | **2.28×** | — | — |
| **ChatEval** (FairEval) | 55.0 | **56.3** | +1.3 pp | **2.18×** | — | — |
| **Society-of-Mind** (MuSiQue) | 73.2 | **73.7** | +0.5 pp | **2.15×** | −45.4% | +72.0% (`315 → 542`) |
| **CAMEL** (BroadQA) | 61.9 | **63.0** | +1.1 pp | **1.99×** | −42.9% | +62.1% (`271 → 439`) |
| **Macro Mean** | **82.0** | **82.0** | **0.00 pp** | **2.64×** | **−31.8%** | **+45.1%** |

</details>

### 2. Verified Live Long-Context A/B Receipts on Real 8× Ascend 950DT (Reproducible in One Command)

Directly reproducible via `run_ascend950dt_benchmark.sh` on 100% real **DeepResearchBench** and **SWE-bench Pro V2** corpora (strictly paired cold-booted A/B, zero JIT compile spikes, deterministic `temperature=0.0`):

| Preset (Real Corpora) | Framework | Suite 1: P-Only QPS (`Pref → RK`) | **P-Only Speedup** | Suite 2: Coloc-192 QPS (`Pref → RK`) | **Coloc Speedup** | P90 TTFT Speedup | **Factual Accuracy** | Non-Prefix Skip |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`192k` (`B=8, N=16/8`)** | **GPT-Researcher** | `0.500 → 1.091` | **2.18×** | `0.463 → 0.937` | **2.02×** | **2.19×** | **8/8 (100%)** | `93.5%` |
| **`192k` (`B=8, N=16/8`)** | **OpenCode** | `0.516 → 1.119` | **2.17×** | `0.481 → 0.963` | **2.00×** | **2.13×** | **8/8 (100%)** | `93.4%` |
| **`192k` (`B=8, N=16/8`)** | **Pi Agent** | `0.506 → 1.119` | **2.21×** | `0.472 → 0.974` | **2.06×** | **2.18×** | **8/8 (100%)** | `93.4%` |
| **`192k` 5-Agent DAG (128K)** | **GPT-Researcher DAG** | `18.30s → 13.41s` | **1.36× E2E** | `537.0 DAGs/h` | **1.51× Mean TTFT** | **1.73× P90** | **2/2 (100%)** | `93.4%` *(cons.)* |
| **`128k` (`B=4, N=4`)** | **GPT-Researcher** | `0.720 → 1.453` | **2.02×** | `0.625 → 1.106` | **1.77×** | **2.05×** | **4/4 (100%)** | `93.5%` |
| **`128k` (`B=4, N=4`)** | **OpenCode** | `0.744 → 1.463` | **1.97×** | `0.641 → 1.158` | **1.81×** | **2.01×** | **4/4 (100%)** | `93.4%` |
| **`128k` (`B=4, N=4`)** | **Pi Agent** | `0.724 → 1.462` | **2.02×** | `0.633 → 1.156` | **1.83×** | **2.07×** | **4/4 (100%)** | `93.4%` |

- Archived live receipts: [`ascend950dt_live_192k_b8_n16_3agents_report.md`](eval/redknot_multiagent/reproducible_suite/results/ascend950dt_live_192k_b8_n16_3agents_report.md) · [`ascend950dt_live_128k_3agents_report.md`](eval/redknot_multiagent/reproducible_suite/results/ascend950dt_live_128k_3agents_report.md)

---

## Architecture & Repository Layout

RedKnot-MLA integrates cleanly into DeepInfer across four decoupled layers (**zero modifications to upstream DeepInfer source files**):

```text
DeepInfer-RedKnot-MLA/
├── README_REDKNOT_MLA.md                        # Project overview, key figures & Ascend 950DT quickstart
├── doc/
│   ├── redknot_mla.md                                   # Deep-dive 4-layer architecture & API guide
│   └── assets/
│       ├── redknot_mla_logo.png                         # Project header banner logo
│       └── redknot_mla_hero_3panel.{png,svg}            # 3-panel hero figure (Cost · Accuracy · QPS)
├── csrc/ascend/
│   └── redknot_mqa_logits_fp32.hpp                      # Ascend C SIMD FP32 MQA sparse indexer reduction patch
├── deepinfer/
│   ├── entrypoints/redknot_gateway.py                   # Layer 1: Zero-modification OpenAI/Anthropic transparent proxy
│   ├── model_executor/layers/
│   │   ├── redknot_attention/                           # Layer 2: Selectable RedKnotAttention & L3 compaction planner
│   │   └── sm90/redknot_dual_bank.py                    # Layer 4 (NVIDIA SM90): Zero-concat dual-bank Triton kernel
│   ├── npu_ops/redknot_ascend_backend.py                # Layer 4 (Ascend 950DT): Single-base sparse MLA, CP8 unremap, ACLNN guards
│   └── redknot/
│       ├── TransparentModule/                           # Layer 1: Semantic unit splitter, HashMap, SSD prefetch, auto-GC
│       ├── KVCacheManager/                              # Layer 3: Decoupled Local/Global paging, TP balancer, HCCL/NCCL router
│       └── runtime/                                     # Production CP8/EP8 DeepInfer hooks, O(1) span matcher & HTTP service
├── scripts/redknot/
│   ├── env_ascend950.sh / launch_ascend950.py           # Huawei Ascend 950DT (CANN 9.3) env & service launcher
│   └── env_nvidia.sh    / launch_nvidia.py              # NVIDIA H200 / L20Y env & service launcher
├── eval/redknot_multiagent/
│   ├── harnesses/                                       # 10 multi-agent workflow harnesses (OpenCode, Pi, GPTR, Claude Code, ...)
│   ├── benchmarks/
│   │   ├── bench_ascend950dt_repro.py                   # Ascend 950DT reproducible benchmark orchestrator (28k/128k/192k/scaling)
│   │   └── bench_3agents_2x_qps_repro.py                # Paired live A/B benchmark engine (P-Only, Coloc+Accuracy, 5-Agent DAG, PD)
│   └── reproducible_suite/
│       ├── run_ascend950dt_benchmark.sh                 # One-command 8x Ascend 950DT benchmark runner
│       ├── run_repro_benchmark.sh                       # One-command 8x NVIDIA L20Y/H200 benchmark runner
│       ├── plot_redknot_hero_figures.py                 # Reproducible 3-panel hero chart generator
│       └── results/                                     # Verified live JSON/MD receipts & SHA-256 manifests
└── tests/redknot/                                       # 59 isolated unit & bit-exact regression tests across all 4 layers
```

---

## Quick Start: How to Run & Reproduce on 8× Huawei Ascend 950DT

### 1. Prerequisites

| Component | Verified Version / Requirement |
| :--- | :--- |
| **Hardware** | `8× Huawei Ascend 950DT (91.75 GiB usable HBM/NPU; 734 GiB total)` · Dual-socket Kunpeng `aarch64` host |
| **CANN & NPU Stack** | `CANN 9.3.0.P256`, `HCCL`, `torch-npu`, DeepInfer Ascend native build (`/opt/deepinfer-build/native-env.sh`) |
| **Python Environment** | `/opt/deepinfer-venv/bin/python3` (Python 3.12 + `torch`, `torch_npu`, `tokenizers`, `orjson`, `pytest`) |
| **Model Checkpoint** | HuggingFace [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) *(auto-resolved via `huggingface_hub`, or override via `--model-path` / `REDKNOT_MODEL_PATH`)* |

### 2. Environment Setup

```bash
cd RedKnot-MLA                  # your cloned repository directory

# Load CANN 9.3 native environment and RedKnot-MLA Ascend 950DT defaults
export DEEPINFER_CANN_VERSION=9.3.0.P256
source /opt/deepinfer-build/native-env.sh
source scripts/redknot/env_ascend950.sh

# Network interface for CP8/EP8 HCCL + GLOO collectives (auto-detected by the benchmark runner)
export HCCL_SOCKET_IFNAME=eth0
export GLOO_SOCKET_IFNAME=eth0
export HCCL_IF_IP=$(ip -4 addr show eth0 | awk '/inet / {sub(/\/.*/, "", $2); print $2; exit}')
unset ASCEND_VISIBLE_DEVICES
```

### 3. Step-1 Verification: Offline Regression Suite & Preflight (`~10s`, Zero NPU Usage)

Run the 59-test unit & bit-exactness regression gate plus offline corpus/tokenizer/gateway validation before launching live 8-card NPU serving:

```bash
# Run all 4-layer unit & regression tests (compaction, Ascend backend, KV manager, transparent gateway)
PYTHONPATH=. /opt/deepinfer-venv/bin/python3 -m pytest tests/redknot/ -q

# Dry-run the Ascend 950DT reproducible benchmark (validates real corpora, tokenizer & Layer-1 gateway offline)
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset 192k --dry-run
```

### 4. Step-2 One-Command Live A/B Benchmark on 8× Ascend 950DT

The benchmark runner automatically boots `Prefix Caching` (Arm A) and `Prefix + RedKnot-MLA` (Arm B) back-to-back on `:18410` with identical cold-boot settings, kernel/graph warmup, and zero-leak cleanup, then archives verified `report.{json,md}` receipts into `eval/redknot_multiagent/reproducible_suite/results/`:

```bash
# (A) Flagship 192K Long-Context + High-Concurrency A/B (~11 min)
#     192K real corpora, B=8, N=16 P-Only, N=8 Coloc@192tok (+Accuracy), 128K 5-Agent DAG
#     Verified result: 2.17x–2.21x P-Only QPS | 2.00x–2.06x Coloc QPS | 8/8 (100%) Accuracy
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset 192k --model-path deepseek-ai/DeepSeek-V4.1-Flash

# (B) Standard 128K Long-Context A/B (~9 min)
#     128K real corpora, B=4, N=4, 96K 5-Agent DAG
#     Verified result: 1.97x–2.02x P-Only QPS | 1.77x–1.83x Coloc QPS | 4/4 (100%) Accuracy
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset 128k

# (C) Fast 28K Smoke A/B (~6 min)
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset 28k

# (D) Extended Concurrency Scaling Sweep at 128K (B=1,2,4,8,16)
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset scaling

# (E) Run both 128K + 192K sequentially and regenerate the 3-panel hero figure
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset all --plot
```

> **Production Default Calibration (Technical Report Section 3.7):**  
> `full_pic_page_rows=4096` · `min_compaction_skip_ratio=0.20` (`min_rows=256`) · `shallow_warmup_layers=3 (L0–L2)` · `retained_head/tail=128/128` · `interior_div_blocks=256-row@6%` · `anchor_stride=32 (min_span=160)` · `head_cache_mode=auto_hbm (4.0 GiB reserve)` · `max_num_batched_tokens=65536`.

### 5. Serving Live Multi-Agent Frameworks (Zero Agent Code Changes)

To serve **OpenCode**, **Pi Agent**, **Claude Code**, or **GPT-Researcher** transparently without modifying a single line of agent framework code:

```bash
# Terminal 1: Start DeepInfer + RedKnot-MLA runtime on 8x Ascend 950DT (:18410)
PYTHONPATH=. /opt/deepinfer-venv/bin/python3 scripts/redknot/launch_ascend950.py \
  --model-path deepseek-ai/DeepSeek-V4.1-Flash \
  --port 18410 \
  --arm native_prefix_plus_unified \
  --max-model-len 204800 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 65536 \
  --gpu-memory-utilization 0.92 \
  --hbm-reserve-gib 4.0

# Terminal 2: Start Layer-1 Agent-Transparent Gateway (:18411 -> :18410)
PYTHONPATH=. /opt/deepinfer-venv/bin/python3 -m deepinfer.entrypoints.redknot_gateway \
  --listen-port 18411 \
  --upstream-url http://127.0.0.1:18410

# Terminal 3: Point any unmodified OpenAI/Anthropic agent CLI at :18411
export OPENAI_BASE_URL=http://127.0.0.1:18411/v1
export OPENAI_API_KEY=sk-redknot-workflow-001   # shared key scopes per-workflow KV reuse & auto-GC
```

### 6. Regenerating the 3-Panel Hero Figure & NVIDIA Companion Benchmarks

```bash
# Regenerate doc/assets/redknot_mla_hero_3panel.{png,svg} (300 DPI PNG + vector SVG)
python3 eval/redknot_multiagent/reproducible_suite/plot_redknot_hero_figures.py

# Companion 8x NVIDIA H200 / L20Y reproducible suite (SM90 dual-bank Triton backend)
bash eval/redknot_multiagent/reproducible_suite/run_repro_benchmark.sh --track 3agents_2x
```

---

## Citation

If you find **RedKnot-MLA** useful in your research or production multi-agent infrastructure, please cite:

```bibtex
@techreport{redknot_mla_2026,
  title   = {RedKnot-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash},
  author  = {{RedKnot Team, AI Infrastructure \& Distributed Systems Group, Xiaohongshu}},
  year    = {2026},
  url     = {https://github.com/rednote-machine-learning/RedKnot}
}

@article{liu2026redknot,
  title   = {RedKnot: Efficient Long-Context LLM Serving with Head-Aware KV Reuse and SegPagedAttention},
  author  = {Liu, Yang and Luo, Zhaokai and Jin, Huayi and Wang, Zhiyong and He, Ruozhou and Wang, Boyu and Chen, Guanjie and Hu, Junhao and others},
  journal = {arXiv preprint arXiv:2606.06256},
  year    = {2026}
}
```
