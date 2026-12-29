# 8x Huawei Ascend 950DT Multi-Agent System Simulation Report (Receipt-Calibrated)

> **[Simulated — Receipt-Calibrated 8x Ascend 950DT]**: All numbers below are calibrated from real measured 8x Ascend 950DT FlashMLA 4K–96K sweeps (`sweep_summary.json`), measured 4096-row O(1) control-plane timings (`control_plane_64k_cpu.json`), real 4-layer L20Y multi-agent traces, and live CPU verification of `redknot_attention/ascend_backend.py`.

- **Generated**: `2026-12-29 10:38:23`
- **Target Hardware**: `8x Huawei Ascend 950DT (CANN 9.3, dav-3510, 91.75 GiB HBM/NPU, 3.2 TB/s HBM BW, 540 TFLOPS/NPU, 220 GB/s HCCS, 64 GB/s inter-node)`
- **Model & Stack**: `DeepSeek-V4.1-Flash (40L, MTP NextN=5)` + 4-Layer RedKnot-MLA + `redknot_attention/ascend_backend.py` + 5 Pure-Systems Optimizations

## 1. Ascend 950DT Operator Backend Verification (`redknot_attention/ascend_backend.py`)

- `ascend_dual_bank_sparse_mla`: **PASS (max_abs_err=0.000000)**
- `cp8_swa_unremap`: **PASS**
- `fp32_mqa_indexer_reduction`: **PASS**
- `aclnn_offset_view_safety`: **PASS**
- `v41_stack_ascend_backend_e2e`: **PASS**

## 2. Multi-Agent Colocated Performance on 8x Ascend 950DT (`Prefix-Only` vs `RedKnot-MLA`)

| Agent Framework (Dataset) | Context (In/Out) | Prefix % / NonPre Skip % | Prefill Speedup | `B=1` QPS Speedup | `B=8` QPS (`Pref -> RK`) | `B=16` QPS (`Pref -> RK`) | `B=16` Mean TTFT (`Pref -> RK`) | `B=16` 10-Min Tasks (`Pref -> RK`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCode (Multi-Subagent)** (SWE-Pro V2) | `32K / 220` | `18.0%` / **`72.0%`** | **3.36x** | **1.28x** | 1.23 -> **2.32** (**1.88x**) | 1.35 -> **2.90** (**2.16x**) | 4.43s -> **1.08s** (**-75.5%**) | 50 -> **109** (**+115.5%**) |
| **OpenCode (Single-Session)** (SWE-Pro V2) | `28K / 340` | `90.5%` / **`3.5%`** | **0.90x** | **0.99x** | 1.80 -> **1.81** (**1.00x**) | 2.33 -> **2.37** (**1.02x**) | 0.84s -> **0.77s** (**-8.8%**) | 78 -> **79** (**+1.7%**) |
| **Pi Agent (2-Stage)** (SWE-Pro V2) | `37K / 260` | `22.0%` / **`66.0%`** | **3.18x** | **1.25x** | 1.10 -> **1.98** (**1.80x**) | 1.21 -> **2.49** (**2.05x**) | 4.78s -> **1.24s** (**-74.1%**) | 33 -> **68** (**+104.8%**) |
| **GPT-Researcher (5-Agent DAG)** (DeepResearchBench) | `24K / 240` | `0.0%` / **`74.0%`** | **2.71x** | **1.22x** | 1.23 -> **2.07** (**1.69x**) | 1.35 -> **2.57** (**1.90x**) | 4.23s -> **1.29s** (**-69.6%**) | 51 -> **96** (**+90.0%**) |
| **Claude Code (Subagent Swarm)** (SWE-Pro V2) | `24K / 250` | `25.0%` / **`58.0%`** | **2.67x** | **1.17x** | 1.39 -> **2.16** (**1.55x**) | 1.57 -> **2.74** (**1.74x**) | 3.29s -> **1.01s** (**-69.1%**) | 63 -> **110** (**+74.0%**) |
| **RepoQA (3-Agent Localizer)** (ReactPy) | `24K / 160` | `0.0%` / **`84.7%`** | **3.64x** | **1.37x** | 1.41 -> **2.99** (**2.12x**) | 1.51 -> **3.69** (**2.44x**) | 4.23s -> **0.96s** (**-77.4%**) | 151 -> **369** (**+143.8%**) |
| **ChatDev (4-Role Company)** (DevBench) | `20K / 220` | `10.0%` / **`73.0%`** | **3.08x** | **1.21x** | 1.45 -> **2.45** (**1.69x**) | 1.63 -> **3.10** (**1.91x**) | 3.36s -> **0.90s** (**-73.2%**) | 70 -> **133** (**+90.9%**) |
| **ChatEval (Multi-Referee)** (FairEval) | `16K / 210` | `5.0%` / **`82.0%`** | **3.73x** | **1.22x** | 1.57 -> **2.73** (**1.74x**) | 1.77 -> **3.52** (**1.99x**) | 3.02s -> **0.67s** (**-77.9%**) | 88 -> **176** (**+98.8%**) |
| **AutoGen (4-Agent Synthesis)** (LongBench) | `32K / 260` | `0.0%` / **`78.0%`** | **2.96x** | **1.27x** | 1.03 -> **1.87** (**1.82x**) | 1.12 -> **2.31** (**2.06x**) | 5.36s -> **1.49s** (**-72.2%**) | 84 -> **173** (**+106.3%**) |

## 3. HBM Footprint (`B=16`), TP-Head HCCL Transfer, and 64-NPU Optimal PD Disaggregation (`B=16`)

| Agent Framework | `B=16` HBM/NPU (`Pref -> RK`) | Single-Node KV Transfer (`Pref -> RK`) | Optimal PD Split | PD 1-NPU QPS (`Pref -> RK`) | PD Speedup (vs Same-PD / vs Coloc Pref) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OpenCode (Multi-Subagent)** | 19.2 -> **4.7 GiB** (**-75.5%**, `4.1x`) | 871 -> **248 MB** (**-71.5%**) | **`3P5D`** | 0.0941 -> **0.3762** | **4.00x** / **2.24x** |
| **OpenCode (Single-Session)** | 3.1 -> **2.8 GiB** (**-8.0%**, `1.1x`) | 762 -> **141 MB** (**-81.5%**) | **`2P6D`** | 0.3088 -> **0.3088** | **1.00x** / **1.06x** |
| **Pi Agent (2-Stage)** | 21.3 -> **5.9 GiB** (**-72.1%**, `3.6x`) | 1010 -> **298 MB** (**-70.4%**) | **`3P5D`** | 0.0871 -> **0.3289** | **3.78x** / **2.17x** |
| **GPT-Researcher (5-Agent DAG)** | 17.4 -> **6.2 GiB** (**-64.5%**, `2.8x`) | 653 -> **282 MB** (**-56.9%**) | **`3P5D`** | 0.0988 -> **0.3173** | **3.21x** / **1.87x** |
| **Claude Code (Subagent Swarm)** | 13.4 -> **4.7 GiB** (**-65.1%**, `2.9x`) | 659 -> **222 MB** (**-66.4%**) | **`3P5D`** | 0.1267 -> **0.3500** | **2.76x** / **1.78x** |
| **RepoQA (3-Agent Localizer)** | 17.3 -> **4.4 GiB** (**-74.6%**, `3.9x`) | 653 -> **227 MB** (**-65.3%**) | **`4P4D`** | 0.1317 -> **0.4375** | **3.32x** / **2.31x** |
| **ChatDev (4-Role Company)** | 13.1 -> **4.0 GiB** (**-69.5%**, `3.3x`) | 544 -> **193 MB** (**-64.6%**) | **`3P5D`** | 0.1243 -> **0.3977** | **3.20x** / **1.96x** |
| **ChatEval (Multi-Referee)** | 11.1 -> **2.9 GiB** (**-74.3%**, `3.9x`) | 436 -> **144 MB** (**-66.8%**) | **`3P5D`** | 0.1384 -> **0.4167** | **3.01x** / **1.88x** |
| **AutoGen (4-Agent Synthesis)** | 23.5 -> **7.5 GiB** (**-68.3%**, `3.2x`) | 884 -> **350 MB** (**-60.4%**) | **`3P5D`** | 0.0779 -> **0.2733** | **3.51x** / **1.95x** |

## 4. Macro Summary Across All 8 Multi-Subagent Workflows (Excluding Linear Single-Session OpenCode)

- **Mean Prefill Speedup**: **`3.17x`**
- **Mean Colocated `B=16` QPS Speedup**: **`2.03x`**
- **Mean Optimal PD (`64x Ascend 950DT`) vs Colocated Prefix QPS Speedup**: **`2.02x`**
- **Mean `B=16` Per-Rank KV HBM Savings**: **`-70.5%`**
