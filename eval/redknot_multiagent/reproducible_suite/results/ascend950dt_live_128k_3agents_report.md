# OpenCode + Pi Agent + GPT-Researcher Live 2x+ QPS A/B Benchmark Report

- **Generated**: `2026-12-29 10:47:05`
- **Hardware / Service**: `8x Huawei Ascend 950DT (96GiB)` | `DeepSeek-V4.1-Flash` @ `:18410` (`MTP NextN=5`, `--hbm-reserve-gib 5.0`)
- **Target Corpus Length**: `128000` tokens (100% real DeepResearchBench docs & SWE-bench Pro V2 repo snapshots)
- **Batch Sizes**: `[4]`

## 1. Suite 1: Live Isolated P-Instance (`max_tokens=1`, 128K Real Corpora — Pure Prefill QPS & TTFT)

| Framework | Batch | Prefix-Only QPS (1GPU) | **RedKnot-MLA QPS (1GPU)** | **QPS Speedup** | Mean / P90 TTFT (`Pref -> RK`) | **TTFT Speedup** | Non-Prefix Skip % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gptr** | `B=4` | 0.720 (0.0900) | **1.453** (0.1816) | **2.02x** | 4.52s / 5.54s -> **2.26s / 2.70s** | **2.00x** | `93.6%` |
| **opencode** | `B=4` | 0.744 (0.0930) | **1.463** (0.1828) | **1.97x** | 4.37s / 5.36s -> **2.24s / 2.70s** | **1.95x** | `93.4%` |
| **pi** | `B=4` | 0.724 (0.0905) | **1.462** (0.1827) | **2.02x** | 4.50s / 5.51s -> **2.25s / 2.69s** | **2.00x** | `93.4%` |

## 2. Suite 2: Live Colocated Multi-Agent Wave + Factual Accuracy (`max_tokens=192`, 128K Real Corpora)

| Framework | Batch | Prefix-Only QPS | **RedKnot-MLA QPS** | **QPS Speedup** | E2E (`Pref -> RK`) | P90 TTFT (`Pref -> RK`) | Accuracy (`Pref / RK`) | Skip % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gptr** | `B=4` | 0.639 | **1.134** | **1.77x** | 6.23s -> **3.46s** | 5.55s -> **2.76s** | 4/4 / **4/4** | `93.4%` |
| **opencode** | `B=4` | 0.660 | **1.198** | **1.81x** | 5.95s -> **3.30s** | 5.39s -> **2.68s** | 4/4 / **4/4** | `93.4%` |
| **pi** | `B=4` | 0.645 | **1.178** | **1.83x** | 6.14s -> **3.30s** | 5.50s -> **2.66s** | 4/4 / **4/4** | `93.4%` |

## 3. Suite 3: End-to-End 5-Agent GPT-Researcher Branching DAG (2 Concurrent Real DeepResearchBench Tasks)

| Arm | Batch Wall | Completed DAGs/h | Req QPS (8GPU) | Mean / P90 TTFT | Prefix Hit % | Consumer Non-Prefix Skip % | Factual Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Prefix-Only` | 14.46s | 497.9 | 0.692 | 2.61s / 4.04s | 0.0% | 0.0% | 2/2 |
| **`RedKnot-MLA`** | **12.02s** | **598.9** | **0.832** | **1.77s / 2.46s** | 74.4% | **93.0%** | **2/2** |

- **GPT-Researcher 5-Agent DAG End-to-End Speedup**: **`1.20x`** QPS / DAG throughput, **`1.47x`** Mean TTFT reduction!

## 4. Suite 4: Trace-Calibrated Optimal PD Disaggregation (`4P4D / 3P5D / 2P6D`, `B=16`, `avg_out=96 tok`)

| Framework | `4P4D` Speedup (`1GPU QPS`) | `3P5D` Speedup (`1GPU QPS`) | `2P6D` Speedup (`1GPU QPS`) |
| :--- | :---: | :---: | :---: |
| **gptr** | **2.02x** (`0.0908`) | **2.02x** (`0.0681`) | **2.02x** (`0.0454`) |
| **opencode** | **1.97x** (`0.0914`) | **1.97x** (`0.0686`) | **1.97x** (`0.0457`) |
| **pi** | **2.02x** (`0.0914`) | **2.02x** (`0.0685`) | **2.02x** (`0.0457`) |
