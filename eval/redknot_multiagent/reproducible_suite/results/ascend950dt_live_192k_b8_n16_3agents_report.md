# OpenCode + Pi Agent + GPT-Researcher Live 2x+ QPS A/B Benchmark Report

- **Generated**: `2026-12-29 11:45:35`
- **Hardware / Service**: `8x Huawei Ascend 950DT (96GiB)` | `DeepSeek-V4.1-Flash` @ `:18410` (`MTP NextN=5`, `--hbm-reserve-gib 4.0`)
- **Target Corpus Length**: `192000` tokens (100% real DeepResearchBench docs & SWE-bench Pro V2 repo snapshots)
- **Batch Sizes**: `[8]`

## 1. Suite 1: Live Isolated P-Instance (`max_tokens=1`, 192K Real Corpora — Pure Prefill QPS & TTFT)

| Framework | Batch | Prefix-Only QPS (1GPU) | **RedKnot-MLA QPS (1GPU)** | **QPS Speedup** | Mean / P90 TTFT (`Pref -> RK`) | **TTFT Speedup** | Non-Prefix Skip % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gptr** | `B=8` | 0.500 (0.0625) | **1.091** (0.1363) | **2.18x** | 12.79s / 15.50s -> **6.09s / 7.89s** | **2.10x** | `93.5%` |
| **opencode** | `B=8` | 0.516 (0.0646) | **1.119** (0.1399) | **2.17x** | 12.37s / 14.99s -> **5.89s / 7.48s** | **2.10x** | `93.4%` |
| **pi** | `B=8` | 0.506 (0.0633) | **1.119** (0.1398) | **2.21x** | 12.62s / 15.31s -> **5.90s / 7.50s** | **2.14x** | `93.4%` |

## 2. Suite 2: Live Colocated Multi-Agent Wave + Factual Accuracy (`max_tokens=192`, 192K Real Corpora)

| Framework | Batch | Prefix-Only QPS | **RedKnot-MLA QPS** | **QPS Speedup** | E2E (`Pref -> RK`) | P90 TTFT (`Pref -> RK`) | Accuracy (`Pref / RK`) | Skip % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gptr** | `B=8` | 0.463 | **0.937** | **2.02x** | 17.21s -> **8.35s** | 16.39s -> **7.49s** | 8/8 / **8/8** | `93.4%` |
| **opencode** | `B=8` | 0.481 | **0.963** | **2.00x** | 16.58s -> **8.21s** | 15.89s -> **7.46s** | 8/8 / **8/8** | `93.4%` |
| **pi** | `B=8` | 0.472 | **0.974** | **2.06x** | 16.89s -> **8.12s** | 16.19s -> **7.44s** | 8/8 / **8/8** | `93.4%` |

## 3. Suite 3: End-to-End 5-Agent GPT-Researcher Branching DAG (2 Concurrent Real DeepResearchBench Tasks)

| Arm | Batch Wall | Completed DAGs/h | Req QPS (8GPU) | Mean / P90 TTFT | Prefix Hit % | Consumer Non-Prefix Skip % | Factual Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Prefix-Only` | 18.30s | 393.5 | 0.547 | 3.30s / 5.49s | 0.0% | 0.0% | 2/2 |
| **`RedKnot-MLA`** | **13.41s** | **537.0** | **0.746** | **2.19s / 3.18s** | 74.7% | **93.4%** | **2/2** |

- **GPT-Researcher 5-Agent DAG End-to-End Speedup**: **`1.36x`** QPS / DAG throughput, **`1.51x`** Mean TTFT reduction!

## 4. Suite 4: Trace-Calibrated Optimal PD Disaggregation (`4P4D / 3P5D / 2P6D`, `B=16`, `avg_out=96 tok`)

| Framework | `4P4D` Speedup (`1GPU QPS`) | `3P5D` Speedup (`1GPU QPS`) | `2P6D` Speedup (`1GPU QPS`) |
| :--- | :---: | :---: | :---: |
| **gptr** | **2.18x** (`0.0682`) | **2.18x** (`0.0511`) | **2.18x** (`0.0341`) |
| **opencode** | **2.17x** (`0.0699`) | **2.17x** (`0.0525`) | **2.17x** (`0.0350`) |
| **pi** | **2.21x** (`0.0699`) | **2.21x** (`0.0524`) | **2.21x** (`0.0350`) |
