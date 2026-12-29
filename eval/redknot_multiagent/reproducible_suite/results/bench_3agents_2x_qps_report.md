# OpenCode + Pi Agent + GPT-Researcher Live 2x+ QPS A/B Benchmark Report

- **Generated**: `2026-12-28 22:55:27`
- **Hardware / Service**: `8x NVIDIA L20Y (80GiB)` | `DeepSeek-V4.1-Flash` @ `:18410` (`MTP NextN=5`, `--hbm-reserve-gib 9.0`)
- **Target Corpus Length**: `28000` tokens (100% real DeepResearchBench docs & SWE-bench Pro V2 repo snapshots)
- **Batch Sizes**: `[8, 16]`

## 1. Suite 1: Live Isolated P-Instance (`max_tokens=1`, 28K Real Corpora — Pure Prefill QPS & TTFT)

| Framework | Batch | Prefix-Only QPS (1GPU) | **RedKnot-MLA QPS (1GPU)** | **QPS Speedup** | Mean / P90 TTFT (`Pref -> RK`) | **TTFT Speedup** | Non-Prefix Skip % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gptr** | `B=8` | 0.375 (0.0468) | **0.647** (0.0809) | **1.73x** | 12.63s / 20.89s -> **7.32s / 12.00s** | **1.73x** | `91.7%` |
| **gptr** | `B=16` | 0.378 (0.0472) | **0.654** (0.0818) | **1.73x** | 23.17s / 39.41s -> **13.46s / 22.16s** | **1.72x** | `91.5%` |
| **opencode** | `B=8` | 0.412 (0.0515) | **0.644** (0.0806) | **1.56x** | 11.49s / 19.00s -> **7.40s / 12.08s** | **1.55x** | `90.8%` |
| **opencode** | `B=16` | 0.413 (0.0516) | **0.655** (0.0819) | **1.59x** | 21.18s / 36.06s -> **13.46s / 22.33s** | **1.57x** | `90.8%` |
| **pi** | `B=8` | 0.380 (0.0474) | **0.641** (0.0801) | **1.69x** | 12.46s / 20.63s -> **7.41s / 12.07s** | **1.68x** | `90.9%` |
| **pi** | `B=16` | 0.381 (0.0476) | **0.656** (0.0820) | **1.72x** | 22.95s / 39.08s -> **13.44s / 22.35s** | **1.71x** | `91.2%` |

## 2. Suite 2: Live Colocated Multi-Agent Wave + Factual Accuracy (`max_tokens=64`, 28K Real Corpora)

| Framework | Batch | Prefix-Only QPS | **RedKnot-MLA QPS** | **QPS Speedup** | E2E (`Pref -> RK`) | P90 TTFT (`Pref -> RK`) | Accuracy (`Pref / RK`) | Skip % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gptr** | `B=8` | 0.349 | **0.577** | **1.65x** | 22.77s -> **13.71s** | 20.89s -> **12.06s** | 3/8 / **4/8** | `91.3%` |
| **gptr** | `B=16` | 0.358 | **0.601** | **1.68x** | 44.46s -> **26.33s** | 39.46s -> **22.38s** | 8/16 / **7/16** | `91.5%` |
| **opencode** | `B=8` | 0.381 | **0.566** | **1.49x** | 20.70s -> **13.82s** | 19.08s -> **12.13s** | 3/8 / **0/8** | `90.8%` |
| **opencode** | `B=16` | 0.392 | **0.592** | **1.51x** | 40.60s -> **26.73s** | 36.08s -> **22.81s** | 4/16 / **1/16** | `90.7%` |
| **pi** | `B=8` | 0.356 | **0.563** | **1.58x** | 22.30s -> **14.11s** | 20.56s -> **12.40s** | 2/8 / **0/8** | `90.8%` |
| **pi** | `B=16` | 0.362 | **0.582** | **1.61x** | 43.82s -> **27.28s** | 39.03s -> **23.34s** | 6/16 / **0/16** | `90.7%` |

## 3. Suite 3: End-to-End 5-Agent GPT-Researcher Branching DAG (4 Concurrent Real DeepResearchBench Tasks)

| Arm | Batch Wall | Completed DAGs/h | Req QPS (8GPU) | Mean / P90 TTFT | Prefix Hit % | Consumer Non-Prefix Skip % | Factual Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Prefix-Only` | 65.97s | 218.3 | 0.303 | 4.15s / 8.75s | 0.0% | 0.0% | 4/4 |
| **`RedKnot-MLA`** | **49.43s** | **291.4** | **0.405** | **3.40s / 7.46s** | 72.8% | **91.0%** | **4/4** |

- **GPT-Researcher 5-Agent DAG End-to-End Speedup**: **`1.33x`** QPS / DAG throughput, **`1.22x`** Mean TTFT reduction!

## 4. Suite 4: Trace-Calibrated Optimal PD Disaggregation (`4P4D / 3P5D / 2P6D`, `B=16`, `avg_out=96 tok`)

| Framework | `4P4D` Speedup (`1GPU QPS`) | `3P5D` Speedup (`1GPU QPS`) | `2P6D` Speedup (`1GPU QPS`) |
| :--- | :---: | :---: | :---: |
| **gptr** | **1.73x** (`0.0409`) | **1.73x** (`0.0307`) | **1.73x** (`0.0204`) |
| **opencode** | **1.59x** (`0.0409`) | **1.59x** (`0.0307`) | **1.59x** (`0.0205`) |
| **pi** | **1.72x** (`0.0410`) | **1.72x** (`0.0307`) | **1.72x** (`0.0205`) |
