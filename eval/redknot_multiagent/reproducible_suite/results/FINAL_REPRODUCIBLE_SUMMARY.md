# RedKnot-MLA Reproducible Benchmark Final Summary

- **Packaged At**: `2026-12-28 22:55:29`
- **Platform**: `8x NVIDIA L20Y (80GiB, TP8/CP8/EP8)` | `DeepSeek-V4.1-Flash` | `DeepInfer (MTP NextN=5)`
- **Stack**: 4-Layer RedKnot-MLA (`TransparentMessageKVGateway` + `RedKnotAttention` + `RedKnotKVCacheManager` + SM90 Dual-Bank Triton + 5 pure-systems optimizations)
- **Reproduce**: `bash multi_agents/benchmarks/reproducible_suite/run_repro_benchmark.sh --track 3agents_2x --restore-gpu-keeper`

---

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

---

# SWE-bench Pro V2 (100 Tasks x 2 Frameworks x 2 Arms, B=16 + Optimal PD) Live Report

- **Updated**: `2026-12-28 22:35:10` | **Phase**: `completed`
- **Batch Size**: `B=16` | **Target/Framework**: `100` tasks

| Framework | Arm | Done | **Accuracy** | Coloc 8GPU QPS (1GPU) | Mean / P90 TTFT | Reuse % (NonPre Skip %) | Optimal PD (`B=16`) 1GPU QPS (t/h) | PD Est TTFT P90 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **opencode** | `prefix_only` | 100/100 | **33/100 (33.0%)** | 0.347 (0.0434) | 12.21s / 25.75s | 90.5% (0.0%) | `3P5D`: **0.0372** (8.6) | 2.24s |
| **opencode** | `redknot_mla` | 100/100 | **40/100 (40.0%)** | 0.292 (0.0365) | 5.91s / 20.44s | 92.3% (0.4%) | `3P5D`: **0.0503** (22.8) | 2.10s |
| **pi** | `prefix_only` | 100/100 | **22/100 (22.0%)** | 0.315 (0.0394) | 8.09s / 17.48s | 82.1% (0.0%) | `2P6D`: **0.0434** (11.6) | 2.89s |
| **pi** | `redknot_mla` | 100/100 | **3/100 (3.0%)** | 0.274 (0.0343) | 15.78s / 23.79s | 75.3% (0.1%) | `2P6D`: **0.0662** (106.9) | 3.41s |

### RedKnot-MLA vs Prefix-Only Summary Delta (`B=16`)

| Framework | Accuracy Delta | Live Coloc 8GPU QPS Speedup | Mean / P90 TTFT Change | Optimal PD 1GPU QPS Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **opencode** | +7.0 pp | **0.84x** | -51.6% / -20.6% | `3P5D`: **1.35x** |
| **pi** | -19.0 pp | **0.87x** | +95.0% / +36.1% | `2P6D`: **1.53x** |

---

# RedKnot-MLA PD Disaggregation Reproducible Benchmark Report (`B=8, 16`)

- **Model / Service**: `deepseek-v4.1-flash` @ `:18410`
- **Batch Sizes Tested**: `[8, 16]` | **PD Ratios**: `['4P4D', '3P5D', '2P6D', '1P7D']`
- **SLA Targets**: `TPOT <= 35.0 ms`, `TTFT P90 <= 6.0 s`

## 1. Live Isolated P-Instance & D-Instance Hardware Curves

| Batch Size | P-Only Prefix QPS (1GPU) | P-Only RedKnot QPS (1GPU) | P Speedup | P TTFT P90 (Pref -> RK) | D-Only 8GPU Out (1GPU) | D TPOT |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B=8** | 0.697 (0.0872) | **1.389 (0.1737)** | **1.99x** | 11.15s -> **5.59s** | 200.5 (25.06) | 30.63 ms |
| **B=16** | 0.744 (0.0930) | **1.409 (0.1761)** | **1.89x** | 19.30s -> **10.49s** | 237.8 (29.73) | 46.68 ms |

## 2. Live Colocated Multi-Agent Handoff & Factual Accuracy (`max_tokens=192`)

| Batch Size | Coloc Prefix QPS (1GPU) | Coloc RedKnot QPS (1GPU) | Speedup | TTFT P90 (Pref -> RK) | Accuracy (Pref / RK) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **B=8** | 0.499 (0.0624) | **0.741 (0.0926)** | **1.49x** | 11.00s -> **5.52s** | 8/8 / **8/8** |
| **B=16** | 0.585 (0.0731) | **0.872 (0.1090)** | **1.49x** | 19.56s -> **10.47s** | 16/16 / **16/16** |

## 3. Selected Optimal `(PD Ratio, Batch Size)` Champions

- **Max-Throughput Champion**: **`3P5D` @ `B=16`** (mean `0.0421 req/s/GPU`, avg `1.37x` vs same-PD Prefix-Only, TPOT `46.68 ms`)
- **SLA-Balanced Champion (`TPOT <= 35.0 ms`)**: **`3P5D` @ `B=8`** (mean `0.0355 req/s/GPU`, avg `1.26x` vs same-PD Prefix-Only, TPOT `30.63 ms`)

## 4. Per-Workload Optimal PD Ratio & Batch Size Summary

| Workload | Max-QPS Winner (Ratio @ B) | 1GPU QPS (t/h) | vs Same-PD Pref / vs Coloc Pref | SLA Winner (Ratio @ B) | SLA 1GPU QPS | TTFT P90 / TPOT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SWE-Pro-V2_OpenCode_MultiAgent | **3P5D @ B=16** | 0.0480 (13.3) | **1.24x** / **1.33x** | **3P5D @ B=8** | 0.0405 | 2.60s / 30.6ms |
| SWE-Pro-V2_Pi_2Stage | **2P6D @ B=16** | 0.0360 (6.1) | **1.00x** / **1.11x** | **2P6D @ B=8** | 0.0303 | 2.09s / 30.6ms |
| MultiAgent_Coding_CrossHandoff_384tok | **3P5D @ B=16** | 0.0484 (10.9) | **1.86x** / **1.70x** | **3P5D @ B=8** | 0.0408 | 2.94s / 30.6ms |
| MultiAgent_ToolCall_96tok | **4P4D @ B=16** | 0.0739 (16.6) | **1.68x** / **1.17x** | **4P4D @ B=8** | 0.0730 | 2.47s / 30.6ms |

