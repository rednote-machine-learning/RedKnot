# OpenCode + Pi Agent + GPT-Researcher Live A/B Benchmark Report (8x Huawei Ascend 950DT)

- **Generated**: `2026-12-29 09:15:57`
- **Hardware / Service**: `8x Huawei Ascend 950DT (96GiB)` | `DeepSeek-V4.1-Flash` @ `:18410` (`MTP NextN=5`, `--hbm-reserve-gib 8.0`, `--max-num-batched-tokens 65536`, `--gpu-memory-utilization 0.91`)
- **Pod Artifact Path**: `/data/ascend950_3agents_repro_v5/report.{md,json}` (pod `aiminference-llm-hade950-tpfv8`)
- **Target Corpus Length**: `56000` tokens (Suite 1/2/4) & `48000` tokens (Suite 3 DAG) — 100% real DeepResearchBench docs & SWE-bench Pro V2 repo snapshots
- **Batch Sizes**: `[4]`
- **Unit Tests Verified on Pod & Repo**: `51 passed, 1 skipped` (`tests/redknot/`), `0` upstream DeepInfer tracked files modified.

## 1. Suite 1: Live Isolated P-Instance (`max_tokens=1`, 56K Real Corpora — Pure Prefill QPS & TTFT)

| Framework | Batch | Prefix-Only QPS (1GPU) | **RedKnot-MLA QPS (1GPU)** | **QPS Speedup** | Mean / P90 TTFT (`Pref -> RK`) | **TTFT Speedup** | Non-Prefix Skip % | Peak HBM (`Pref / RK`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gptr** | `B=4` | 1.400 (0.1750) | **2.107** (0.2634) | **1.50x** | 2.28s / 2.74s -> **1.41s / 1.78s** | **1.62x** | `93.0%` | 87,997 / 88,244 MiB |
| **opencode** | `B=4` | 1.424 (0.1780) | **2.102** (0.2627) | **1.48x** | 2.22s / 2.57s -> **1.40s / 1.50s** | **1.59x** | `92.9%` | 87,997 / 88,244 MiB |
| **pi** | `B=4` | 1.391 (0.1739) | **2.104** (0.2631) | **1.51x** | 2.26s / 2.77s -> **1.39s / 1.48s** | **1.63x** | `93.0%` | 87,998 / 88,244 MiB |

## 2. Suite 2: Live Colocated Multi-Agent Wave + Factual Accuracy (`max_tokens=192`, 56K Real Corpora)

| Framework | Batch | Prefix-Only QPS | **RedKnot-MLA QPS** | **QPS Speedup** | E2E (`Pref -> RK`) | P90 TTFT (`Pref -> RK`) | Accuracy (`Pref / RK`) | Skip % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gptr** | `B=4` | 1.074 | **1.479** | **1.38x** | 3.61s -> **2.63s** | 2.77s -> **1.72s** | 4/4 / **4/4** | `92.9%` |
| **opencode** | `B=4` | 1.164 | **1.608** | **1.38x** | 3.37s -> **2.44s** | 2.58s -> **1.78s** | 4/4 / **4/4** | `92.9%` |
| **pi** | `B=4` | 1.140 | **1.563** | **1.37x** | 3.46s -> **2.51s** | 2.62s -> **1.63s** | 4/4 / **4/4** | `92.9%` |

## 3. Suite 3: End-to-End 5-Agent GPT-Researcher Branching DAG (2 Concurrent Real 48K DeepResearchBench Tasks, `max_tokens=256`)

| Arm | Batch Wall | Completed DAGs/h | Req QPS (8GPU) | Mean / P90 TTFT | Prefix Hit % | Consumer Non-Prefix Skip % | Factual Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Prefix-Only` | 10.44s | 689.9 | 0.958 | 1.31s / 2.22s | 0.0% | 0.0% | 2/2 |
| **`RedKnot-MLA`** | **9.63s** | **747.5** | **1.038** | **0.85s / 1.38s** | 74.2% | **92.7%** | **2/2** |

- **GPT-Researcher 5-Agent DAG End-to-End Speedup**: **`1.08x`** QPS / DAG throughput, **`1.53x`** Mean TTFT reduction (**`1.61x`** P90 TTFT reduction)!

## 4. Suite 4: Trace-Calibrated Optimal PD Disaggregation (`4P4D / 3P5D / 2P6D`, `B=16`, `avg_out=96 tok`)

- Live Isolated D-Instance Decode (`B=4`, 56K KV): `8GPU_out = 492.7 tok/s` (`1GPU = 61.58 tok/s`), `TPOT = 5.24 ms`.

| Framework | `4P4D` Speedup (`1GPU QPS`) | `3P5D` Speedup (`1GPU QPS`) | `2P6D` Speedup (`1GPU QPS`) |
| :--- | :---: | :---: | :---: |
| **gptr** | **1.50x** (`0.1317`) | **1.50x** (`0.0988`) | **1.50x** (`0.0659`) |
| **opencode** | **1.48x** (`0.1313`) | **1.48x** (`0.0985`) | **1.48x** (`0.0657`) |
| **pi** | **1.51x** (`0.1315`) | **1.51x** (`0.0987`) | **1.51x** (`0.0658`) |
