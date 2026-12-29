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
