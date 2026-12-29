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
