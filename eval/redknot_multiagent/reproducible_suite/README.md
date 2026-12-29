# RedKnot-MLA Reproducible Multi-Agent Benchmark Suite

一键复现 **RedKnot-MLA 四层架构**（Layer-1 透明网关 `TransparentMessageKVGateway`、Layer-2 独立 `RedKnotAttention`、Layer-3 `RedKnotKVCacheManager`、Layer-4 Ascend C `flash_mla_sparse_fwd` + FP32 MQA / SM90 Dual-Bank Triton）在 **8× Huawei Ascend 950DT (96 GiB, CANN 9.3)** 与 **8× NVIDIA L20Y/H200** 上的严格双臂 A/B 评测（`Prefix Caching` vs `Prefix + RedKnot-MLA`）。

> 完整项目说明、Logo、三幅并列核心指标图（成本 / 精度 / QPS 提升）及技术报告数据请参见根目录 [`README_REDKNOT_MLA.md`](../../../README_REDKNOT_MLA.md)。

---

## 1. 目录结构

```text
eval/redknot_multiagent/
├── benchmarks/
│   ├── bench_ascend950dt_repro.py          # [Ascend 950DT 主入口] 一键编排 28K / 128K / 192K / scaling 预设 + 单测门禁 + 自动归档
│   ├── bench_3agents_2x_qps_repro.py       # 真实语料双臂 A/B 核心引擎（GPT-Researcher + OpenCode + Pi: P-Only / Coloc+精度 / 5-Agent DAG / PD）
│   ├── run_swepro_100_b16_pd_master.py     # SWE-bench Pro V2 100 OpenCode + 100 Pi × 2 臂 (B=16)
│   └── reproduce_pd_disagg_benchmark.py    # 隔离 P/D 硬件曲线与最优 PD 分离配比 (4P4D / 3P5D / 2P6D / 1P7D)
└── reproducible_suite/
    ├── README.md                           # 本复现手册
    ├── run_ascend950dt_benchmark.sh        # [推荐] 8× Huawei Ascend 950DT 一键复现脚本（自动加载 CANN 9.3 / HCCL / 清理残留）
    ├── run_repro_benchmark.sh              # 8× NVIDIA L20Y/H200 一键复现脚本（含占卡保护）
    ├── plot_redknot_hero_figures.py        # 复现三幅并列核心图 doc/assets/redknot_mla_hero_3panel.{png,svg}
    ├── collect_results.py                  # 自动归档 JSON/MD 收据、生成 SHA-256 manifest 与总表
    └── results/                            # 已验证真机实测收据
        ├── ascend950dt_live_192k_b8_n16_3agents_report.{json,md}
        ├── ascend950dt_live_128k_3agents_report.{json,md}
        ├── ascend950dt_live_3agents_report.md
        ├── FINAL_REPRODUCIBLE_SUMMARY.md
        ├── manifest.json
        ├── bench_3agents_2x_qps_report.{json,md}
        ├── swepro200_b16_master_comparison.{json,md}
        └── pd_disagg_b8_b16_report.{json,md}
```

---

## 2. 8× Huawei Ascend 950DT 一键复现（主测试平台）

### 2.1 双臂对齐配置

| 配置项 | Arm A: `Prefix Caching` | Arm B: `Prefix + RedKnot-MLA` |
| :--- | :--- | :--- |
| 硬件与模型 | `8× Huawei Ascend 950DT (91.75 GiB HBM, CP8/EP8)` + HuggingFace `deepseek-ai/DeepSeek-V4.1-Flash` | 完全一致 |
| 软件栈与调度 | `CANN 9.3.0.P256` · `DeepInfer (MTP NextN=5)` · `mbt=65536` · `hbm_reserve=4.0 GiB` | 完全一致 |
| 服务策略 | `--arm native_prefix_only --disable-auto-reuse` | `--arm native_prefix_plus_unified` (`4096`-row paging, `L0–L2` warmup, `128/128` guards, `256@6%` JL-sketch) |
| 公平性保障 | 直连 `:18410`；切臂冷启 + 完整 kernel/graph warmup + `temperature=0.0` | 经 Layer-1 透明网关无感知复用；完全相同的 warmup 与采样策略 |

### 2.2 一键运行命令

```bash
cd RedKnot-MLA

# 0) 离线校验（不碰 NPU：执行 59 项单元测试 + 验证真实语料、分词与 Layer-1 网关）
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset 192k --dry-run

# 1) [旗舰预设] 192K 长上下文 + 高并发大样本 A/B（B=8, N=16 P-Only, N=8 Coloc@192tok, 128K 5-Agent DAG，约 11 分钟）
#    真机实测：P-Only 2.17×–2.21× QPS | Coloc 2.00×–2.06× QPS | 精度 8/8 (100%) | DAG 1.36×
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset 192k

# 2) [标准 128K] 128K 长上下文 A/B（B=4, N=4, 96K 5-Agent DAG，约 9 分钟）
#    真机实测：P-Only 1.97×–2.02× QPS | Coloc 1.77×–1.83× QPS | 精度 4/4 (100%)
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset 128k

# 3) [快速冒烟] 28K A/B（B=4, N=8，约 6 分钟）
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset 28k

# 4) [扩展并发扫描] 128K 下扫描 B=1,2,4,8,16
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset scaling

# 5) 全量跑完 128K + 192K 并重绘三幅并列核心图
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset all --plot
```

---

## 3. 8× NVIDIA L20Y / H200 复现（配套 GPU 平台）

```bash
cd RedKnot-MLA

# 离线校验
bash eval/redknot_multiagent/reproducible_suite/run_repro_benchmark.sh --dry-run

# 复现三大框架 28K 多 Agent 2x+ QPS 基准（结束后自动拉起 8 卡占卡保护）
bash eval/redknot_multiagent/reproducible_suite/run_repro_benchmark.sh --track 3agents_2x --restore-gpu-keeper

# 复现 PD 分离曲线与 SWE-bench Pro V2 400 任务全量评测
bash eval/redknot_multiagent/reproducible_suite/run_repro_benchmark.sh --track all --restore-gpu-keeper
```

---

## 4. 离线单元测试门禁（59 PASS）

```bash
PYTHONPATH=. /opt/deepinfer-venv/bin/python3 -m pytest tests/redknot/ -q
```
