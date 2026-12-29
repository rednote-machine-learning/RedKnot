<p align="center">
  <img src="RedKnot_Logo.png" alt="RedKnot logo" width="600" />
</p>

# RedKnot + DeepInfer

The DeepInfer-based development track of **RedKnot**, an open-source project for efficient long-context LLM serving.

[Website](https://rednote-machine-learning.github.io/RedKnot/) · [RedKnot paper](https://arxiv.org/abs/2606.06256) · [Upstream DeepInfer](https://github.com/deepseek-ai/DeepInfer) · [Apache-2.0 license](LICENSE)

**Status:** This branch starts from the complete [DeepInfer baseline at `5537415`](https://github.com/deepseek-ai/DeepInfer/commit/553741557a57df44a46fb3ab72b6aafeaf945337), including its pinned submodules. The [RedKnot benchmark harness](benchmarks/redknot/README.md) now migrates the SGLang release datasets and suites to frozen target-tokenizer inputs, with a native DeepSeek-V4.1-Flash baseline runner. The paired LongBench QA benchmark below includes RedKnot S1.6 and its Hopper runtime. The DeepInfer sections below describe the upstream baseline.

## Framework branches

| Branch | Purpose |
| --- | --- |
| **[RedKnot+DeepInfer](https://github.com/rednote-machine-learning/RedKnot/tree/RedKnot%2BDeepInfer)** | **Default branch** · DeepInfer baseline for RedKnot development |
| [RedKnot-SGLang](https://github.com/rednote-machine-learning/RedKnot/tree/RedKnot-SGLang) | SGLang-based RedKnot implementation; formerly `main` |
| [RedKnot-vLLM](https://github.com/rednote-machine-learning/RedKnot/tree/RedKnot-vLLM) | vLLM adaptation track |

RedKnot belongs to its contributors. We welcome issues, bug reports, suggestions, and pull requests across all framework branches.

## RedKnot-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems

For the 4-layer agent-transparent **RedKnot-MLA** runtime on **DeepSeek-V4.1-Flash** (`deepseek-ai/DeepSeek-V4.1-Flash` on HuggingFace Hub; **8× Huawei Ascend 950DT** CANN 9.3 + companion **NVIDIA H200/L20Y** SM90 backend)—featuring decoupled read-only Local SWA + sparse-CoW Global C2/C1 MLA pools, L0–L2 warmup + 128/128 guards + L2 JL-sketch 6% interior recovery, mask-free fused `flash_mla_sparse_fwd`, Ascend C FP32 MQA reduction, and one-command reproducible Ascend 950DT multi-agent benchmarks—see [README_REDKNOT_MLA.md](README_REDKNOT_MLA.md) and [doc/redknot_mla.md](doc/redknot_mla.md).

<p align="center">
  <img src="doc/assets/redknot_mla_hero_3panel.png" alt="RedKnot-MLA Cost, Lossless Accuracy, and QPS Speedup on 8x Huawei Ascend 950DT" width="100%" />
</p>

- **Ultra-Low Multi-Agent Cost**: **$0.025/task** average on SWE-Pro (**$0.019/task** on OpenCode) — **3.2×** cheaper than Prefix Caching on 8× Ascend 950DT and **35×–205×** cheaper than frontier commercial APIs.
- **Lossless Accuracy Parity**: Exact **82.0% vs. 82.0% (0.00 pp)** macro accuracy across 8 multi-agent frameworks (OpenCode `99.6%`, Pi Agent `99.4%`, Claude Code `95.0%`, RepoQA `100%`), plus verified `8/8 (100%)` on live 192K 8× Ascend 950DT waves.
- **Serving QPS & Long-Context Speedup**: **1.99×–4.12×** `B=1` serving QPS across 10 frameworks (mean **2.64×**), **−31.8%** `B=32` latency, **+45.1%** 10-min `B=16` tasks, **−60.5% to −64.0%** per-rank KV HBM, and **2.17×–2.21×** P-Only / **2.00×–2.06×** Colocated live QPS at 192K `B=8` on 8× Ascend 950DT.

```bash
bash eval/redknot_multiagent/reproducible_suite/run_ascend950dt_benchmark.sh --preset 192k --model-path deepseek-ai/DeepSeek-V4.1-Flash
```

## RedKnot V2.2 direct prefill (`redknot_direct/`)

For a self-contained, zero-shell DeepSeek-V4.1-Flash engine spanning **8×H200 (SM90)**, **8×/4×B300 (SM10.3)**, and single-host **8×Ascend 950DT (EP8)**—with `9.80 KB/token` compact `INT4` SWA offline banks (`6.47×` smaller than legacy S1.6 `63.41 KB/token`), pre-MoE `L20` YoCo compaction, double-buffered host offload, and unified 1/2/3-stage `--keep-pct` selection (`9+3`, `12+4+4`, `20`)—see [redknot_direct/README.md](redknot_direct/README.md).

```bash
python3 -m unittest tests/test_redknot_direct.py -v
python3.12 -m redknot_direct --model-path /models/DeepSeek-V4.1-Flash-1017 --keep-pct 9+3
```

## RedKnot V2 quickstart

RedKnot V2 upgrades the training-free runtime in [test/longbench300/algorithm/](test/longbench300/algorithm/) (keeping upstream `deepinfer/` untouched) with a unified `--keep-pct Stage1+Stage2` parameter (`Stage2 = 0` runs single-stage with zero extra PrefixBank VRAM; `Stage2 > 0` runs L2→L14 two-stage on `>=48K` prompts and 20% single-stage on `<48K`):

| `--keep-pct` | Mode | `<48K` / `>=48K` policy | Extra PrefixBank VRAM | 8×H200 300Q F1 (Full `62.63`) | 8×H200 500Q F1 (Full `51.52`) | 8×H200 900Q F1 | Mean TTFT (500Q, Full `35.08s`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **`9+3`** (default) | Two-stage | `20%` / L2 `9%` + L14 `3%` (auto CPU offload `>=192K`) | 64K `+3.2G` · 128K `+6.4G` · 256K `+7.2G` GPU + `5.3G` Host | `62.81` (`+0.18`) | **`51.85`** (`+0.33`) | **`53.63`** | **`14.46s`** (`2.43×`) |
| **`20+0`** | Single-stage | `20%` everywhere (`NoSpan <48K`, `Span >=48K`) | **`0.00 GiB`** (no host offload) | `62.73` (`+0.10`) | **`51.78`** (`+0.26`) | `53.30` | `17.36s` (`2.02×`*) |
| **`12+3`** (optional) | Two-stage | `20%` / L2 `12%` + L14 `3%` (no code edits needed) | 64K `+4.3G` · 128K `+8.5G` · 256K `+9.7G` GPU + `7.1G` Host | **`63.70`** (`+1.07`) | **`52.12`** (`+0.60`) | `53.46` | `15.77s` (`2.23×`) |

*\*Same-host Opt-1/2/3 measurements show `20+0` is also faster than legacy S1.6 across 16K–128K (`1.57× / 1.35× / 1.17× / 1.02×`).*

```bash
# 1. Offline CPU unit tests & dataset integrity check (no GPU or checkpoint needed)
python3 -m unittest tests/test_redknot_v2_policy.py -v
python3 test/benchmark_rag_redknot.py --check

# 2. Quick 8xH200 smoke test on the first 3 sequential groups (lb-0000..lb-0002: 32K/64K/128K, 12Q)
python3.12 examples/redknot_v2_demo.py --model-path /models/DeepSeek-V4.1-Flash-1017 --keep-pct 9+3
python3.12 examples/redknot_v2_demo.py --model-path /models/DeepSeek-V4.1-Flash-1017 --keep-pct 20+0
python3.12 examples/redknot_v2_demo.py --model-path /models/DeepSeek-V4.1-Flash-1017 --keep-pct 20+0,9+3

# 3. Full 300-question or 2,100-question paired benchmarks (pass any Stage1+Stage2 via --keep-pct)
python3.12 test/benchmark_rag_redknot.py --model-path /models/DeepSeek-V4.1-Flash-1017 --keep-pct 9+3
python3.12 test/benchmark_rag_redknot_21.py --model-path /models/DeepSeek-V4.1-Flash-1017 --keep-pct 20+0
```

## LongBench RAG benchmark

Run Full and RedKnot on all 2,100 questions (21 datasets × 100 questions each). From the repository root on a Linux host with eight H200 (SM90) GPUs and the DeepInfer dependencies installed, run the following command with your local checkpoint path.

```bash
python3.12 test/benchmark_rag_redknot_21.py --model-path /models/DeepSeek-V4.1-Flash-1017
```

| Resource | Location in this repository |
| --- | --- |
| One-command benchmark entry point | [test/benchmark_rag_redknot_21.py](test/benchmark_rag_redknot_21.py) |
| Frozen inputs for all 2,100 questions, with one ZIP per dataset | [test/longbench21/frozen/](test/longbench21/frozen/) |
| Recorded results for 500 questions, one JSONL row per question with references, complete Full and RedKnot answers, scores and TTFT | [test/longbench21/recorded/answers.jsonl](test/longbench21/recorded/answers.jsonl) |

The recorded log covers 100 questions each from HotpotQA, 2WikiMultihopQA, MuSiQue, DuReader and NarrativeQA. To rebuild the comparison on CPU, run `python3 test/benchmark_rag_redknot_21.py --reference`. [Benchmark setup and resume instructions](test/longbench21/README.md) · [Side-by-side HTML report](test/longbench21/recorded/index.html)

## Reproduce the RedKnot workloads

[Full and RedKnot S1.6 on 300 LongBench questions](test/longbench300/README.md) runs paired four-request batches on eight H200s, with local inputs and side-by-side answers. Run `python test/benchmark_rag_redknot.py --reference` to inspect all recorded answers and timings on CPU.

The [benchmark guide](benchmarks/redknot/README.md) covers the 64K / 128K / 256K / 440K release suites, five LongBench-derived datasets, model support status, native TTFT and QA scoring, and validation commands. Preparation and result checks work without importing the GPU runtime.

```bash
python -m benchmarks.redknot catalog
bash scripts/run_redknot_benchmarks.sh \
  --model-path /path/to/DeepSeek-V4.1-Flash-1017 \
  --output-root benchmark-output/v41-release --prepare-only
```

Remove `--prepare-only` to launch the baseline on a compatible, installed native runtime. That release-suite launcher targets NVIDIA SM100 by default. Select an H200/SM90 runtime there with `--runtime-root`. Migrating the benchmark does not establish GPU performance or a RedKnot speedup.

The [independent reproduction check](benchmarks/redknot/validation/v41-reproduction-check.json) rebuilt all frozen V4.1 inputs and reproduced the existing single-question native smoke's output in the external SM90 environment. Its timing differed substantially between runs; full-suite performance, additional native models, and clean-public SM90 reproduction remain pending. See the [validation scope and observations](benchmarks/redknot/README.md#validation-and-remaining-work).

Sequential admission (`--admission-batch-size 1`) bounds active requests per rank for larger cohorts and has passed [96 CPU tests and CI](https://github.com/rednote-machine-learning/RedKnot/actions/runs/40666868713). An expanded 64K run recorded completion of ten short-answer cases on all eight DP ranks before a user-requested pause; it did not produce a complete result report. The [partial execution record](benchmarks/redknot/validation/v41-admission-progress.json) states that scope explicitly, and the [benchmark guide](benchmarks/redknot/README.md#run-the-native-baseline) includes the bounded reproduction command.

## DeepInfer baseline

DeepInfer is the high-performance inference framework that powers DeepSeek's large-scale production services. This open-source release provides offline inference with the core features needed for serving at scale.

Supported models:

- DeepSeek-V4.1-Flash

Supported features:

- Optimized kernels, model and sampler runtime
- Parallelism: Attention DP / balanced CP, MoE EP + EPLB
- DSpark and confidence-scheduled verification
- SWA bounded replay
- Asynchronous scheduling (zero-overhead batch scheduler)
- Batch-invariant inference
- Deterministic sampling
- Structured outputs

<details>
<summary>Feature details and configuration</summary>

- **Optimized kernels:** [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [DeepEP](https://github.com/deepseek-ai/DeepEP), [TileKernels](https://github.com/deepseek-ai/TileKernels), [DeepSelect](https://github.com/deepseek-ai/DeepSelect), and custom [TileLang kernels](deepinfer/model_executor/layers/tilelang_ops).
- **DSpark and confidence-scheduled verification:** accelerate decoding with draft tokens and use confidence estimates to schedule verification. Set `DEEPINFER_ENABLE_MTP_VARLEN=1`; `DEEPINFER_USE_NEXTN_DECODE` controls the maximum draft length (default: 5).
- **Decoder SWA bounded replay:** reduce decoder prefill work by replaying only a bounded suffix. Set `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` and `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140` for the default V4.1 settings; the retained suffix must cover the SWA window plus the maximum backtracking length.
- **Asynchronous scheduling:** overlap CPU batch scheduling with device execution. Enabled by default.
- **Batch-invariant inference:** keep model results identical across different batch compositions. Enable with `DEEPINFER_BATCH_INVARIANT=1` (NVIDIA only).
- **Deterministic sampling:** produce identical outputs for identical input tokens and sampling parameters. Set `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0` and pass a fixed `seq_seed` to `SamplingParams` (NVIDIA only).
- **Structured outputs:** constrain generation to a regex, JSON schema, or EBNF grammar. Pass `so_args={"schema_type": ..., "schema": ...}` to `SamplingParams`; see [examples](examples/_structured_output.py).

</details>

Supported hardware:

- NVIDIA SM100 GPUs
- Huawei Ascend 950 NPUs

Required for a complete inference service (not included in this release):

- A KV cache system
- VE/Prefill/Decode disaggregation (most required engine functionality is already implemented)
- Load balancing across data-parallel replicas for both prefill and decode

## Getting started

Clone this branch together with its upstream dependencies:

```bash
git clone --branch 'RedKnot+DeepInfer' --recurse-submodules https://github.com/rednote-machine-learning/RedKnot.git
cd RedKnot
```

### Prerequisites

- Linux
- GCC >= 13.0
- Python 3.12
- CUDA 13 (NVIDIA only)
- CANN 9.2 (Ascend only)

### Build from source

Before building DeepInfer, please create and activate an empty Python 3.12 environment.

``` bash
# Use `ascend` instead for the Ascend platform
# Keep it exported in the environment where you run DeepInfer
export DEEPINFER_ACCELERATOR=nvidia
./build.sh
```

### Offline inference

The default checkpoint, [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), is
downloaded into the Hugging Face cache on the first run; set `DEEPINFER_HF_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017` to
run from a local copy instead.

``` bash
python examples/offline_inference.py
```

See [examples](examples/README.md) for details.

## Upstream performance benchmarks

| Prefill | Decode |
| :---: | :---: |
| [![Prefill: non-cached input throughput vs. latency](doc/images/prefill_pareto.png)](doc/images/prefill_pareto.png) | [![Decode: output throughput vs. per-user speed](doc/images/decode_pareto.png)](doc/images/decode_pareto.png) |

Measured on 4 SM100 GPUs for prefill and 64 for decode — each within one scale-up domain. To reproduce the benchmarks, see [run_sweep.sh](examples/sweep/run_sweep.sh).

## Evaluation benchmarks

See [eval/README.md](eval/README.md).

## License

DeepInfer is released under the Apache License 2.0. See [LICENSE](LICENSE) for details.

## Acknowledgments

This RedKnot development track builds on [DeepInfer](https://github.com/deepseek-ai/DeepInfer) by DeepSeek-AI. We preserve the upstream source, license, and attribution.

DeepInfer was originally built primarily on [vLLM](https://github.com/vllm-project/vllm), with additional inspiration from [SGLang](https://github.com/sgl-project/sglang) and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM). We thank their developers.

## Citation

```bibtex
@misc{deepinfer2026,
  title = {DeepInfer: High-performance, large-scale inference framework for DeepSeek models},
  author = {DeepSeek-AI},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/deepseek-ai/DeepInfer}},
}
```
