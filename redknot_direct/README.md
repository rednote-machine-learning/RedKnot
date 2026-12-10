# `redknot_direct` — Direct-Stage Non-Prefix KV Reuse for DeepSeek-V4.1-Flash

`redknot_direct` is a self-contained, training-free, zero-shell prefill engine for DeepInfer (`DeepSeek-V4.1-Flash`), leaving `deepinfer/` and the earlier harness in `test/longbench300/` untouched.

Each expert rank serves one independent request (`EP8` or `EP4`, `CP1`):

- Layers `L0–L2` run densely over the prompt (auto-chunked to `32K` with double-buffered pinned host `L2` offload on H200 SM90, and `64K` GPU-resident on B300 SM10.3).
- Offline immutable documents are stored as one atomic `.safetensors` file per unique `(checkpoint_id, left_trim, tokens)` key at **`9.80 KB/token`** (`BF16` Pre-RoPE global KV for `L8/L14/L20` + per-row `INT4` SWA for `L3–L20`, `6.47×` smaller than legacy `63.41 KB/token`; pass `--swa-precision bf16` for lossless SWA).
- Sparse layers `L3–L20` run progressive suffix-query selection controlled exclusively by `--keep-pct`, followed by pre-MoE `L20` YoCo compaction onto the native `140` consumer rows, untouched native `L21–L39`, and DFlash (`nextn=5`) CUDA-graph decoding.
- Bit-exact runtime guards (`--complete-consumer`, `--release-layer-temporaries`, `--release-after-final-selection`) are enabled by default.

## Unified `--keep-pct` Syntax

Specify 1-, 2-, or 3-stage **incremental** percentages of document body tokens joined by `+` (dense full prefill runs alongside as the baseline unless `--skip-full` is passed; duplicate normalized entries such as `20,20+0` are rejected):

| `--keep-pct` | Stages (anchor layers) | Total nominal body % | Typical role |
| --- | --- | ---: | --- |
| **`9+3`** (default) | 2-stage (`L2` 9% → `L14` +3%) | `12%` | Best default speed/accuracy balance; scales through `512K` on both H200 and B300 |
| **`12+4+4`** | 3-stage (`L2` 12% → `L14` +4% → `L20` +4%) | `20%` | Highest training-free accuracy (especially multi-hop QA and long code); runs through `256K` on H200 and `512K` (`--offload`) on B300 |
| **`20`** (or `20+0`) | 1-stage (`L2` 20%) | `20%` | Simplest single-pass selection without mid/deep promotion |

Any custom ratio `Stage1[+Stage2[+Stage3]]` with `Stage1 > 0`, trailing zeros optional, no skipped middle stage (e.g. `9+0+3` is rejected), and sum `<= 100` works directly from the CLI (for example `12+3`, `16+4`, `16`). Unlike the legacy harness in `test/longbench300/`, there is **no** forced `<48K` single-stage fallback; default smoothing (`8,24`) and `online_head=128` activate at `>=96K` (`0,0` and `64` below `96K`).

Optional domain flags on `redknot_direct.bench_repro`:

- Dense cross-file code: `--span-window 2,6`
- Disable C2 smoothing: `--span-window 0,0`
- Contiguous single-document chunks: `--left-overlap 512 --online-head 0`
- Lossless offline SWA cache: `--swa-precision bf16`

## Quick Start

Run commands from the repository root using a Python environment with DeepInfer compiled extensions, `safetensors`, `tokenizers`, and `pynvml`.

### 1. Offline CPU tests (no GPU or weights required)

```bash
python3 -m unittest tests/test_redknot_direct.py -v
```

### 2. Generate public deterministic RULER inputs (or custom JSONL/text)

Use `--haystack noise` for fully offline smoke tests (no network download), or `--haystack essay` (optionally with `--essay-archive /path/to/archive.zip`) for Paul Graham essays.

```bash
# Offline 128K RULER smoke set (1 EP8 wave per task = 16 cases total)
python3 -m redknot_direct.prepare_public_cases \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --mode ruler --haystack noise --length 131072 --per-task 8 --ep-size 8 \
  --keep-pct 9+3,12+4+4 \
  --output /tmp/redknot-cases-128k

# Custom local document(s) or JSONL
python3 -m redknot_direct.prepare_public_cases \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --mode custom --length 131072 --ep-size 8 \
  --files doc1.txt doc2.md --question "What are the key findings?" \
  --keep-pct 9+3 \
  --output /tmp/redknot-cases-custom
```

### 3. Run paired benchmark (`EP8` or `EP4`)

```bash
# 8xH200 (auto: 32K front chunk + pinned L2 host offload + SM90 guards)
DEEPINFER_OWN_RENDEZVOUS=1 TORCHELASTIC_USE_AGENT_STORE=False \
torchrun --standalone --nproc-per-node=8 -m redknot_direct.bench_repro \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --cases /tmp/redknot-cases-128k/cases.json \
  --bank /tmp/redknot-bank \
  --output /tmp/redknot-out-h200 \
  --keep-pct 9+3,12+4+4 \
  --max-model-len 139264 --stage-capacity 65536 --memory-fraction 0.60

# 8xB300 (auto: 64K front chunk + GPU-resident residuals up to 440K)
DEEPINFER_OWN_RENDEZVOUS=1 TORCHELASTIC_USE_AGENT_STORE=False \
torchrun --standalone --nproc-per-node=8 -m redknot_direct.bench_repro \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --cases /tmp/redknot-cases-128k/cases.json \
  --bank /tmp/redknot-bank \
  --output /tmp/redknot-out-b300 \
  --keep-pct 9+3,12+4+4 \
  --max-model-len 139264 --stage-capacity 65536 --memory-fraction 0.60

# 8xB300 at 512K (enable double-buffered PinnedHostPool offload)
DEEPINFER_OWN_RENDEZVOUS=1 TORCHELASTIC_USE_AGENT_STORE=False \
torchrun --standalone --nproc-per-node=8 -m redknot_direct.bench_repro \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --cases /tmp/redknot-cases-512k/cases.json \
  --bank /tmp/redknot-bank \
  --output /tmp/redknot-out-b300-512k \
  --keep-pct 9+3 \
  --offload --max-model-len 540672 --stage-capacity 106496 --memory-fraction 0.60

# 4xB300 half-node (prepare cases with --ep-size 4)
DEEPINFER_OWN_RENDEZVOUS=1 TORCHELASTIC_USE_AGENT_STORE=False \
torchrun --standalone --nproc-per-node=4 -m redknot_direct.bench_repro \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --cases /tmp/redknot-cases-128k-ep4/cases.json \
  --bank /tmp/redknot-bank \
  --output /tmp/redknot-out-b300-ep4 \
  --keep-pct 9+3 \
  --max-model-len 139264 --stage-capacity 65536 --memory-fraction 0.65
```

For mixed-length suites mixing `<=440K` and `>440K` prompts on B300, split waves into `resident.json` and `pooled_offload.json` first:

```bash
python3 -m redknot_direct.production_route \
  --cases cases.json --index index.json --output-dir routed --offload-above-tokens 450560
```

*Note:* If running on a single-node B300 host without RDMA/NCCL GIN, make sure your DeepInfer runtime provides local NVLink Engram support (not bundled in this package). Offline bank files are created automatically on the first run; store `--bank` on `tmpfs`/RAM or fast local NVMe rather than container `overlayfs`.

## Reference Measurements (`EP8`, `CP1`, `9.80 KB/tok` `int4` SWA bank)

Paired single-load hot-wave medians (`1` warmup + `3` rotated waves = 24 requests per entry, `0%` prefix-cache hit, `N*` = cold build+bind waves to break even vs. dense `full`):

| Platform | Context | `full` TTFT | `9+3` TTFT (`speedup`, `N*`) | `12+4+4` TTFT (`speedup`) | Peak HBM |
| --- | ---: | ---: | --- | --- | ---: |
| 8×H200 (SM90, 141 GiB) | `128K` | `69.67 s` | `24.32 s` (`2.86×`, `N*=6`) | `38.89 s` (`1.79×`) | `94.1 GiB` |
| 8×H200 (SM90, 141 GiB) | `256K` | `160.59 s` | `53.71 s` (`2.99×`, `N*=3`) | `87.49 s` (`1.84×`) | `112.1 GiB` |
| 8×H200 (SM90, 141 GiB) | `384K` | `270.60 s` | `90.67 s` (`2.98×`, `N*=2`) | *SM90 65,536-row limit* | `111.8 GiB` |
| 8×H200 (SM90, 141 GiB) | `440K` | `316.03 s` | `108.28 s` (`2.92×`, `N*=2`) | *SM90 65,536-row limit* | `113.5 GiB` |
| 8×H200 (SM90, 141 GiB) | `512K` | `379.77 s` | `133.26 s` (`2.85×`, `N*=2`) | *SM90 65,536-row limit* | `122.8 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `64K` | `1.09 s` | `0.46 s` (`2.38×`, `N*=26`) | `1.41×` | `184.7 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `128K` | `2.11 s` | `0.77 s` (`2.73×`, `N*=20`) | `1.77×` | `205.5 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `256K` | `4.23 s` | `1.50 s` (`2.82×`, `N*=6`) | `1.81×` | `248.5 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `384K` | `6.47 s` | `2.26 s` (`2.86×`, `N*=5`) | `1.82×` | `236.3 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `440K` | `7.38 s` | `2.58 s` (`2.85×`, `N*=5`) | `1.80×` | `266.2 GiB` |
| 8×B300 (`--offload`) | `512K` | `8.78 s` | `4.69 s` (`1.87×`, `N*=6`) | `1.16×` | `228.9 GiB` |

Quality summary (same direct engine):

- **LongBench v2 (`503` tasks, B300 `<=440K` resident / `>440K` offload):** `9+3` scores `51.49%` (`259/503`) vs. `full` `50.70%` (`255/503`, `+0.80 pp`, 95% CI `[-1.79, 3.18]`) at `2.29×` median TTFT speedup.
- **LongBench21 (`2,000` tasks excl. `passage_count`, B300):** `12+4+4` scores `49.48` vs. `full` `48.77` (`+0.71`), `20` scores `48.77`, `9+3` scores `48.70`.
- **RULER `128K / 256K` (4-key MK-NIAH & 4-hop VT):** `9+3` and `12+4+4` both reach `100.0%` on H200 (`128K`) and B300 (`128K / 256K`).

## Known Boundaries & Limitations

- **Workloads to keep on dense `full`:** long chain-of-thought thinking generation (sparse KV increases unclosed thinking loops), full-document summarization, global counting (`passage_count`), and workloads already achieving high exact prefix-cache hits.
- **Compute accounting for multi-stage:** matching the final nominal body percentage (`9+3` = `12%`) processes more cumulative `L3–L20` layer-rows (median `1.282×` on DeepSeek Core 100) than single-stage `12%` because of Stage-1 execution and `L3–L13` promotion replay; judge latency directly by TTFT.
- **H200 SM90 `65,536`-row MoE limit:** upstream SM90 `moe_topk_gate_forward` requires `<=65,536` selected rows per rank (`9+3` stays at `<=63,747` through `512K`; `20` and `12+4+4` exceed `65,536` at `>=384K`).
- **Offline bank amortization:** cold document capture pays off once a shared bank is reused across multiple requests (`N*` above), not for one-shot single-use documents.

## Layout

- `selector.py`: unified `parse_keep_pct` / `parse_keep_pct_list`, `Document`, `Selector`, and native `score_suffix`.
- `bank_store.py`: atomic `.safetensors` bank (`int4` / `bf16` SWA + `bf16` Pre-RoPE global KV), `BoundBank`, and `document_capture`.
- `direct_prefill.py`: `DirectPrefill` hook for `runner.execute_main_model`, pre-MoE `L20` YoCo compaction, `PromptEmbedding` (`L14` Engram reuse), `PinnedHostPool`, and `FrontFrames`.
- `hardware_profile.py`: SM90 vs. SM10.3 `EP4`/`EP8` geometry and offload defaults.
- `h200_dispatch.py`: SM90-only `EPBuffer.dispatch` sync and process-private `tl.int64` row-offset guard.
- `production_route.py`: splits mixed-length manifests across resident and offloaded waves.
- `prepare_public_cases.py`: stdlib-only deterministic RULER and custom text/JSONL input builder.
- `bench_repro.py`, `quality.py`, `telemetry.py`: paired runner, out-of-clock scoring (reusing `test/longbench21/scoring.py` when `--evaluator-cache` is supplied), and NVML GPM telemetry.
- `runtime/`: minimal native cache, query-compaction, decode-profile, and engine-bridge adapters.
