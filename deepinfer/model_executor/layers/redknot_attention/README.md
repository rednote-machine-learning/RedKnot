# `deepinfer/model_executor/layers/redknot_attention/` — Standalone Selectable Attention Backend for DeepSeek-V4.1-Flash

Pure, zero-coupling Attention backend package implementing **Section 2.2** of the RedKnot-MLA Technical Report exclusively for **DeepSeek-V4.1-Flash** (40-layer hybrid SWA + C2/C1 MLA + Top-512 Sparse Indexer).

## Design Principles

- **Completely Decoupled**: Imports ONLY `torch` (+ optional `triton` on NVIDIA SM90 / native sparse MLA on Ascend 950DT). Zero imports from `deepinfer/redknot/TransparentModule/`, `capsule/`, SSD I/O, or HTTP serving.
- **Selectable Backend Registry**: Switch cleanly between `"redknot"` and `"standard"` with identical weights (`state_dict()`):
  ```python
  from deepinfer.model_executor.layers.redknot_attention import DeepSeekV41FlashConfig, RedKnotConfig, build_attention

  cfg = DeepSeekV41FlashConfig()
  attn_rk  = build_attention("redknot",  config=cfg, layer_idx=8, redknot_config=RedKnotConfig())
  attn_std = build_attention("standard", config=cfg, layer_idx=8)
  ```
- **Storage-Agnostic Donor Protocol**: Any upstream KV store (HBM `PageBank`, `deepinfer.redknot.TransparentModule` `SSDHBMKVCacheManager`, or an in-memory dict) plugs in via the 4-method read-only `DonorKVView` protocol (`get_boundary_sketch`, `get_swa_normalized`, `get_global_prenorm`, `get_global_raw`).

## Module Layout

| File | Responsibility |
|---|---|
| `config.py` | Exact DeepSeek-V4.1-Flash 40-layer topology (`L0–L1` SWA-only, `L2/L8/L14` C2 $r{=}2$, `L20` C1 $r{=}1$, 8 Indexer layers `topk=512`) and `RedKnotConfig`. |
| `protocol.py` | Pure data protocols (`ReuseSpan`, `DonorKVView`, `InMemoryDonorKVView`, `CompactionPlan`, `AttentionContext`, `AttentionOutput`). |
| `compaction.py` | Stateless Layer-3 row compaction: 64-D Rademacher JL-sketch divergence scoring (Eq. 4), symmetric 128-token head/tail guards, top-6% 256-row block selection, profitability gate ($D \ge 256 \land D/Q \ge 20\%$). |
| `kernels.py` | Standalone dual-bank mask-free sparse MLA dispatcher (`triton_sm90` dynamic zero-concat kernel, `ascend_950dt`, and exact FP32-accumulated `torch` reference) + `rms_norm` & `apply_rope_tail`. |
| `attention.py` | `StandardV41Attention`, `RedKnotAttention`, `build_attention`, `V41AttentionStack`. |
