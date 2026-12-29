"""DeepSeek-V4.1-Flash architecture topology and RedKnotAttention configuration.

Strictly scoped to DeepSeek-V4.1-Flash's 40-layer hybrid SWA + C2/C1 MLA layout:
  - L0..L1   : SWA-only dense warmup layers (compress_ratio = 0; L1 hosts Engram)
  - L2..L19  : Hybrid Local SWA (W=128) + Global C2 pairwise MLA (r=2)
               Global KV source bands: L2 -> [2..7], L8 -> [8..13], L14 -> [14..19]
  - L20..L39 : Hybrid Local SWA (W=128) + Global C1 uncompressed MLA (r=1)
               Global KV source band:  L20 -> [20..39]
  - Indexers : 8 sparse indexer source layers [2, 8, 14, 20, 24, 28, 32, 36] (top-512)

Zero dependency on serving, HTTP, SSD, or agent-harness packages.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class DeepSeekV41FlashConfig:
    """Exact attention geometry of DeepSeek-V4.1-Flash (from model config.json)."""

    model_type: str = "deepseek_v41_text"
    num_hidden_layers: int = 40
    hidden_size: int = 5120
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    sliding_window: int = 128
    # Exact 40-layer compression schedule: L0-L1=0 (SWA-only), L2-L19=2 (C2), L20-L39=1 (C1)
    compress_ratios: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    engram_layer_ids: tuple[int, ...] = (1, 14)
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 1048576

    def __post_init__(self) -> None:
        if len(self.compress_ratios) < self.num_hidden_layers:
            raise ValueError(
                f"compress_ratios length ({len(self.compress_ratios)}) < num_hidden_layers ({self.num_hidden_layers})"
            )
        if self.qk_rope_head_dim > self.head_dim or self.qk_rope_head_dim % 2 != 0:
            raise ValueError("qk_rope_head_dim must be an even integer <= head_dim")
        if self.sliding_window <= 0:
            raise ValueError("sliding_window must be positive")

    @property
    def softmax_scale(self) -> float:
        return 1.0 / math.sqrt(float(self.head_dim))

    def validate_layer(self, layer_idx: int) -> None:
        if not (0 <= layer_idx < self.num_hidden_layers):
            raise ValueError(f"layer_idx={layer_idx} out of range [0, {self.num_hidden_layers})")

    def compress_ratio(self, layer_idx: int) -> int:
        self.validate_layer(layer_idx)
        return int(self.compress_ratios[layer_idx])

    def has_global_kv(self, layer_idx: int) -> bool:
        return self.compress_ratio(layer_idx) > 0

    def is_kv_source(self, layer_idx: int) -> bool:
        self.validate_layer(layer_idx)
        return layer_idx in self.kv_source_layer_ids

    def global_kv_source_for(self, layer_idx: int) -> int | None:
        """Return the owning global KV source layer (2, 8, 14, or 20), or None for L0-L1."""
        if not self.has_global_kv(layer_idx):
            return None
        owners = [s for s in self.kv_source_layer_ids if s <= layer_idx]
        if not owners:
            raise ValueError(f"Layer {layer_idx} has global KV but no source layer <= {layer_idx}")
        return owners[-1]

    def has_local_indexer(self, layer_idx: int) -> bool:
        self.validate_layer(layer_idx)
        return layer_idx in self.index_source_layer_ids

    def indexer_source_for(self, layer_idx: int) -> int | None:
        if not self.has_global_kv(layer_idx):
            return None
        owners = [s for s in self.index_source_layer_ids if s <= layer_idx]
        return owners[-1] if owners else None

    def is_sparse_layer(self, layer_idx: int) -> bool:
        return self.indexer_source_for(layer_idx) is not None

    @classmethod
    def tiny_for_test(cls, **overrides) -> "DeepSeekV41FlashConfig":
        """Lightweight DeepSeek-V4.1-Flash topology preserving exact C2/C1/SWA ratios for fast tests."""
        base = cls(
            hidden_size=128,
            num_attention_heads=8,
            head_dim=64,
            qk_rope_head_dim=16,
            q_lora_rank=64,
            o_lora_rank=64,
            o_groups=4,
            sliding_window=16,
            index_n_heads=4,
            index_head_dim=32,
            index_topk=32,
        )
        return replace(base, **overrides) if overrides else base


@dataclass(frozen=True)
class RedKnotConfig:
    """Algorithmic hyperparameters for RedKnotAttention (Technical Report Section 2.2)."""

    # L0-L2 run dense warmup; physical row compaction + dual-bank reuse activates at L3.
    compaction_start_layer: int = 3
    # Symmetric boundary guards (default 128 = sliding_window W)
    retained_head_tokens: int = 128
    retained_tail_tokens: int = 128
    native_tail_tokens: int = 128
    # L2-boundary Rademacher JL-sketch divergence selection
    boundary_sketch_dim: int = 64
    selective_recompute_ratio: float = 0.06
    selective_block_size: int = 256
    span_divergence_threshold: float = 0.0
    block_divergence_threshold: float = 0.0
    # Profitability gate: compact only if skipped rows D >= 256 and D / Q >= 0.20
    min_compaction_skip_rows: int = 256
    min_compaction_skip_ratio: float = 0.20
    # Attention kernel backend: "auto" | "triton_sm90" | "ascend_950dt" | "torch"
    kernel_backend: str = "auto"

    def __post_init__(self) -> None:
        if self.compaction_start_layer < 0:
            raise ValueError("compaction_start_layer must be nonnegative")
        if not (0.0 <= self.selective_recompute_ratio <= 1.0):
            raise ValueError("selective_recompute_ratio must be in [0, 1]")
        if self.selective_block_size <= 0 or self.boundary_sketch_dim <= 0:
            raise ValueError("selective_block_size and boundary_sketch_dim must be positive")
        if self.kernel_backend not in ("auto", "triton_sm90", "ascend_950dt", "torch"):
            raise ValueError(f"Unsupported kernel_backend={self.kernel_backend!r}")
