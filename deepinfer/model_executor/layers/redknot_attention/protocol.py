"""Decoupled data protocols for RedKnotAttention.

Defines pure tensor-level interfaces (`ReuseSpan`, `DonorKVView`, `CompactionPlan`,
`AttentionContext`, `AttentionOutput`) so `redknot_attention` has ZERO dependency on
any storage tier (HBM PageBank, SSD Safetensors, or HTTP proxy). External callers
simply implement the 4 read-only methods of `DonorKVView` to feed donor KV states.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch


@dataclass(frozen=True)
class ReuseSpan:
    """Verified exact-token match between target sequence and a donor KV source."""

    target_start: int
    target_end: int
    donor_start: int
    donor_end: int
    # Optional opaque identifier (e.g., HackID from an upstream harness; never interpreted here)
    source_id: str = ""
    # Donor storage page origin (used to check Eq. (5) C2 parity alignment `(donor_start - page_origin) % r == 0`)
    donor_page_origin: int = 0

    def __post_init__(self) -> None:
        if not (0 <= self.target_start < self.target_end):
            raise ValueError(f"Invalid target range [{self.target_start}, {self.target_end})")
        if not (0 <= self.donor_start < self.donor_end):
            raise ValueError(f"Invalid donor range [{self.donor_start}, {self.donor_end})")
        if (self.target_end - self.target_start) != (self.donor_end - self.donor_start):
            raise ValueError("ReuseSpan target length must equal donor length")

    @property
    def length(self) -> int:
        return self.target_end - self.target_start

    def target_to_donor(self, target_pos: int) -> int:
        return self.donor_start + (target_pos - self.target_start)


@runtime_checkable
class DonorKVView(Protocol):
    """Read-only donor KV protocol decoupled from HBM/SSD/network storage engines.

    Any storage backend (DeepInfer HBM PageBank, `multi_agents` SSDHBMKVCacheManager,
    or a simple in-memory dict) can plug into `RedKnotAttention` by implementing these
    four pure tensor getters.
    """

    def get_boundary_sketch(self, donor_start: int, donor_end: int, *, source_id: str = "") -> torch.Tensor | None:
        """Return donor L2-boundary JL sketch `[L, sketch_dim]` (BF16), or None if unavailable."""
        ...

    def get_swa_normalized(
        self, layer_idx: int, donor_start: int, donor_end: int, *, source_id: str = ""
    ) -> torch.Tensor | None:
        """Return pre-RoPE RMSNorm'd donor SWA KV `[L, head_dim]` for target-position halo rotation."""
        ...

    def get_global_prenorm(
        self, layer_idx: int, donor_start: int, donor_end: int, *, ratio: int, source_id: str = ""
    ) -> torch.Tensor | None:
        """Return compressed pre-norm donor Global KV `[G, head_dim]` for aligned slice copy (Eq. 5).

        Must return None if `[donor_start, donor_end)` is not phase-aligned with donor compression
        groups or unavailable, causing RedKnotAttention to fall back cleanly to `get_global_raw`.
        """
        ...

    def get_global_raw(
        self, layer_idx: int, donor_start: int, donor_end: int, *, source_id: str = ""
    ) -> torch.Tensor | None:
        """Return uncompressed donor Global KV raw rows `[L, raw_dim]` for shifted C2 repair."""
        ...


class InMemoryDonorKVView:
    """Self-contained tensor-dict implementation of `DonorKVView` for standalone use & testing."""

    def __init__(self, *, page_origin: int = 0) -> None:
        self.page_origin = int(page_origin)
        self.boundary_sketches: dict[str, torch.Tensor] = {}
        self.swa_normalized: dict[tuple[str, int], torch.Tensor] = {}
        self.global_prenorm: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}  # (tensor, ratio)
        self.global_raw: dict[tuple[str, int], torch.Tensor] = {}

    def put_boundary_sketch(self, sketch: torch.Tensor, *, source_id: str = "") -> None:
        self.boundary_sketches[source_id] = sketch.detach()

    def put_swa_normalized(self, layer_idx: int, tensor: torch.Tensor, *, source_id: str = "") -> None:
        self.swa_normalized[(source_id, int(layer_idx))] = tensor.detach()

    def put_global_prenorm(
        self, layer_idx: int, tensor: torch.Tensor, *, ratio: int, source_id: str = ""
    ) -> None:
        self.global_prenorm[(source_id, int(layer_idx))] = (tensor.detach(), int(ratio))

    def put_global_raw(self, layer_idx: int, tensor: torch.Tensor, *, source_id: str = "") -> None:
        self.global_raw[(source_id, int(layer_idx))] = tensor.detach()

    def get_boundary_sketch(self, donor_start: int, donor_end: int, *, source_id: str = "") -> torch.Tensor | None:
        t = self.boundary_sketches.get(source_id)
        if t is None or donor_end > t.shape[0]:
            return None
        return t[donor_start:donor_end]

    def get_swa_normalized(
        self, layer_idx: int, donor_start: int, donor_end: int, *, source_id: str = ""
    ) -> torch.Tensor | None:
        t = self.swa_normalized.get((source_id, int(layer_idx)))
        if t is None or donor_end > t.shape[0]:
            return None
        return t[donor_start:donor_end]

    def get_global_prenorm(
        self, layer_idx: int, donor_start: int, donor_end: int, *, ratio: int, source_id: str = ""
    ) -> torch.Tensor | None:
        item = self.global_prenorm.get((source_id, int(layer_idx)))
        if item is None:
            return None
        t, stored_ratio = item
        if stored_ratio != ratio:
            return None
        # Check Eq. (5) donor compression phase alignment
        if (donor_start - self.page_origin) % ratio != 0 or (donor_end - donor_start) % ratio != 0:
            return None
        g_start = (donor_start - self.page_origin) // ratio
        g_end = (donor_end - self.page_origin) // ratio
        if g_start < 0 or g_end > t.shape[0]:
            return None
        return t[g_start:g_end]

    def get_global_raw(
        self, layer_idx: int, donor_start: int, donor_end: int, *, source_id: str = ""
    ) -> torch.Tensor | None:
        t = self.global_raw.get((source_id, int(layer_idx)))
        if t is None or donor_end > t.shape[0]:
            return None
        return t[donor_start:donor_end]

    def export_flat_tensors(self, *, source_id: str = "") -> dict[str, torch.Tensor]:
        """Export all captured donor tensors as a flat `{name: Tensor}` dict (storage-agnostic)."""
        out: dict[str, torch.Tensor] = {}
        if source_id in self.boundary_sketches:
            out["boundary_sketch.L3"] = self.boundary_sketches[source_id]
        for (sid, layer), t in self.swa_normalized.items():
            if sid == source_id:
                out[f"swa_normalized.L{layer}"] = t
        for (sid, layer), (t, ratio) in self.global_prenorm.items():
            if sid == source_id:
                out[f"global_prenorm.r{ratio}.L{layer}"] = t
        for (sid, layer), t in self.global_raw.items():
            if sid == source_id:
                out[f"global_raw.L{layer}"] = t
        return out

    @classmethod
    def from_flat_tensors(cls, tensors: dict[str, torch.Tensor], *, source_id: str = "", page_origin: int = 0) -> "InMemoryDonorKVView":
        """Reconstruct a `DonorKVView` from a flat `{name: Tensor}` dict (e.g. loaded from SSD)."""
        view = cls(page_origin=page_origin)
        for name, tensor in tensors.items():
            if name == "boundary_sketch.L3":
                view.put_boundary_sketch(tensor, source_id=source_id)
            elif name.startswith("swa_normalized.L"):
                view.put_swa_normalized(int(name.split(".L", 1)[1]), tensor, source_id=source_id)
            elif name.startswith("global_prenorm.r"):
                rest = name[len("global_prenorm.r"):]
                r_str, l_str = rest.split(".L", 1)
                view.put_global_prenorm(int(l_str), tensor, ratio=int(r_str), source_id=source_id)
            elif name.startswith("global_raw.L"):
                view.put_global_raw(int(name.split(".L", 1)[1]), tensor, source_id=source_id)
        return view


@dataclass(frozen=True)
class CompactionPlan:
    """Result of Layer-3 row selection (head/tail guards + JL-sketch divergence + profitability gate)."""

    seq_len: int
    live_rows: tuple[int, ...]
    skipped_rows: int
    retained_head_rows: int
    retained_tail_rows: int
    divergent_rows: int
    profitable: bool
    spans: tuple[ReuseSpan, ...]
    span_telemetry: tuple[dict[str, Any], ...] = ()

    @property
    def live_count(self) -> int:
        return len(self.live_rows)

    @property
    def skip_ratio(self) -> float:
        return self.skipped_rows / max(1, self.seq_len)

    def live_rows_tensor(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(self.live_rows, dtype=torch.long, device=device)


@dataclass
class AttentionContext:
    """Mutable per-forward cross-layer state passed cleanly across L0..L39."""

    seq_len: int
    positions: torch.Tensor  # [seq_len] int64 absolute positions
    reuse_spans: tuple[ReuseSpan, ...] = ()
    donor_view: DonorKVView | None = None
    # Populated at Layer-3 boundary by `plan_l3_compaction`
    compaction_plan: CompactionPlan | None = None
    # Shared Global KV banks keyed by source layer (2, 8, 14, 20); auto-evicted as bands expire
    global_kv_banks: dict[int, torch.Tensor] = field(default_factory=dict)
    # Shared Sparse Indexer top-k indices keyed by indexer source layer
    indexer_topk_by_source: dict[int, torch.Tensor] = field(default_factory=dict)
    # Optional layer-invariant SWA halo geometry cache (keyed by window_size)
    swa_halo_plan_cache: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Optional sink for capturing fresh donor KV states during a donor prefill pass
    capture_view: InMemoryDonorKVView | None = None
    capture_source_id: str = ""
    # Optional prefix history KV per layer (for prefix-cached turns)
    prefix_swa_kv: dict[int, torch.Tensor] = field(default_factory=dict)
    prefix_global_kv: dict[int, torch.Tensor] = field(default_factory=dict)

    def clear_expired_global_banks(self, current_source_layer: int) -> None:
        for old_src in [k for k in tuple(self.global_kv_banks) if k < current_source_layer]:
            self.global_kv_banks.pop(old_src, None)


@dataclass
class AttentionOutput:
    """Standardized return object for every selectable V4.1 attention backend."""

    output: torch.Tensor  # [M, hidden_size] (M == live_count when compacted, else seq_len)
    backend: str
    layer_idx: int
    stats: dict[str, Any] = field(default_factory=dict)
