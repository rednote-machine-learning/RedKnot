"""Shared head/page contracts; no model import, GPU work, or inferred geometry."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Optional, Tuple


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True, order=True)
class PhysicalPageKey:
    """``layer`` identifies physical producer storage, including cross-layer aliases."""
    model_id: str
    layer: int
    component: str
    physical_head: int
    material_id: str
    material_version: str
    variant_id: str
    token_start: int
    token_end: int

    def __post_init__(self):
        if (any(not isinstance(x, str) or not x for x in
                (self.model_id, self.component, self.material_id, self.material_version, self.variant_id))
                or type(self.layer) is not int or self.layer < 0
                or type(self.physical_head) is not int or self.physical_head < 0
                or type(self.token_start) is not int or type(self.token_end) is not int
                or not 0 <= self.token_start < self.token_end):
            raise ValueError("Exact physical page identity and valid material-local interval required")


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    physical_heads: int
    q_to_physical: Tuple[int, ...]
    head_dim: int
    dtype_bytes: int
    page_tokens: int = 128
    tokens_per_row: int = 1
    kind: str = "kv"
    position_policy: str = "backend_defined"
    source_layer: Optional[int] = None
    bank: str = "global"
    dependency_banks: Tuple[str, ...] = ()

    def __post_init__(self):
        if (not self.name or self.kind not in ("kv", "latent", "head_output", "index", "state")
                or self.bank not in ("global", "swa", "auxiliary")
                or any(type(x) is not int or x <= 0 for x in
                       (self.physical_heads, self.head_dim, self.dtype_bytes, self.page_tokens, self.tokens_per_row))
                or not self.q_to_physical
                or any(type(h) is not int or not 0 <= h < self.physical_heads for h in self.q_to_physical)
                or self.page_tokens % self.tokens_per_row):
            raise ValueError("Backend-owned component geometry required")
        if self.source_layer is not None and (type(self.source_layer) is not int or self.source_layer < 0):
            raise ValueError("Physical producer layer must be explicit when storage is shared")
        if (len(set(self.dependency_banks)) != len(self.dependency_banks)
                or any(bank not in ("global", "swa") for bank in self.dependency_banks)
                or (self.bank != "auxiliary" and self.dependency_banks)):
            raise ValueError("Auxiliary storage requires explicit consuming banks, never a guessed Qhead job")

    def nbytes(self, key: PhysicalPageKey):
        if key.component != self.name or not 0 <= key.physical_head < self.physical_heads:
            raise ValueError("Page does not belong to this physical component")
        if key.token_start % self.tokens_per_row:
            raise ValueError("Compressed storage row must begin at its actual alignment")
        rows = (key.token_end + self.tokens_per_row - 1) // self.tokens_per_row - key.token_start // self.tokens_per_row
        return rows * self.head_dim * self.dtype_bytes


@dataclass(frozen=True)
class HeadLayout:
    model_id: str
    layer: int
    query_heads: int
    components: Tuple[ComponentSpec, ...]
    layout_evidence: str

    def __post_init__(self):
        if (not self.model_id or not self.layout_evidence or type(self.layer) is not int or self.layer < 0
                or type(self.query_heads) is not int or self.query_heads <= 0 or not self.components
                or len({x.name for x in self.components}) != len(self.components)
                or any(len(x.q_to_physical) != self.query_heads for x in self.components)):
            raise ValueError("Explicit query-to-storage-head layout with source evidence required")

    def component(self, name):
        for value in self.components:
            if value.name == name:
                return value
        raise KeyError(name)

    def page_views(self, material_id, material_version, variant_id, material_tokens,
                   token_start, token_end, query_heads, component_names, *,
                   coverage_start=0, coverage_end=None):
        """Qhead views → canonical physical pages, never copies per logical view.

        All intervals use material-local *token* coordinates. Fixed pages are
        bounded by full material size, so two partial reads address the same
        physical page. Sparse backend components supply their actual intervals
        in separate calls; an absent halo/source page is never synthesized here.
        """
        coverage_end = material_tokens if coverage_end is None else coverage_end
        if (type(material_tokens) is not int
                or not 0 <= coverage_start <= token_start < token_end <= coverage_end <= material_tokens
                or len(set(query_heads)) != len(query_heads)
                or any(type(h) is not int or not 0 <= h < self.query_heads for h in query_heads)):
            raise ValueError("Valid actual material interval and unique logical query heads required")
        result = {}
        for head in query_heads:
            keys = []
            for name in component_names:
                spec = self.component(name)
                first = coverage_start + (token_start - coverage_start) // spec.page_tokens * spec.page_tokens
                for start in range(first,
                                   token_end, spec.page_tokens):
                    keys.append(PhysicalPageKey(self.model_id,
                        self.layer if spec.source_layer is None else spec.source_layer,
                        name, spec.q_to_physical[head],
                        material_id, material_version, variant_id, start,
                        min(start + spec.page_tokens, coverage_end)))
            result[head] = tuple(keys)
        return result

    def unique_bytes(self, views):
        keys = {key for pages in views.values() for key in pages}
        return sum(self.component(key.component).nbytes(key) for key in keys)


@dataclass(frozen=True)
class HeadWork:
    """One independently scheduled Qhead; page sharing remains explicit."""
    work_id: str
    layer: int
    query_head: int
    token_start: int
    token_end: int
    required_pages: Tuple[PhysicalPageKey, ...]
    dense_compute_cost: float
    reuse_compute_cost: float
    correction_cost: float = 0.0
    bank: str = "global"
    allow_reuse: bool = True

    def __post_init__(self):
        if (not self.work_id or self.bank not in ("global", "swa", "auxiliary")
                or type(self.allow_reuse) is not bool or not 0 <= self.token_start < self.token_end
                or self.query_head < 0 or self.layer < 0
                or any(not math.isfinite(x) or x < 0 for x in
                       (self.dense_compute_cost, self.reuse_compute_cost, self.correction_cost))
                or len(set(self.required_pages)) != len(self.required_pages)):
            raise ValueError("Exact head work identity, required physical pages and measured/calibrated costs required")
