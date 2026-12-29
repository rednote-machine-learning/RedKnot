"""Head-Level KV Cache Paging & Sparse Page-Level Copy-on-Write (CoW).

Decoupled Layer-3 physical page manager for DeepSeek-V4.1-Flash's hybrid KV banks:
  - Separately pages Local SWA (`swa_normalized`), Global MLA (`global_prenorm`, `global_raw`),
    and L2 Boundary JL-Sketch (`boundary_sketch`) tensors into fixed token-stride immutable pages.
  - Enforces a byte-level HBM admission budget with lease-protected LRU eviction.
  - Supports request-local sparse Copy-on-Write (`CoWRequestView`): untouched donor pages
    stay zero-copy shared and immutable, while modified/repaired pages clone ONLY the touched
    page before sealing under the private request.
  - Exposes a zero-dependency `DonorKVView` adapter (`pool.as_donor_view(...)`) directly
    consumable by `redknot_attention.RedKnotAttention` without importing Layer 2.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Iterator
import uuid

import torch


class PagingError(RuntimeError):
    """Raised when a physical page invariant, lease, or CoW contract fails."""


class CapacityError(PagingError):
    """Raised when HBM budget is exhausted and all resident pages are actively leased."""


@dataclass(frozen=True)
class PageKey:
    """Unique immutable identity of one head-level KV cache page."""

    run_id: str
    source_id: str
    bank: str  # "swa_normalized" | "global_prenorm" | "global_raw" | "boundary_sketch"
    layer_idx: int
    page_idx: int
    ratio: int = 1
    private_req_id: str = ""  # Empty for canonical shared donor pages; set for CoW private clones


@dataclass
class PageRecord:
    key: PageKey
    tensor: torch.Tensor
    token_start: int
    token_end: int
    nbytes: int
    lease_count: int = 0
    ref_count: int = 0
    created_ns: int = field(default_factory=time.time_ns)
    last_access_ns: int = field(default_factory=time.time_ns)


@dataclass(frozen=True)
class PageLease:
    lease_id: str
    keys: tuple[PageKey, ...]
    purpose: str


class HeadPagePool:
    """Thread-safe Head-Level KV Page Pool with byte-budgeted LRU and sparse page-level CoW."""

    def __init__(
        self,
        *,
        budget_bytes: int = 4 << 30,
        page_tokens: int = 128,
        device: str | torch.device = "cpu",
    ) -> None:
        if budget_bytes <= 0 or page_tokens <= 0:
            raise ValueError("budget_bytes and page_tokens must be positive")
        self.budget_bytes = int(budget_bytes)
        self.page_tokens = int(page_tokens)
        self.device = torch.device(device)

        self._lock = threading.RLock()
        self._pages: OrderedDict[PageKey, PageRecord] = OrderedDict()
        self._used_bytes: int = 0
        self._bytes_by_bank: dict[str, int] = {}
        self._leases: dict[str, PageLease] = {}
        self._by_run: dict[str, set[PageKey]] = {}
        self._by_request: dict[str, set[PageKey]] = {}
        # Index (run_id, source_id, bank, layer_idx) -> sorted list of PageKeys
        self._series_index: dict[tuple[str, str, str, int], list[PageKey]] = {}
        self._stats = {
            "pages_admitted": 0,
            "pages_evicted_lru": 0,
            "cow_clones": 0,
            "cow_clone_bytes": 0,
            "cow_shared_reads": 0,
            "runs_released": 0,
            "requests_released": 0,
        }

    @staticmethod
    def _tensor_nbytes(t: torch.Tensor) -> int:
        return int(t.numel()) * int(t.element_size())

    def _evict_for_budget_unlocked(self, needed_bytes: int) -> None:
        if needed_bytes > self.budget_bytes:
            raise CapacityError(
                f"Single page ({needed_bytes} B) exceeds total pool budget ({self.budget_bytes} B)"
            )
        while self._used_bytes + needed_bytes > self.budget_bytes:
            victim_key: PageKey | None = None
            for k, rec in self._pages.items():
                if rec.lease_count == 0 and rec.ref_count == 0:
                    victim_key = k
                    break
            if victim_key is None:
                raise CapacityError(
                    f"Cannot admit {needed_bytes} B: used={self._used_bytes}/{self.budget_bytes} B "
                    f"and all {len(self._pages)} pages are actively leased/pinned"
                )
            self._remove_page_unlocked(victim_key)
            self._stats["pages_evicted_lru"] += 1

    def _remove_page_unlocked(self, key: PageKey) -> int:
        rec = self._pages.pop(key, None)
        if rec is None:
            return 0
        self._used_bytes -= rec.nbytes
        self._bytes_by_bank[key.bank] = max(0, self._bytes_by_bank.get(key.bank, 0) - rec.nbytes)
        run_set = self._by_run.get(key.run_id)
        if run_set is not None:
            run_set.discard(key)
            if not run_set:
                self._by_run.pop(key.run_id, None)
        if key.private_req_id:
            req_set = self._by_request.get(key.private_req_id)
            if req_set is not None:
                req_set.discard(key)
                if not req_set:
                    self._by_request.pop(key.private_req_id, None)
        else:
            skey = (key.run_id, key.source_id, key.bank, key.layer_idx)
            lst = self._series_index.get(skey)
            if lst is not None and key in lst:
                lst.remove(key)
                if not lst:
                    self._series_index.pop(skey, None)
        return rec.nbytes

    def admit_page(
        self,
        key: PageKey,
        tensor: torch.Tensor,
        *,
        token_start: int,
        token_end: int,
    ) -> PageRecord:
        """Seal and admit one immutable head-level page into the pool."""
        t = tensor.detach().to(device=self.device).contiguous()
        nbytes = self._tensor_nbytes(t)
        now = time.time_ns()
        with self._lock:
            if key in self._pages:
                existing = self._pages[key]
                existing.last_access_ns = now
                self._pages.move_to_end(key)
                return existing
            self._evict_for_budget_unlocked(nbytes)
            rec = PageRecord(
                key=key,
                tensor=t,
                token_start=int(token_start),
                token_end=int(token_end),
                nbytes=nbytes,
                created_ns=now,
                last_access_ns=now,
            )
            self._pages[key] = rec
            self._used_bytes += nbytes
            self._bytes_by_bank[key.bank] = self._bytes_by_bank.get(key.bank, 0) + nbytes
            self._by_run.setdefault(key.run_id, set()).add(key)
            if key.private_req_id:
                self._by_request.setdefault(key.private_req_id, set()).add(key)
            else:
                skey = (key.run_id, key.source_id, key.bank, key.layer_idx)
                lst = self._series_index.setdefault(skey, [])
                lst.append(key)
                lst.sort(key=lambda pk: pk.page_idx)
            self._stats["pages_admitted"] += 1
            return rec

    def admit_sequence(
        self,
        *,
        run_id: str,
        source_id: str,
        bank: str,
        layer_idx: int,
        tensor: torch.Tensor,
        ratio: int = 1,
        token_offset: int = 0,
    ) -> list[PageKey]:
        """Split a sequence tensor `[rows, ...]` into fixed-size head-level pages and admit them."""
        if ratio <= 0:
            raise ValueError("ratio must be positive")
        rows_per_page = max(1, self.page_tokens // ratio)
        total_rows = int(tensor.shape[0])
        keys: list[PageKey] = []
        p_idx = 0
        row = 0
        while row < total_rows:
            r_end = min(total_rows, row + rows_per_page)
            tok_a = token_offset + row * ratio
            tok_z = token_offset + r_end * ratio
            key = PageKey(
                run_id=str(run_id),
                source_id=str(source_id),
                bank=str(bank),
                layer_idx=int(layer_idx),
                page_idx=p_idx,
                ratio=int(ratio),
            )
            self.admit_page(key, tensor[row:r_end], token_start=tok_a, token_end=tok_z)
            keys.append(key)
            row = r_end
            p_idx += 1
        return keys

    def get_page(self, key: PageKey, *, touch: bool = True) -> PageRecord | None:
        with self._lock:
            rec = self._pages.get(key)
            if rec is not None and touch:
                rec.last_access_ns = time.time_ns()
                self._pages.move_to_end(key)
            return rec

    def list_series_keys(self, run_id: str, source_id: str, bank: str, layer_idx: int) -> list[PageKey]:
        with self._lock:
            return list(self._series_index.get((str(run_id), str(source_id), str(bank), int(layer_idx)), ()))

    def acquire_lease(self, keys: list[PageKey] | tuple[PageKey, ...], *, purpose: str = "read") -> PageLease:
        unique_keys = tuple(dict.fromkeys(keys))
        with self._lock:
            for k in unique_keys:
                if k not in self._pages:
                    raise PagingError(f"Cannot lease non-resident page {k}")
            for k in unique_keys:
                rec = self._pages[k]
                rec.lease_count += 1
                rec.last_access_ns = time.time_ns()
                self._pages.move_to_end(k)
            lid = f"lease-{uuid.uuid4().hex[:12]}"
            lease = PageLease(lease_id=lid, keys=unique_keys, purpose=purpose)
            self._leases[lid] = lease
            return lease

    def release_lease(self, lease_id: str) -> None:
        with self._lock:
            lease = self._leases.pop(lease_id, None)
            if lease is None:
                return
            for k in lease.keys:
                rec = self._pages.get(k)
                if rec is not None and rec.lease_count > 0:
                    rec.lease_count -= 1

    @contextmanager
    def borrow(self, keys: list[PageKey] | tuple[PageKey, ...], *, purpose: str = "borrow") -> Iterator[dict[PageKey, torch.Tensor]]:
        lease = self.acquire_lease(keys, purpose=purpose)
        try:
            with self._lock:
                views = {k: self._pages[k].tensor for k in lease.keys}
            yield views
        finally:
            self.release_lease(lease.lease_id)

    def cow_clone_and_modify(
        self,
        request_id: str,
        source_key: PageKey,
        modifier: Callable[[torch.Tensor], None],
    ) -> PageKey:
        """Sparse Copy-on-Write: clone ONLY `source_key`, mutate private clone, and seal immutably."""
        if not request_id:
            raise ValueError("Nonempty request_id required for CoW write")
        priv_key = PageKey(
            run_id=source_key.run_id,
            source_id=source_key.source_id,
            bank=source_key.bank,
            layer_idx=source_key.layer_idx,
            page_idx=source_key.page_idx,
            ratio=source_key.ratio,
            private_req_id=str(request_id),
        )
        with self.borrow([source_key], purpose=f"cow:{request_id}") as borrowed:
            src_tensor = borrowed[source_key]
            src_version = src_tensor._version
            src_ptr = src_tensor.untyped_storage().data_ptr()
            rec_meta = self.get_page(source_key, touch=False)
            assert rec_meta is not None
            private_clone = src_tensor.clone().contiguous()
            if private_clone.untyped_storage().data_ptr() == src_ptr:
                raise PagingError("CoW clone failed to allocate independent storage")
            modifier(private_clone)
            if src_tensor._version != src_version:
                raise PagingError("CoW modifier mutated immutable canonical donor page")

        self.admit_page(
            priv_key,
            private_clone,
            token_start=rec_meta.token_start,
            token_end=rec_meta.token_end,
        )
        with self._lock:
            self._stats["cow_clones"] += 1
            self._stats["cow_clone_bytes"] += self._tensor_nbytes(private_clone)
        return priv_key

    def create_cow_view(self, request_id: str, *, run_id: str) -> "CoWRequestView":
        return CoWRequestView(self, request_id=request_id, run_id=run_id)

    def release_request(self, request_id: str) -> dict[str, Any]:
        """Reclaim all private CoW clones owned by `request_id` without touching canonical donor pages."""
        freed_bytes = 0
        removed = 0
        with self._lock:
            keys = list(self._by_request.get(str(request_id), ()))
            for k in keys:
                rec = self._pages.get(k)
                if rec is not None and rec.lease_count > 0:
                    raise PagingError(f"Cannot release active leased CoW page {k}")
                freed_bytes += self._remove_page_unlocked(k)
                removed += 1
            if removed:
                self._stats["requests_released"] += 1
        return {"request_id": request_id, "freed_pages": removed, "freed_bytes": freed_bytes}

    def release_run(self, run_id: str) -> dict[str, Any]:
        """Deterministically reclaim ALL canonical + private pages scoped to `run_id`."""
        freed_bytes = 0
        removed = 0
        with self._lock:
            keys = list(self._by_run.get(str(run_id), ()))
            for k in keys:
                rec = self._pages.get(k)
                if rec is not None and rec.lease_count > 0:
                    raise PagingError(f"Cannot release run {run_id}: page {k} still leased")
                freed_bytes += self._remove_page_unlocked(k)
                removed += 1
            if removed:
                self._stats["runs_released"] += 1
        return {"run_id": run_id, "freed_pages": removed, "freed_bytes": freed_bytes}

    def read_token_range(
        self,
        *,
        run_id: str,
        source_id: str,
        bank: str,
        layer_idx: int,
        token_start: int,
        token_end: int,
        ratio: int = 1,
        overrides: dict[PageKey, PageKey] | None = None,
    ) -> torch.Tensor | None:
        """Assemble contiguous slice `[token_start, token_end)` across resident head-level pages."""
        keys = self.list_series_keys(run_id, source_id, bank, layer_idx)
        if not keys:
            return None
        if ratio > 1 and ((token_end - token_start) % ratio != 0):
            return None

        cursor = int(token_start)
        parts: list[torch.Tensor] = []
        with self._lock:
            for base_key in keys:
                eff_key = overrides.get(base_key, base_key) if overrides else base_key
                rec = self._pages.get(eff_key)
                if rec is None or rec.key.ratio != ratio:
                    continue
                if rec.token_end <= cursor or rec.token_start >= token_end:
                    continue
                if rec.token_start > cursor:
                    return None  # Gap in coverage
                # Check phase alignment for compressed C2 pages (Eq. 5)
                if (cursor - rec.token_start) % ratio != 0:
                    return None
                ov_end = min(token_end, rec.token_end)
                if (ov_end - rec.token_start) % ratio != 0:
                    return None
                r0 = (cursor - rec.token_start) // ratio
                r1 = (ov_end - rec.token_start) // ratio
                rec.last_access_ns = time.time_ns()
                self._pages.move_to_end(eff_key)
                if not eff_key.private_req_id:
                    self._stats["cow_shared_reads"] += 1
                parts.append(rec.tensor[r0:r1])
                cursor = ov_end
                if cursor == token_end:
                    break
        if cursor != token_end or not parts:
            return None
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def as_donor_view(self, run_id: str, *, overrides: dict[PageKey, PageKey] | None = None) -> "PagedDonorKVView":
        """Return a zero-dependency DonorKVView compatible with `redknot_attention.RedKnotAttention`."""
        return PagedDonorKVView(self, run_id=run_id, overrides=overrides)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "device": str(self.device),
                "budget_bytes": self.budget_bytes,
                "used_bytes": self._used_bytes,
                "utilization_ratio": round(self._used_bytes / max(1, self.budget_bytes), 4),
                "resident_pages": len(self._pages),
                "active_leases": len(self._leases),
                "active_runs": len(self._by_run),
                "active_cow_requests": len(self._by_request),
                "bytes_by_bank": dict(self._bytes_by_bank),
                **dict(self._stats),
            }


class CoWRequestView:
    """Request-local Copy-on-Write view over shared canonical pages in a `HeadPagePool`."""

    def __init__(self, pool: HeadPagePool, *, request_id: str, run_id: str) -> None:
        self.pool = pool
        self.request_id = str(request_id)
        self.run_id = str(run_id)
        self._overrides: dict[PageKey, PageKey] = {}

    def resolve_key(self, canonical_key: PageKey) -> PageKey:
        return self._overrides.get(canonical_key, canonical_key)

    def write_page(self, canonical_key: PageKey, modifier: Callable[[torch.Tensor], None]) -> PageKey:
        """Clone `canonical_key` on first write; subsequent writes clone from latest private gen."""
        src = self._overrides.get(canonical_key, canonical_key)
        priv = self.pool.cow_clone_and_modify(self.request_id, src, modifier)
        self._overrides[canonical_key] = priv
        return priv

    def read_page(self, canonical_key: PageKey) -> torch.Tensor:
        eff = self.resolve_key(canonical_key)
        rec = self.pool.get_page(eff)
        if rec is None:
            raise PagingError(f"Page {eff} is not resident in pool")
        return rec.tensor

    def as_donor_view(self) -> "PagedDonorKVView":
        return self.pool.as_donor_view(self.run_id, overrides=dict(self._overrides))

    def release(self) -> dict[str, Any]:
        self._overrides.clear()
        return self.pool.release_request(self.request_id)


class PagedDonorKVView:
    """Pure 4-method `DonorKVView` reading directly from `HeadPagePool` (zero Layer-2 import)."""

    def __init__(
        self,
        pool: HeadPagePool,
        *,
        run_id: str,
        overrides: dict[PageKey, PageKey] | None = None,
    ) -> None:
        self.pool = pool
        self.run_id = str(run_id)
        self.overrides = overrides or {}

    def get_boundary_sketch(self, donor_start: int, donor_end: int, *, source_id: str = "") -> torch.Tensor | None:
        return self.pool.read_token_range(
            run_id=self.run_id,
            source_id=source_id,
            bank="boundary_sketch",
            layer_idx=3,
            token_start=donor_start,
            token_end=donor_end,
            ratio=1,
            overrides=self.overrides,
        )

    def get_swa_normalized(
        self, layer_idx: int, donor_start: int, donor_end: int, *, source_id: str = ""
    ) -> torch.Tensor | None:
        return self.pool.read_token_range(
            run_id=self.run_id,
            source_id=source_id,
            bank="swa_normalized",
            layer_idx=layer_idx,
            token_start=donor_start,
            token_end=donor_end,
            ratio=1,
            overrides=self.overrides,
        )

    def get_global_prenorm(
        self, layer_idx: int, donor_start: int, donor_end: int, *, ratio: int, source_id: str = ""
    ) -> torch.Tensor | None:
        return self.pool.read_token_range(
            run_id=self.run_id,
            source_id=source_id,
            bank="global_prenorm",
            layer_idx=layer_idx,
            token_start=donor_start,
            token_end=donor_end,
            ratio=ratio,
            overrides=self.overrides,
        )

    def get_global_raw(
        self, layer_idx: int, donor_start: int, donor_end: int, *, source_id: str = ""
    ) -> torch.Tensor | None:
        return self.pool.read_token_range(
            run_id=self.run_id,
            source_id=source_id,
            bank="global_raw",
            layer_idx=layer_idx,
            token_start=donor_start,
            token_end=donor_end,
            ratio=1,
            overrides=self.overrides,
        )
