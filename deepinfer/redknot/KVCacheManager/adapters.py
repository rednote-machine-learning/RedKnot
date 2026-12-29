"""Thin Cross-Layer Bridge connecting SSD Hack-KV (Layer 1) <-> HeadPagePool (Layer 3) <-> RedKnotAttention (Layer 2).

Zero circular imports: uses duck-typed protocols (`store` / `prefetch_batch` / `get_hbm` from
`SSDHBMKVCacheManager`, and `as_donor_view()` returning a 4-method `DonorKVView` for
`RedKnotAttention`).
"""
from __future__ import annotations

from typing import Any

import torch

from .paging import HeadPagePool, PagedDonorKVView


class SSDBackedPagePoolBridge:
    """Bidirectional offload/prefetch bridge between SSD Hack-KV tier and HBM `HeadPagePool`."""

    @staticmethod
    def export_pool_source_tensors(pool: HeadPagePool, *, run_id: str, source_id: str) -> dict[str, torch.Tensor]:
        """Serialize all canonical pages for `(run_id, source_id)` into a flat `{name: Tensor}` dict."""
        flat: dict[str, torch.Tensor] = {}
        with pool._lock:
            series_keys = [
                (bank, layer_idx)
                for (rid, sid, bank, layer_idx) in pool._series_index.keys()
                if rid == str(run_id) and sid == str(source_id)
            ]
        for bank, layer_idx in sorted(series_keys):
            pkeys = pool.list_series_keys(run_id, source_id, bank, layer_idx)
            if not pkeys:
                continue
            parts: list[torch.Tensor] = []
            ratio = pkeys[0].ratio
            for pk in pkeys:
                rec = pool.get_page(pk, touch=False)
                if rec is not None:
                    parts.append(rec.tensor)
            if not parts:
                continue
            merged = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            if bank == "boundary_sketch":
                flat["boundary_sketch.L3"] = merged
            elif bank == "swa_normalized":
                flat[f"swa_normalized.L{layer_idx}"] = merged
            elif bank == "global_prenorm":
                flat[f"global_prenorm.r{ratio}.L{layer_idx}"] = merged
            elif bank == "global_raw":
                flat[f"global_raw.L{layer_idx}"] = merged
        return flat

    @staticmethod
    def admit_flat_tensors_to_pool(
        pool: HeadPagePool,
        tensors: dict[str, torch.Tensor],
        *,
        run_id: str,
        source_id: str,
    ) -> dict[str, int]:
        """Ingest a flat `{name: Tensor}` donor bundle into head-level pages in `HeadPagePool`."""
        counts = {"swa_pages": 0, "global_prenorm_pages": 0, "global_raw_pages": 0, "sketch_pages": 0}
        for name, tensor in tensors.items():
            if name == "boundary_sketch.L3":
                keys = pool.admit_sequence(
                    run_id=run_id, source_id=source_id, bank="boundary_sketch", layer_idx=3, tensor=tensor, ratio=1
                )
                counts["sketch_pages"] += len(keys)
            elif name.startswith("swa_normalized.L"):
                layer = int(name.split(".L", 1)[1])
                keys = pool.admit_sequence(
                    run_id=run_id, source_id=source_id, bank="swa_normalized", layer_idx=layer, tensor=tensor, ratio=1
                )
                counts["swa_pages"] += len(keys)
            elif name.startswith("global_prenorm.r"):
                rest = name[len("global_prenorm.r") :]
                r_str, l_str = rest.split(".L", 1)
                keys = pool.admit_sequence(
                    run_id=run_id,
                    source_id=source_id,
                    bank="global_prenorm",
                    layer_idx=int(l_str),
                    tensor=tensor,
                    ratio=int(r_str),
                )
                counts["global_prenorm_pages"] += len(keys)
            elif name.startswith("global_raw.L"):
                layer = int(name.split(".L", 1)[1])
                keys = pool.admit_sequence(
                    run_id=run_id, source_id=source_id, bank="global_raw", layer_idx=layer, tensor=tensor, ratio=1
                )
                counts["global_raw_pages"] += len(keys)
        return counts

    @classmethod
    def offload_to_ssd(
        cls,
        pool: HeadPagePool,
        ssd_cache: Any,
        *,
        run_id: str,
        source_id: str,
        hack_id: str,
        kind: str = "kv",
    ) -> dict[str, Any]:
        """Persist head-level KV pages from HBM `HeadPagePool` to SSD `.safetensors` under `hack_id`."""
        flat = cls.export_pool_source_tensors(pool, run_id=run_id, source_id=source_id)
        if not flat:
            raise ValueError(f"No resident pages in HeadPagePool for run_id={run_id!r}, source_id={source_id!r}")
        receipt = ssd_cache.store(hack_id, flat, run_id=run_id, kind=kind)
        return {"hack_id": hack_id, "num_tensors": len(flat), **receipt}

    @classmethod
    def load_prefetched_into_pool(
        cls,
        pool: HeadPagePool,
        ssd_cache: Any,
        *,
        run_id: str,
        source_id: str,
        hack_id: str,
        timeout_s: float = 30.0,
    ) -> tuple[PagedDonorKVView, dict[str, int]]:
        """Consume prefetched KV tensors from `SSDHBMKVCacheManager` into `HeadPagePool` -> `DonorKVView`."""
        loaded = ssd_cache.get_hbm(hack_id, timeout_s=timeout_s)
        if loaded is None:
            raise FileNotFoundError(f"SSD KV cache miss for hack_id={hack_id!r}")
        counts = cls.admit_flat_tensors_to_pool(pool, loaded, run_id=run_id, source_id=source_id)
        return pool.as_donor_view(run_id), counts
