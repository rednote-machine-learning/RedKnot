"""Atomic SSD KV Cache persistence and asynchronous SSD -> HBM prefetch manager.

Implements Algorithm 1 and Equation (3) of the RedKnot-MLA Technical Report:
  - Atomic `.safetensors` shard storage under ``<ssd_dir>/blobs/<hack_id[:6]>/<hack_id>.safetensors``
    (with PyTorch ``.pt`` serialization fallback when ``safetensors`` is unavailable).
  - Byte-budgeted ``OrderedDict`` LRU hot cache enforcing:
        b(h) = sum_{T in T_h} numel(T) * elementSize(T),
        U - sum_{x in E} b(x) + b(h) <= B
    while bypassing oversized artifacts (b(h) > B).
  - Coalesced background prefetch pool (``prefetch_to_hbm`` / ``prefetch_batch``):
      * ``hbm_hit``      -> already resident in hot map (promoted to MRU)
      * ``prefetching``  -> background SSD read + pinned host staging + async H2D in flight
      * ``ssd_miss``     -> backing blob absent on SSD
  - Non-blocking ``consume`` / ``get_hbm`` awaiting pending futures outside the cache lock
    with a single demand-load fallback.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from typing import Any

from .hack_id_registry import HackIDRegistry


def _try_import_torch():
    try:
        import torch
        return torch
    except Exception:
        return None


def _try_import_safetensors():
    try:
        from safetensors.torch import load_file, save_file
        return load_file, save_file
    except Exception:
        return None, None


def tensor_dict_nbytes(tensor_dict: dict[str, Any]) -> int:
    total = 0
    for val in tensor_dict.values():
        if hasattr(val, "numel") and hasattr(val, "element_size"):
            total += int(val.numel()) * int(val.element_size())
        elif isinstance(val, (bytes, bytearray)):
            total += len(val)
    return total


@dataclass(frozen=True)
class PrefetchTicket:
    hack_id: str
    status: str  # "hbm_hit" | "prefetching" | "ssd_miss" | "oversized"
    nbytes: int = 0
    blob_path: str = ""
    coalesced: bool = False
    submitted_epoch_ns: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hack_id": self.hack_id,
            "status": self.status,
            "nbytes": self.nbytes,
            "blob_path": self.blob_path,
            "coalesced": self.coalesced,
            "submitted_epoch_ns": self.submitted_epoch_ns,
        }


class SSDHBMKVCacheManager:
    """Two-tier SSD <-> HBM KV cache with atomic persistence and async lookahead prefetch."""

    def __init__(
        self,
        ssd_dir: str | Path,
        *,
        registry: HackIDRegistry | None = None,
        hbm_budget_bytes: int = 2 << 30,
        target_device: str = "cpu",
        max_workers: int = 4,
        pin_host_staging: bool = True,
    ) -> None:
        self.ssd_dir = Path(ssd_dir).resolve()
        self.blobs_dir = self.ssd_dir / "blobs"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.registry = registry if registry is not None else HackIDRegistry(self.ssd_dir, persist=True)
        self.hbm_budget_bytes = max(1, int(hbm_budget_bytes))
        self.target_device = str(target_device)
        self.pin_host_staging = bool(pin_host_staging)

        self._lock = threading.RLock()
        self._hot_map: OrderedDict[str, tuple[dict[str, Any], int]] = OrderedDict()
        self._hot_bytes: int = 0
        self._inflight: dict[str, Future] = {}
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="rk-ssd-prefetch")
        self._stats = {
            "stores": 0,
            "store_bytes": 0,
            "hbm_hits": 0,
            "prefetch_submitted": 0,
            "prefetch_coalesced": 0,
            "ssd_misses": 0,
            "ssd_loads": 0,
            "ssd_load_bytes": 0,
            "lru_evictions": 0,
            "oversized_bypasses": 0,
            "ssd_files_deleted": 0,
        }

    def deterministic_blob_path(self, hack_id: str, *, suffix: str = ".safetensors") -> Path:
        prefix = hack_id[:6] if len(hack_id) >= 6 else hack_id.ljust(6, "_")
        return self.blobs_dir / prefix / f"{hack_id}{suffix}"

    def _resolve_existing_blob(self, hack_id: str) -> Path | None:
        entry = self.registry.get(hack_id, touch=False)
        if entry is not None and entry.blob_path:
            p = Path(entry.blob_path)
            if p.is_file():
                return p
        for suffix in (".safetensors", ".pt"):
            cand = self.deterministic_blob_path(hack_id, suffix=suffix)
            if cand.is_file():
                return cand
        return None

    def _save_tensor_dict_atomic(self, hack_id: str, tensor_dict: dict[str, Any]) -> tuple[Path, int]:
        """Materialize contiguous CPU tensors and atomically write sharded safetensors/pt blob."""
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is required for SSDHBMKVCacheManager tensor persistence")
        cpu_tensors = {}
        for k, v in tensor_dict.items():
            if not isinstance(v, torch.Tensor):
                raise TypeError(f"KV cache entry {k!r} must be a torch.Tensor, got {type(v).__name__}")
            cpu_tensors[str(k)] = v.detach().to(device="cpu").contiguous()

        _, save_file = _try_import_safetensors()
        if save_file is not None:
            dest = self.deterministic_blob_path(hack_id, suffix=".safetensors")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(f".safetensors.tmp.{os.getpid()}.{threading.get_ident()}")
            try:
                save_file(cpu_tensors, str(tmp))
                os.replace(tmp, dest)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
        else:
            dest = self.deterministic_blob_path(hack_id, suffix=".pt")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(f".pt.tmp.{os.getpid()}.{threading.get_ident()}")
            try:
                torch.save(cpu_tensors, str(tmp))
                os.replace(tmp, dest)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
        return dest, int(dest.stat().st_size)

    def _load_tensor_dict(self, blob_path: Path, device: str) -> dict[str, Any]:
        """Load tensors from SSD, pin host staging buffers when targeting GPU/NPU, and move to device."""
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is required for SSDHBMKVCacheManager tensor loading")
        load_file, _ = _try_import_safetensors()
        if blob_path.suffix == ".safetensors" and load_file is not None:
            loaded = load_file(str(blob_path), device="cpu")
        else:
            loaded = torch.load(str(blob_path), map_location="cpu", weights_only=True)

        dev = torch.device(device)
        if dev.type == "cpu":
            return {k: v.contiguous() for k, v in loaded.items()}

        moved = {}
        can_pin = self.pin_host_staging and dev.type == "cuda" and torch.cuda.is_available()
        for k, v in loaded.items():
            t = v.contiguous()
            if can_pin and not t.is_pinned():
                try:
                    t = t.pin_memory()
                except Exception:
                    pass
            moved[k] = t.to(device=dev, non_blocking=True)
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.current_stream(dev).synchronize()
        elif dev.type == "npu" and hasattr(torch, "npu"):
            torch.npu.current_stream(dev).synchronize()
        return moved

    def _admit_hot_unlocked(self, hack_id: str, tensor_dict: dict[str, Any]) -> bool:
        """Admit loaded tensors under byte-budgeted LRU (Eq. 3); bypass if b(h) > B."""
        b_h = tensor_dict_nbytes(tensor_dict)
        if hack_id in self._hot_map:
            _, old_bytes = self._hot_map.pop(hack_id)
            self._hot_bytes -= old_bytes

        if b_h > self.hbm_budget_bytes:
            self._stats["oversized_bypasses"] += 1
            self.registry.mark_residency(hack_id, "ssd_stored", nbytes_hbm=0)
            return False

        # Evict the shortest LRU prefix E such that U - sum(b(E)) + b(h) <= B
        while self._hot_map and (self._hot_bytes + b_h > self.hbm_budget_bytes):
            evicted_id, (_, evicted_bytes) = self._hot_map.popitem(last=False)
            self._hot_bytes -= evicted_bytes
            self._stats["lru_evictions"] += 1
            self.registry.mark_residency(evicted_id, "ssd_stored", nbytes_hbm=0)

        self._hot_map[hack_id] = (tensor_dict, b_h)
        self._hot_bytes += b_h
        self.registry.mark_residency(hack_id, "hbm_hot", nbytes_hbm=b_h)
        return True

    def store(
        self,
        hack_id: str,
        tensor_dict: dict[str, Any],
        *,
        run_id: str = "global",
        kind: str = "kv",
        token_count: int = 0,
        admit_hot: bool = False,
        device: str | None = None,
    ) -> dict[str, Any]:
        """Persist KV tensors atomically to SSD and update the HackID HashMap."""
        blob_path, file_bytes = self._save_tensor_dict_atomic(hack_id, tensor_dict)
        self.registry.mark_ssd_stored(
            hack_id,
            blob_path,
            file_bytes,
            token_count=token_count,
            run_id=run_id,
            kind=kind,
        )
        admitted = False
        with self._lock:
            self._stats["stores"] += 1
            self._stats["store_bytes"] += file_bytes
            if admit_hot:
                dev = str(device or self.target_device)
                hot_tensors = (
                    tensor_dict
                    if dev == "cpu"
                    else self._load_tensor_dict(blob_path, dev)
                )
                admitted = self._admit_hot_unlocked(hack_id, hot_tensors)
        return {
            "hack_id": hack_id,
            "blob_path": str(blob_path),
            "nbytes_ssd": file_bytes,
            "admitted_hot": admitted,
        }

    def prefetch_to_hbm(self, hack_id: str, *, device: str | None = None) -> tuple[PrefetchTicket, Future | None]:
        """Algorithm 1 (Prefetch): serialize lookup & coalesce in-flight SSD -> HBM loads."""
        target_dev = str(device or self.target_device)
        now = time.time_ns()
        with self._lock:
            if hack_id in self._hot_map:
                self._hot_map.move_to_end(hack_id)
                _, nbytes = self._hot_map[hack_id]
                self._stats["hbm_hits"] += 1
                self.registry.mark_residency(hack_id, "hbm_hot", nbytes_hbm=nbytes, increment_prefetch=True)
                return PrefetchTicket(hack_id=hack_id, status="hbm_hit", nbytes=nbytes, submitted_epoch_ns=now), None

            existing_fut = self._inflight.get(hack_id)
            if existing_fut is not None and not existing_fut.done():
                self._stats["prefetch_coalesced"] += 1
                return (
                    PrefetchTicket(
                        hack_id=hack_id,
                        status="prefetching",
                        coalesced=True,
                        submitted_epoch_ns=now,
                    ),
                    existing_fut,
                )

            blob = self._resolve_existing_blob(hack_id)
            if blob is None:
                self._stats["ssd_misses"] += 1
                return PrefetchTicket(hack_id=hack_id, status="ssd_miss", submitted_epoch_ns=now), None

            self.registry.mark_residency(hack_id, "prefetching", increment_prefetch=True)
            self._stats["prefetch_submitted"] += 1

            def _bg_load(hid: str = hack_id, path: Path = blob, dev: str = target_dev) -> dict[str, Any]:
                loaded = self._load_tensor_dict(path, dev)
                nbytes_loaded = tensor_dict_nbytes(loaded)
                with self._lock:
                    self._stats["ssd_loads"] += 1
                    self._stats["ssd_load_bytes"] += nbytes_loaded
                    self._admit_hot_unlocked(hid, loaded)
                    self._inflight.pop(hid, None)
                return loaded

            fut = self._pool.submit(_bg_load)
            self._inflight[hack_id] = fut
            return (
                PrefetchTicket(
                    hack_id=hack_id,
                    status="prefetching",
                    nbytes=int(blob.stat().st_size),
                    blob_path=str(blob),
                    coalesced=False,
                    submitted_epoch_ns=now,
                ),
                fut,
            )

    def prefetch_batch(self, hack_ids: list[str] | tuple[str, ...], *, device: str | None = None) -> list[PrefetchTicket]:
        """Submit deduplicated lookahead prefetch requests preserving first-occurrence order."""
        seen: set[str] = set()
        tickets: list[PrefetchTicket] = []
        for hid in hack_ids:
            if not hid or hid in seen:
                continue
            seen.add(hid)
            ticket, _ = self.prefetch_to_hbm(hid, device=device)
            tickets.append(ticket)
        return tickets

    def get_hbm(self, hack_id: str, *, device: str | None = None, timeout_s: float = 30.0) -> dict[str, Any] | None:
        """Algorithm 1 (Consume): await pending future outside lock, re-verify, single demand fallback."""
        with self._lock:
            if hack_id in self._hot_map:
                self._hot_map.move_to_end(hack_id)
                self._stats["hbm_hits"] += 1
                return self._hot_map[hack_id][0]
            pending = self._inflight.get(hack_id)

        if pending is not None:
            loaded_from_fut = pending.result(timeout=timeout_s)
            with self._lock:
                if hack_id in self._hot_map:
                    self._hot_map.move_to_end(hack_id)
                    return self._hot_map[hack_id][0]
            # Oversized artifact bypassed hot_map; still return the freshly loaded dict on demand.
            return loaded_from_fut

        # Single demand-load fallback
        ticket, fut = self.prefetch_to_hbm(hack_id, device=device)
        if ticket.status == "hbm_hit":
            with self._lock:
                if hack_id in self._hot_map:
                    self._hot_map.move_to_end(hack_id)
                    return self._hot_map[hack_id][0]
        if fut is not None:
            loaded_from_fut = fut.result(timeout=timeout_s)
            with self._lock:
                if hack_id in self._hot_map:
                    self._hot_map.move_to_end(hack_id)
                    return self._hot_map[hack_id][0]
            return loaded_from_fut
        return None

    def evict_hack_ids(self, hack_ids: list[str] | tuple[str, ...], *, delete_ssd: bool = True) -> dict[str, Any]:
        """Reclaim hot HBM entries and optionally unlink SSD blobs for evicted HackIDs."""
        freed_hbm = 0
        deleted_files = 0
        blobs_to_delete: list[Path] = []
        with self._lock:
            for hid in hack_ids:
                fut = self._inflight.pop(hid, None)
                if fut is not None and not fut.done():
                    fut.cancel()
                item = self._hot_map.pop(hid, None)
                if item is not None:
                    freed_hbm += item[1]
                    self._hot_bytes -= item[1]
                if delete_ssd:
                    p = self._resolve_existing_blob(hid)
                    if p is not None:
                        blobs_to_delete.append(p)
        for p in blobs_to_delete:
            try:
                p.unlink(missing_ok=True)
                deleted_files += 1
            except OSError:
                pass
        with self._lock:
            self._stats["ssd_files_deleted"] += deleted_files
        return {"freed_hbm_bytes": freed_hbm, "deleted_ssd_files": deleted_files}

    def evict_run(self, run_id: str, *, delete_ssd: bool = True) -> dict[str, Any]:
        entries = self.registry.evict_run(run_id)
        hids = [e.hack_id for e in entries]
        ev = self.evict_hack_ids(hids, delete_ssd=delete_ssd)
        return {"run_id": run_id, "evicted_hack_ids": len(hids), **ev}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ssd_dir": str(self.ssd_dir),
                "target_device": self.target_device,
                "hbm_budget_bytes": self.hbm_budget_bytes,
                "hot_entries": len(self._hot_map),
                "hot_bytes": self._hot_bytes,
                "inflight_prefetches": sum(1 for f in self._inflight.values() if not f.done()),
                **dict(self._stats),
                "registry": self.registry.stats(),
            }

    def close(self) -> None:
        self._pool.shutdown(wait=True)
