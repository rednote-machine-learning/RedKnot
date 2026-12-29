"""Two-Tier Automatic KV Cache Expiry & Garbage Collection Reaper (`KVLifecycleReaper`).

Enforces leak-free, zero-intervention KV lifecycle management across HBM and SSD:
  - **Tier 1 (HBM `HeadPagePool` -> SSD Demotion)**:
      * Evicts/demotes unleased pages idle longer than `hbm_idle_ttl_s`.
      * When HBM utilization exceeds `hbm_high_watermark`, demotes LRU unleased pages
        down to `hbm_low_watermark`.
      * Strictly respects active `PageLease` pins (never evicts in-flight pages).
      * Invokes optional `offload_callback(run_id, source_id)` before dropping HBM pages
        so warm context is seamlessly demoted to SSD rather than lost.
  - **Tier 2 (SSD Auto-Deletion & Disk Quota Enforcement)**:
      * Deletes SSD `.safetensors`/`.pt` blobs and HashMap entries whose sliding idle time
        `(now - last_access_epoch_ns)` exceeds `ssd_idle_ttl_s` (every reuse refreshes TTL!).
      * Enforces `ssd_quota_bytes` via oldest-access LRU deletion.
      * Cleans orphaned `.tmp.*` crash-leftover files on startup.

Zero imports from `multi_agents` or `redknot_attention` (duck-typed SSD cache protocol).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Callable

from .paging import HeadPagePool, PageKey


@dataclass(frozen=True)
class LifecyclePolicy:
    """Automatic expiry & watermark policy for two-tier HBM + SSD KV cache management."""

    hbm_idle_ttl_s: float = 120.0
    hbm_high_watermark: float = 0.80
    hbm_low_watermark: float = 0.60
    ssd_idle_ttl_s: float = 1800.0  # 30 min sliding TTL (refreshed on every hit)
    ssd_quota_bytes: int = 200 << 30  # 200 GiB disk cap
    sweep_interval_s: float = 15.0

    def __post_init__(self) -> None:
        if self.hbm_idle_ttl_s < 0.0 or self.ssd_idle_ttl_s < 0.0:
            raise ValueError("TTL values must be nonnegative")
        if not (0.0 < self.hbm_low_watermark <= self.hbm_high_watermark <= 1.0):
            raise ValueError("Watermarks must satisfy 0 < low <= high <= 1")
        if self.ssd_quota_bytes <= 0 or self.sweep_interval_s <= 0.0:
            raise ValueError("ssd_quota_bytes and sweep_interval_s must be positive")


class KVLifecycleReaper:
    """Background & on-demand garbage collector for HBM HeadPagePool + SSD KV cache."""

    def __init__(
        self,
        *,
        hbm_pool: HeadPagePool | None = None,
        ssd_cache: Any | None = None,
        policy: LifecyclePolicy | None = None,
        offload_callback: Callable[[str, str], None] | None = None,
    ) -> None:
        self.hbm_pool = hbm_pool
        self.ssd_cache = ssd_cache
        self.policy = policy if policy is not None else LifecyclePolicy()
        self.offload_callback = offload_callback

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stats = {
            "sweeps": 0,
            "hbm_pages_expired_ttl": 0,
            "hbm_pages_demoted_watermark": 0,
            "hbm_bytes_freed": 0,
            "hbm_pinned_skipped": 0,
            "hbm_offload_calls": 0,
            "ssd_entries_expired_ttl": 0,
            "ssd_entries_evicted_quota": 0,
            "ssd_bytes_freed": 0,
            "orphan_tmp_files_deleted": 0,
            "last_sweep_epoch_ns": 0,
        }

    def cleanup_orphan_tmp_files(self) -> int:
        """Delete incomplete `.tmp.*` artifacts left behind by crashes in SSD cache dir."""
        if self.ssd_cache is None:
            return 0
        ssd_dir = getattr(self.ssd_cache, "ssd_dir", None)
        if ssd_dir is None:
            return 0
        root = Path(ssd_dir)
        if not root.is_dir():
            return 0
        deleted = 0
        for p in root.rglob("*.tmp.*"):
            if p.is_file():
                try:
                    p.unlink(missing_ok=True)
                    deleted += 1
                except OSError:
                    pass
        with self._lock:
            self._stats["orphan_tmp_files_deleted"] += deleted
        return deleted

    def _sweep_hbm(self, now_ns: int) -> dict[str, int]:
        pool = self.hbm_pool
        if pool is None:
            return {"expired_ttl": 0, "demoted_watermark": 0, "freed_bytes": 0, "pinned_skipped": 0}

        ttl_ns = int(self.policy.hbm_idle_ttl_s * 1e9)
        high_bytes = int(pool.budget_bytes * self.policy.hbm_high_watermark)
        low_bytes = int(pool.budget_bytes * self.policy.hbm_low_watermark)

        ttl_victims: list[PageKey] = []
        wm_victims: list[PageKey] = []
        pinned_skipped = 0
        offloaded_sources: set[tuple[str, str]] = set()

        # Pass 1: identify idle-TTL victims (without mutating yet so offload runs safely)
        with pool._lock:
            projected_bytes = pool._used_bytes
            for key, rec in list(pool._pages.items()):
                idle_ns = now_ns - rec.last_access_ns
                if ttl_ns > 0 and idle_ns >= ttl_ns:
                    if rec.lease_count > 0 or rec.ref_count > 0:
                        pinned_skipped += 1
                    else:
                        ttl_victims.append(key)
                        projected_bytes -= rec.nbytes

            # Pass 2: if at or above high watermark, demote oldest unleased pages down to low watermark
            if projected_bytes >= high_bytes and high_bytes > low_bytes:
                ttl_set = set(ttl_victims)
                for key, rec in list(pool._pages.items()):
                    if projected_bytes <= low_bytes:
                        break
                    if key in ttl_set:
                        continue
                    if rec.lease_count > 0 or rec.ref_count > 0:
                        pinned_skipped += 1
                        continue
                    wm_victims.append(key)
                    projected_bytes -= rec.nbytes

        all_victims = ttl_victims + wm_victims
        # Optional offload to SSD BEFORE removing canonical pages from HBM
        if self.offload_callback is not None and all_victims:
            for k in all_victims:
                if not k.private_req_id:
                    pair = (k.run_id, k.source_id)
                    if pair not in offloaded_sources:
                        offloaded_sources.add(pair)
                        try:
                            self.offload_callback(k.run_id, k.source_id)
                            with self._lock:
                                self._stats["hbm_offload_calls"] += 1
                        except Exception:
                            pass

        # Re-check lease_count under lock right before actual removal (race-free!)
        freed_bytes = 0
        actual_ttl = 0
        actual_wm = 0
        ttl_set = set(ttl_victims)
        with pool._lock:
            for k in all_victims:
                rec = pool._pages.get(k)
                if rec is None:
                    continue
                if rec.lease_count > 0 or rec.ref_count > 0:
                    pinned_skipped += 1
                    continue
                freed_bytes += pool._remove_page_unlocked(k)
                if k in ttl_set:
                    actual_ttl += 1
                else:
                    actual_wm += 1

        return {
            "expired_ttl": actual_ttl,
            "demoted_watermark": actual_wm,
            "freed_bytes": freed_bytes,
            "pinned_skipped": pinned_skipped,
        }

    def _sweep_ssd(self, now_ns: int) -> dict[str, int]:
        ssd = self.ssd_cache
        if ssd is None:
            return {"expired_ttl": 0, "evicted_quota": 0, "freed_bytes": 0}
        registry = getattr(ssd, "registry", None)
        if registry is None:
            return {"expired_ttl": 0, "evicted_quota": 0, "freed_bytes": 0}

        ttl_ns = int(self.policy.ssd_idle_ttl_s * 1e9)
        entries = registry.list_entries() if hasattr(registry, "list_entries") else list(registry._entries.values())

        expired_ids: list[str] = []
        expired_bytes = 0
        surviving: list[Any] = []
        for entry in entries:
            idle_ns = now_ns - int(entry.last_access_epoch_ns)
            if ttl_ns > 0 and idle_ns >= ttl_ns:
                expired_ids.append(entry.hack_id)
                expired_bytes += int(entry.nbytes_ssd)
            else:
                surviving.append(entry)

        quota_ids: list[str] = []
        quota_bytes = 0
        total_ssd_bytes = sum(int(e.nbytes_ssd) for e in surviving)
        if total_ssd_bytes > self.policy.ssd_quota_bytes:
            # Evict least-recently-accessed SSD blobs until within quota
            surviving.sort(key=lambda e: int(e.last_access_epoch_ns))
            for entry in surviving:
                if total_ssd_bytes <= self.policy.ssd_quota_bytes:
                    break
                quota_ids.append(entry.hack_id)
                b = int(entry.nbytes_ssd)
                quota_bytes += b
                total_ssd_bytes -= b

        to_delete = expired_ids + quota_ids
        if to_delete:
            ssd.evict_hack_ids(to_delete, delete_ssd=True)
            for hid in to_delete:
                if hasattr(registry, "evict_hack_id"):
                    registry.evict_hack_id(hid)

        return {
            "expired_ttl": len(expired_ids),
            "evicted_quota": len(quota_ids),
            "freed_bytes": expired_bytes + quota_bytes,
        }

    def sweep_once(self, *, now_ns: int | None = None) -> dict[str, Any]:
        """Run one synchronous two-tier HBM + SSD expiry & watermark sweep."""
        ts = int(time.time_ns() if now_ns is None else now_ns)
        hbm_res = self._sweep_hbm(ts)
        ssd_res = self._sweep_ssd(ts)
        with self._lock:
            self._stats["sweeps"] += 1
            self._stats["hbm_pages_expired_ttl"] += hbm_res["expired_ttl"]
            self._stats["hbm_pages_demoted_watermark"] += hbm_res["demoted_watermark"]
            self._stats["hbm_bytes_freed"] += hbm_res["freed_bytes"]
            self._stats["hbm_pinned_skipped"] += hbm_res["pinned_skipped"]
            self._stats["ssd_entries_expired_ttl"] += ssd_res["expired_ttl"]
            self._stats["ssd_entries_evicted_quota"] += ssd_res["evicted_quota"]
            self._stats["ssd_bytes_freed"] += ssd_res["freed_bytes"]
            self._stats["last_sweep_epoch_ns"] = ts
        return {"epoch_ns": ts, "hbm": hbm_res, "ssd": ssd_res}

    def start(self) -> None:
        """Start the background daemon GC thread (also cleans startup orphan `.tmp` files)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self.cleanup_orphan_tmp_files()
            self._stop_event.clear()

            def _loop() -> None:
                while not self._stop_event.wait(self.policy.sweep_interval_s):
                    try:
                        self.sweep_once()
                    except Exception:
                        pass

            self._thread = threading.Thread(target=_loop, daemon=True, name="rk-kv-gc-reaper")
            self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
        self._thread = None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": bool(self._thread is not None and self._thread.is_alive()),
                "policy": {
                    "hbm_idle_ttl_s": self.policy.hbm_idle_ttl_s,
                    "hbm_high_watermark": self.policy.hbm_high_watermark,
                    "hbm_low_watermark": self.policy.hbm_low_watermark,
                    "ssd_idle_ttl_s": self.policy.ssd_idle_ttl_s,
                    "ssd_quota_bytes": self.policy.ssd_quota_bytes,
                    "sweep_interval_s": self.policy.sweep_interval_s,
                },
                **dict(self._stats),
            }
