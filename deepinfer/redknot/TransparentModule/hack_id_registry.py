"""Content-addressed HackID generation and thread-safe HashMap registry.

Implements Section 2.1 of the RedKnot-MLA Technical Report:
  - Deterministic content-addressed key format: ``hk_<kind4>_<sha256[:24]>``
    computed over (schema_version, model_id, run_id, kind, raw_text).
  - Thread-safe HashMap (``HackIDRegistry``) indexing:
      * ``_entries[hack_id]``        -> ``HackEntry`` (metadata, SSD blob path, residency state)
      * ``_by_run[run_id]``          -> set of task-scoped ``hack_id``s for bulk reclamation
      * ``_by_content_key[(...)]``   -> O(1) deduplication lookup
  - Atomic JSON persistence (``hack_id_index.json``) for cross-restart SSD recovery.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

HACK_ID_SCHEMA_VERSION = "redknot-hack-kv-v1"
_KIND_SANITIZE_RE = re.compile(r"[^a-z0-9]+")


def normalize_kind4(kind: str) -> str:
    """Normalize an artifact kind or client framework tag into a 4-char namespace prefix."""
    cleaned = _KIND_SANITIZE_RE.sub("", str(kind or "artf").lower())
    if not cleaned:
        cleaned = "artf"
    return (cleaned + "xxxx")[:4]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def make_hack_id(
    text: str,
    *,
    kind: str = "file",
    run_id: str = "global",
    model_id: str = "deepseek-v4.1-flash",
    schema_version: str = HACK_ID_SCHEMA_VERSION,
) -> str:
    """Compute deterministic content-addressed HackID ``hk_<kind4>_<sha256[:24]>``.

    Explicit workflow adapters pass semantic artifact kinds (e.g., ``file``, ``repo``,
    ``docs``, ``diff``, ``crit``), whereas transparent HTTP proxies pass client framework
    tags (e.g., ``clau``, ``piag``, ``open``), cleanly isolating their namespaces.
    """
    kind4 = normalize_kind4(kind)
    payload = json.dumps(
        {
            "schema": str(schema_version),
            "model_id": str(model_id),
            "run_id": str(run_id),
            "kind": str(kind),
            "text_sha256": sha256_text(text),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return f"hk_{kind4}_{digest[:24]}"


@dataclass
class HackEntry:
    """One HashMap record tracking a shared workflow artifact and its SSD/HBM KV residency."""

    hack_id: str
    run_id: str
    kind: str
    model_id: str
    schema_version: str
    text_sha256: str
    char_len: int
    token_count: int = 0
    artifact_name: str = ""
    producer_step: str = ""
    producer_role: str = ""
    blob_path: str = ""
    nbytes_ssd: int = 0
    nbytes_hbm: int = 0
    # Lifecycle state: registered -> ssd_stored -> prefetching -> hbm_hot -> evicted
    residency_state: str = "registered"
    created_epoch_ns: int = field(default_factory=time.time_ns)
    last_access_epoch_ns: int = field(default_factory=time.time_ns)
    hit_count: int = 0
    prefetch_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HackEntry":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class HackIDRegistry:
    """Thread-safe content-addressed HashMap mapping HackIDs to SSD blobs and HBM states."""

    def __init__(
        self,
        index_dir: str | Path | None = None,
        *,
        default_model_id: str = "deepseek-v4.1-flash",
        schema_version: str = HACK_ID_SCHEMA_VERSION,
        persist: bool = True,
    ) -> None:
        self.default_model_id = str(default_model_id)
        self.schema_version = str(schema_version)
        self.index_dir = Path(index_dir).resolve() if index_dir is not None else None
        self.persist = bool(persist and self.index_dir is not None)
        self._lock = threading.RLock()
        self._entries: dict[str, HackEntry] = {}
        self._by_run: dict[str, set[str]] = {}
        self._by_name: dict[tuple[str, str], str] = {}  # (run_id, artifact_name) -> hack_id
        self._stats = {
            "registrations": 0,
            "dedup_hits": 0,
            "lookups": 0,
            "lookup_hits": 0,
            "evicted_entries": 0,
            "evicted_runs": 0,
        }
        if self.persist:
            assert self.index_dir is not None
            self.index_dir.mkdir(parents=True, exist_ok=True)
            self._load_index_unlocked()

    @property
    def index_path(self) -> Path | None:
        return (self.index_dir / "hack_id_index.json") if self.index_dir is not None else None

    def _load_index_unlocked(self) -> None:
        path = self.index_path
        if path is None or not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        for hid, rec in (raw.get("entries") or {}).items():
            try:
                entry = HackEntry.from_dict(rec)
            except Exception:
                continue
            # On cold restart, HBM residency resets to SSD residency if the blob exists.
            if entry.residency_state in ("hbm_hot", "prefetching"):
                entry.residency_state = "ssd_stored" if (entry.blob_path and Path(entry.blob_path).is_file()) else "registered"
                entry.nbytes_hbm = 0
            self._entries[hid] = entry
            self._by_run.setdefault(entry.run_id, set()).add(hid)
            if entry.artifact_name:
                self._by_name[(entry.run_id, entry.artifact_name)] = hid

    def save_index(self) -> None:
        """Atomically persist the HashMap index to ``hack_id_index.json``."""
        with self._lock:
            self._save_index_unlocked()

    def _save_index_unlocked(self) -> None:
        if not self.persist or self.index_path is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
        payload = {
            "schema": self.schema_version,
            "updated_epoch_ns": time.time_ns(),
            "entries": {hid: entry.to_dict() for hid, entry in self._entries.items()},
        }
        tmp = self.index_path.with_suffix(f".json.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.index_path)

    def register(
        self,
        text: str,
        *,
        kind: str = "file",
        run_id: str = "global",
        model_id: str | None = None,
        artifact_name: str = "",
        token_count: int = 0,
        producer_step: str = "",
        producer_role: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> HackEntry:
        """Hash an artifact and insert/deduplicate it in the O(1) HackID HashMap."""
        eff_model = str(model_id or self.default_model_id)
        hid = make_hack_id(
            text,
            kind=kind,
            run_id=run_id,
            model_id=eff_model,
            schema_version=self.schema_version,
        )
        now = time.time_ns()
        with self._lock:
            existing = self._entries.get(hid)
            if existing is not None:
                existing.last_access_epoch_ns = now
                if token_count > 0 and existing.token_count == 0:
                    existing.token_count = int(token_count)
                if artifact_name and not existing.artifact_name:
                    existing.artifact_name = artifact_name
                if artifact_name:
                    self._by_name[(run_id, artifact_name)] = hid
                if metadata:
                    existing.metadata.update(metadata)
                self._stats["dedup_hits"] += 1
                return existing

            est_tokens = int(token_count) if token_count > 0 else max(1, len(text) // 4)
            entry = HackEntry(
                hack_id=hid,
                run_id=str(run_id),
                kind=str(kind),
                model_id=eff_model,
                schema_version=self.schema_version,
                text_sha256=sha256_text(text),
                char_len=len(text),
                token_count=est_tokens,
                artifact_name=str(artifact_name),
                producer_step=str(producer_step),
                producer_role=str(producer_role),
                created_epoch_ns=now,
                last_access_epoch_ns=now,
                metadata=dict(metadata or {}),
            )
            self._entries[hid] = entry
            self._by_run.setdefault(entry.run_id, set()).add(hid)
            if artifact_name:
                self._by_name[(entry.run_id, artifact_name)] = hid
            self._stats["registrations"] += 1
            self._save_index_unlocked()
            return entry

    def get(self, hack_id: str, *, touch: bool = True) -> HackEntry | None:
        with self._lock:
            self._stats["lookups"] += 1
            entry = self._entries.get(hack_id)
            if entry is not None:
                self._stats["lookup_hits"] += 1
                if touch:
                    entry.last_access_epoch_ns = time.time_ns()
                    entry.hit_count += 1
            return entry

    def resolve_by_name(self, run_id: str, artifact_name: str) -> HackEntry | None:
        with self._lock:
            hid = self._by_name.get((str(run_id), str(artifact_name)))
            return self._entries.get(hid) if hid is not None else None

    def mark_ssd_stored(
        self,
        hack_id: str,
        blob_path: str | Path,
        nbytes_ssd: int,
        *,
        token_count: int | None = None,
        run_id: str = "global",
        kind: str = "kv",
    ) -> HackEntry:
        """Update HashMap entry when KV tensors have been atomically persisted to SSD."""
        now = time.time_ns()
        with self._lock:
            entry = self._entries.get(hack_id)
            if entry is None:
                entry = HackEntry(
                    hack_id=hack_id,
                    run_id=str(run_id),
                    kind=str(kind),
                    model_id=self.default_model_id,
                    schema_version=self.schema_version,
                    text_sha256="",
                    char_len=0,
                    token_count=int(token_count or 0),
                    created_epoch_ns=now,
                    last_access_epoch_ns=now,
                )
                self._entries[hack_id] = entry
                self._by_run.setdefault(entry.run_id, set()).add(hack_id)
            entry.blob_path = str(Path(blob_path).resolve())
            entry.nbytes_ssd = int(nbytes_ssd)
            if token_count is not None and token_count > 0:
                entry.token_count = int(token_count)
            if entry.residency_state != "hbm_hot":
                entry.residency_state = "ssd_stored"
            entry.last_access_epoch_ns = now
            self._save_index_unlocked()
            return entry

    def mark_residency(
        self,
        hack_id: str,
        state: str,
        *,
        nbytes_hbm: int | None = None,
        increment_prefetch: bool = False,
    ) -> HackEntry | None:
        with self._lock:
            entry = self._entries.get(hack_id)
            if entry is None:
                return None
            entry.residency_state = str(state)
            if nbytes_hbm is not None:
                entry.nbytes_hbm = int(nbytes_hbm)
            if increment_prefetch:
                entry.prefetch_count += 1
            entry.last_access_epoch_ns = time.time_ns()
            return entry

    def run_entries(self, run_id: str) -> list[HackEntry]:
        with self._lock:
            ids = sorted(self._by_run.get(str(run_id), ()))
            return [self._entries[hid] for hid in ids if hid in self._entries]

    def list_entries(self) -> list[HackEntry]:
        """Return a snapshot list of all currently indexed HackEntry records."""
        with self._lock:
            return list(self._entries.values())

    def evict_hack_id(self, hack_id: str) -> HackEntry | None:
        """Remove a single expired/evicted HackID from the HashMap and persist index."""
        with self._lock:
            entry = self._entries.pop(str(hack_id), None)
            if entry is None:
                return None
            entry.residency_state = "evicted"
            entry.nbytes_hbm = 0
            run_set = self._by_run.get(entry.run_id)
            if run_set is not None:
                run_set.discard(entry.hack_id)
                if not run_set:
                    self._by_run.pop(entry.run_id, None)
            if entry.artifact_name:
                self._by_name.pop((entry.run_id, entry.artifact_name), None)
            self._stats["evicted_entries"] += 1
            self._save_index_unlocked()
            return entry

    def evict_run(self, run_id: str) -> list[HackEntry]:
        """Remove all task-scoped HashMap entries for ``run_id`` and return removed entries."""
        target = str(run_id)
        with self._lock:
            ids = self._by_run.pop(target, set())
            removed: list[HackEntry] = []
            for hid in sorted(ids):
                entry = self._entries.pop(hid, None)
                if entry is not None:
                    entry.residency_state = "evicted"
                    entry.nbytes_hbm = 0
                    if entry.artifact_name:
                        self._by_name.pop((target, entry.artifact_name), None)
                    removed.append(entry)
            if removed:
                self._stats["evicted_entries"] += len(removed)
                self._stats["evicted_runs"] += 1
                self._save_index_unlocked()
            return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            by_state: dict[str, int] = {}
            total_ssd_bytes = 0
            total_hbm_bytes = 0
            for entry in self._entries.values():
                by_state[entry.residency_state] = by_state.get(entry.residency_state, 0) + 1
                total_ssd_bytes += entry.nbytes_ssd
                total_hbm_bytes += entry.nbytes_hbm
            return {
                "total_entries": len(self._entries),
                "active_runs": len(self._by_run),
                "by_residency_state": by_state,
                "total_ssd_bytes": total_ssd_bytes,
                "total_hbm_bytes": total_hbm_bytes,
                **dict(self._stats),
            }
