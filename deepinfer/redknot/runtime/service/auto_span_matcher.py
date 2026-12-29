"""Zero-intrusion cross-agent content-addressed span matcher for RedKnot DeepInfer.

Automatically indexes all completed requests' published deep-state donor bundles
using exact 32-token aligned anchors, discovers longest exact non-prefix token
matches across arbitrary prefixes/sessions/agents (sub-interval slice reuse),
and emits non-overlapping fresh-publish complement spans so every new text
enters the reusable deep-state pool without extra model forwards.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from threading import RLock
import time


try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _sha256_json(value) -> str:
    if _orjson is not None and isinstance(value, (list, tuple)):
        return hashlib.sha256(_orjson.dumps(value)).hexdigest()
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf8")
    ).hexdigest()


def _anchor_key(tokens: tuple[int, ...], pos: int, anchor_len: int) -> bytes:
    h = hashlib.blake2b(digest_size=12)
    h.update(memoryview(bytearray().join(
        t.to_bytes(4, "little", signed=False) for t in tokens[pos:pos + anchor_len]
    )))
    return h.digest()


def _fast_anchor_key(tokens: tuple[int, ...], pos: int, anchor_len: int) -> tuple[int, ...]:
    # Direct tuple key over 32 ints is ~10x faster than hashing bytes in CPython
    # and collision-free for exact equality.
    return tokens[pos:pos + anchor_len]


@dataclass
class DonorRecord:
    donor_id: int
    request_uid: str
    run_id: str
    mechanism_material_key: str
    material_version: str
    source_event_ref: str
    input_start: int
    input_end: int
    material_start: int
    material_end: int
    token_ids: tuple[int, ...]
    finished_epoch_ns: int
    anchors: list[tuple[tuple[int, ...], int]] = field(default_factory=list)


class AutoSpanMatcher:
    """Thread-safe exact token-level non-prefix span discovery & donor catalog."""

    def __init__(
        self,
        *,
        anchor_len: int = 32,
        anchor_stride: int = 32,
        retained_head_tokens: int = 0,
        retained_tail_tokens: int = 128,
        min_skip_tokens: int = 32,
        min_publish_tokens: int = 160,
        max_donors: int = 2048,
        max_bucket: int = 16,
        cross_run_reuse: bool = True,
    ):
        if anchor_len < 8 or anchor_stride < 1 or anchor_stride > anchor_len:
            raise ValueError("anchor_len >= 8 and 1 <= anchor_stride <= anchor_len required")
        self.anchor_len = int(anchor_len)
        self.anchor_stride = int(anchor_stride)
        self.retained_head_tokens = max(0, int(retained_head_tokens))
        self.retained_tail_tokens = int(retained_tail_tokens)
        self.min_skip_tokens = int(min_skip_tokens)
        self.min_reuse_tokens = self.retained_head_tokens + self.retained_tail_tokens + self.min_skip_tokens
        self.min_publish_tokens = int(min_publish_tokens)
        self.max_donors = int(max_donors)
        self.max_bucket = int(max_bucket)
        self.cross_run_reuse = bool(cross_run_reuse)

        self._lock = RLock()
        self._next_id = 1
        self._donors: dict[int, DonorRecord] = {}
        self._donor_order: list[int] = []
        self._index: dict[tuple[int, ...], list[tuple[int, int]]] = {}
        self._run_content_donors: dict[tuple[str, str], int] = {}
        self._subspan_sha_cache: dict[tuple[int, int, int], str] = {}

        # Cumulative observability counters
        self.stats = dict(
            requests_planned=0,
            requests_with_auto_reuse=0,
            total_prompt_tokens=0,
            total_prefix_tokens=0,
            total_auto_matched_tokens=0,
            total_auto_skippable_tokens=0,
            total_fresh_published_spans=0,
            total_fresh_published_tokens=0,
            active_donors=0,
            dedup_skipped_donors=0,
            released_runs=0,
        )

    def _remove_donor_locked(self, donor_id: int) -> DonorRecord | None:
        donor = self._donors.pop(donor_id, None)
        if donor is None:
            return None
        for key, _ in donor.anchors:
            bucket = self._index.get(key)
            if bucket is None:
                continue
            bucket[:] = [item for item in bucket if item[0] != donor_id]
            if not bucket:
                self._index.pop(key, None)
        content_key = (donor.run_id, donor.material_version)
        if self._run_content_donors.get(content_key) == donor_id:
            self._run_content_donors.pop(content_key, None)
        if self._subspan_sha_cache:
            for k in [k for k in self._subspan_sha_cache if k[0] == donor_id]:
                self._subspan_sha_cache.pop(k, None)
        return donor

    def _evict_oldest_donor_locked(self) -> None:
        if not self._donor_order:
            return
        oldest_id = self._donor_order.pop(0)
        self._remove_donor_locked(oldest_id)

    def release_run(self, run_id: str) -> dict:
        """Remove all donor records and anchor index entries belonging to ``run_id``."""
        target = str(run_id or "")
        removed = 0
        removed_tokens = 0
        with self._lock:
            keep_order: list[int] = []
            for did in self._donor_order:
                donor = self._donors.get(did)
                if donor is not None and donor.run_id == target:
                    self._remove_donor_locked(did)
                    removed += 1
                    removed_tokens += len(donor.token_ids)
                else:
                    keep_order.append(did)
            self._donor_order = keep_order
            self.stats["active_donors"] = len(self._donors)
            self.stats["released_runs"] += 1
            remaining = len(self._donors)
        return dict(
            run_id=target,
            removed_donors=removed,
            removed_tokens=removed_tokens,
            remaining_donors=remaining,
        )

    def commit(
        self,
        *,
        request_uid: str,
        run_id: str,
        input_ids: tuple[int, ...],
        documents: list[dict] | tuple[dict, ...],
        finished_epoch_ns: int,
    ) -> int:
        """Index all freshly published documents from a successfully finished request."""
        if not request_uid or not input_ids or not documents:
            return 0
        ids = tuple(input_ids)
        added = 0
        with self._lock:
            for doc in documents:
                # Only index documents that were published by THIS request
                # (either auto fresh_publish or explicit non-reuse donor docs).
                if doc.get("auto_kind") == "reuse":
                    continue
                a = int(doc["input_start"])
                z = int(doc["input_end"])
                ma = int(doc["material_start"])
                mz = int(doc["material_end"])
                n = z - a
                if n < self.min_publish_tokens or not (0 <= a < z <= len(ids)) or (mz - ma) != n:
                    continue
                mech = doc.get("mechanism_material_key")
                ver = doc.get("material_version")
                src_ev = doc.get("source_event_ref")
                if not (mech and ver and src_ev):
                    continue
                sub = ids[a:z]
                run_key = str(run_id or "")
                content_key = (run_key, str(ver))
                existing_id = self._run_content_donors.get(content_key)
                if existing_id is not None:
                    existing = self._donors.get(existing_id)
                    if existing is not None and existing.token_ids == sub:
                        self.stats["dedup_skipped_donors"] += 1
                        continue
                donor_id = self._next_id
                self._next_id += 1
                anchors: list[tuple[tuple[int, ...], int]] = []
                limit = n - self.anchor_len + 1
                for off in range(0, limit, self.anchor_stride):
                    key = _fast_anchor_key(sub, off, self.anchor_len)
                    bucket = self._index.setdefault(key, [])
                    bucket.append((donor_id, off))
                    if len(bucket) > self.max_bucket:
                        del bucket[:-self.max_bucket]
                    anchors.append((key, off))
                # Ensure tail anchor is also indexed so suffixes near end match
                if limit > 1 and (limit - 1) % self.anchor_stride != 0:
                    off = limit - 1
                    key = _fast_anchor_key(sub, off, self.anchor_len)
                    bucket = self._index.setdefault(key, [])
                    bucket.append((donor_id, off))
                    if len(bucket) > self.max_bucket:
                        del bucket[:-self.max_bucket]
                    anchors.append((key, off))
                record = DonorRecord(
                    donor_id=donor_id,
                    request_uid=request_uid,
                    run_id=run_key,
                    mechanism_material_key=mech,
                    material_version=ver,
                    source_event_ref=src_ev,
                    input_start=a,
                    input_end=z,
                    material_start=ma,
                    material_end=mz,
                    token_ids=sub,
                    finished_epoch_ns=int(finished_epoch_ns),
                    anchors=anchors,
                )
                self._donors[donor_id] = record
                self._donor_order.append(donor_id)
                self._run_content_donors[content_key] = donor_id
                while len(self._donor_order) > self.max_donors:
                    self._evict_oldest_donor_locked()
                added += 1
            self.stats["active_donors"] = len(self._donors)
        return added

    def _find_matches_in_gap_locked(
        self,
        ids: tuple[int, ...],
        gap_lo: int,
        gap_hi: int,
        *,
        request_uid: str,
        run_id: str,
        now_ns: int,
        effective_skip_limit: int,
    ) -> list[tuple[int, int, int, int, DonorRecord, int]]:
        """Return list of (tgt_lo, tgt_hi, src_lo, src_hi, donor, same_run)."""
        if gap_hi - gap_lo < self.min_reuse_tokens or not self._index:
            return []
        alen = self.anchor_len
        visited_diags: set[tuple[int, int]] = set()
        candidates: list[tuple[int, int, int, int, DonorRecord, int]] = []
        scan_end = gap_hi - alen + 1
        pos = gap_lo
        while pos < scan_end:
            key = _fast_anchor_key(ids, pos, alen)
            bucket = self._index.get(key)
            if not bucket:
                pos += 1
                continue
            best_jump_hi = -1
            # Prefer newest/same-run bucket entries first; cap repetitive-bucket scans.
            checked = 0
            for donor_id, src_off in reversed(bucket):
                diag = (donor_id, pos - src_off)
                if diag in visited_diags:
                    continue
                donor = self._donors.get(donor_id)
                if donor is None or donor.request_uid == request_uid:
                    continue
                if donor.finished_epoch_ns > now_ns:
                    continue
                same_run = 1 if donor.run_id == run_id else 0
                if not self.cross_run_reuse and not same_run:
                    continue
                visited_diags.add(diag)
                checked += 1
                # Expand left (coarse-to-fine C-speed tuple compare: 4096 -> 256 -> 1)
                src_tokens = donor.token_ids
                src_len = len(src_tokens)
                t_lo, s_lo = pos, src_off
                while t_lo - 4096 >= gap_lo and s_lo - 4096 >= 0 and ids[t_lo - 4096:t_lo] == src_tokens[s_lo - 4096:s_lo]:
                    t_lo -= 4096
                    s_lo -= 4096
                while t_lo - 256 >= gap_lo and s_lo - 256 >= 0 and ids[t_lo - 256:t_lo] == src_tokens[s_lo - 256:s_lo]:
                    t_lo -= 256
                    s_lo -= 256
                while t_lo > gap_lo and s_lo > 0 and ids[t_lo - 1] == src_tokens[s_lo - 1]:
                    t_lo -= 1
                    s_lo -= 1
                # Expand right (coarse-to-fine C-speed tuple compare: 4096 -> 256 -> 1)
                t_hi, s_hi = pos + alen, src_off + alen
                while t_hi + 4096 <= gap_hi and s_hi + 4096 <= src_len and ids[t_hi:t_hi + 4096] == src_tokens[s_hi:s_hi + 4096]:
                    t_hi += 4096
                    s_hi += 4096
                while t_hi + 256 <= gap_hi and s_hi + 256 <= src_len and ids[t_hi:t_hi + 256] == src_tokens[s_hi:s_hi + 256]:
                    t_hi += 256
                    s_hi += 256
                while t_hi < gap_hi and s_hi < src_len and ids[t_hi] == src_tokens[s_hi]:
                    t_hi += 1
                    s_hi += 1
                eff_head = self.retained_head_tokens if (t_lo > 0 or (donor.material_start + s_lo) > 0) else 0
                skippable = min(t_hi - self.retained_tail_tokens, effective_skip_limit) - (t_lo + eff_head)
                if (t_hi - t_lo) >= (eff_head + self.retained_tail_tokens + self.min_skip_tokens) and skippable >= self.min_skip_tokens:
                    candidates.append((t_lo, t_hi, s_lo, s_hi, donor, same_run))
                    if t_hi > best_jump_hi:
                        best_jump_hi = t_hi
                    # If this single match covers nearly the entire remaining gap or donor, stop probing duplicates.
                    if (t_hi - t_lo) >= min(gap_hi - gap_lo, src_len) - alen:
                        break
                if checked >= 8 and best_jump_hi > pos:
                    break
            if best_jump_hi > pos:
                pos = best_jump_hi
            else:
                pos += 1
        return candidates

    def plan_spans(
        self,
        *,
        request_uid: str,
        run_id: str,
        input_ids: tuple[int, ...],
        prefix_tokens: int,
        existing_docs: list[dict] | tuple[dict, ...],
        model_id: str,
        now_ns: int | None = None,
    ) -> tuple[list[dict], list[dict], dict]:
        """Discover non-prefix reuse spans + fresh-publish complement spans.

        Returns ``(reuse_docs, fresh_publish_docs, summary)``.
        """
        ids = tuple(input_ids)
        n = len(ids)
        now = time.time_ns() if now_ns is None else int(now_ns)
        run = str(run_id or "")
        search_lo = max(0, min(int(prefix_tokens), n))
        # Last token belongs to native sampler; retain tail for decode ring.
        search_hi = max(search_lo, n - 1)
        effective_skip_limit = max(search_lo, n - self.retained_tail_tokens)

        # Build occupied intervals: only explicit docs with a confirmed prior donor
        # reserve matching gaps; cold explicit docs remain eligible for cross-task
        # / cross-ordering auto-reuse, while still excluded from duplicate fresh publish.
        explicit_hit_occ: list[tuple[int, int]] = []
        explicit_all_occ: list[tuple[int, int]] = []
        for doc in existing_docs:
            a, z = int(doc["input_start"]), int(doc["input_end"])
            if z > search_lo and a < search_hi:
                clamped = (max(a, search_lo), min(z, search_hi))
                explicit_all_occ.append(clamped)
                if doc.get("prior_prefill_status") == "other_session_finished":
                    explicit_hit_occ.append(clamped)

        def _merge(intervals):
            out = []
            for a, z in sorted(intervals):
                if out and a <= out[-1][1]:
                    out[-1] = (out[-1][0], max(out[-1][1], z))
                else:
                    out.append((a, z))
            return out

        merged_hit_occ = _merge(explicit_hit_occ)
        merged_occ = _merge(explicit_all_occ)

        # Free gaps available for automatic matching.
        gaps: list[tuple[int, int]] = []
        cursor = search_lo
        for a, z in merged_hit_occ:
            if cursor < a:
                gaps.append((cursor, a))
            cursor = max(cursor, z)
        if cursor < search_hi:
            gaps.append((cursor, search_hi))

        chosen: list[tuple[int, int, int, int, DonorRecord]] = []
        with self._lock:
            all_candidates: list[tuple[int, int, int, int, DonorRecord, int]] = []
            for g_lo, g_hi in gaps:
                all_candidates.extend(
                    self._find_matches_in_gap_locked(
                        ids, g_lo, g_hi,
                        request_uid=request_uid, run_id=run,
                        now_ns=now, effective_skip_limit=effective_skip_limit,
                    )
                )

            # Greedy longest-match selection with residual trimming so adjacent
            # overlapping matches can still cover maximum non-prefix tokens.
            # Sort by (skippable_len DESC, total_len DESC, same_run DESC, donor_freshness DESC).
            def score(item):
                t_lo, t_hi, s_lo, _, donor, same_run = item
                eff_head = self.retained_head_tokens if (t_lo > 0 or (donor.material_start + s_lo) > 0) else 0
                skip = min(t_hi - self.retained_tail_tokens, effective_skip_limit) - (t_lo + eff_head)
                return (skip, t_hi - t_lo, same_run, donor.finished_epoch_ns)

            pool = sorted(all_candidates, key=score, reverse=True)
            occupied_auto: list[tuple[int, int]] = []

            def subtract_occupied(t_lo, t_hi, s_lo, s_hi):
                pieces = [(t_lo, t_hi, s_lo, s_hi)]
                for oa, oz in occupied_auto:
                    next_pieces = []
                    for a, b, sa, sb in pieces:
                        if b <= oa or a >= oz:
                            next_pieces.append((a, b, sa, sb))
                        else:
                            if a < oa:
                                next_pieces.append((a, oa, sa, sa + (oa - a)))
                            if b > oz:
                                next_pieces.append((oz, b, sa + (oz - a), sb))
                    pieces = next_pieces
                    if not pieces:
                        break
                return pieces

            while pool:
                t_lo, t_hi, s_lo, s_hi, donor, same_run = pool.pop(0)
                pieces = subtract_occupied(t_lo, t_hi, s_lo, s_hi)
                if not pieces:
                    continue
                # If trimmed into sub-pieces, pick the best valid piece and re-insert others.
                best_piece = None
                best_skip = -1
                for pa, pb, psa, psb in pieces:
                    eff_head = self.retained_head_tokens if (pa > 0 or (donor.material_start + psa) > 0) else 0
                    skip = min(pb - self.retained_tail_tokens, effective_skip_limit) - (pa + eff_head)
                    if (pb - pa) >= (eff_head + self.retained_tail_tokens + self.min_skip_tokens) and skip >= self.min_skip_tokens:
                        if skip > best_skip:
                            best_skip = skip
                            best_piece = (pa, pb, psa, psb)
                if best_piece is None:
                    continue
                pa, pb, psa, psb = best_piece
                # If trimmed shorter than original, check if another queued candidate beats it now.
                if (pa, pb) != (t_lo, t_hi) and pool:
                    cur_score = score((pa, pb, psa, psb, donor, same_run))
                    if score(pool[0]) > cur_score:
                        pool.append((pa, pb, psa, psb, donor, same_run))
                        pool.sort(key=score, reverse=True)
                        continue
                chosen.append((pa, pb, psa, psb, donor))
                occupied_auto.append((pa, pb))
                occupied_auto.sort()

        chosen.sort(key=lambda x: x[0])

        reuse_docs: list[dict] = []
        matched_tokens = 0
        skippable_tokens = 0
        for pa, pb, psa, psb, donor in chosen:
            if psa == 0 and psb == len(donor.token_ids):
                span_sha = donor.material_version
            else:
                skey = (donor.donor_id, psa, psb)
                span_sha = self._subspan_sha_cache.get(skey)
                if span_sha is None:
                    span_sha = _sha256_json(ids[pa:pb])
                    if len(self._subspan_sha_cache) > 1024:
                        self._subspan_sha_cache.clear()
                    self._subspan_sha_cache[skey] = span_sha
            mat_start = donor.material_start + psa
            mat_end = donor.material_start + psb
            matched_tokens += (pb - pa)
            eff_head = self.retained_head_tokens if (pa > 0 or mat_start > 0) else 0
            skippable_tokens += max(
                0, min(pb - self.retained_tail_tokens, effective_skip_limit) - (pa + eff_head)
            )
            reuse_docs.append(dict(
                material_id=donor.mechanism_material_key,
                mechanism_material_key=donor.mechanism_material_key,
                mechanism_identity=dict(kind="auto_cross_agent_span", donor_request_uid=donor.request_uid),
                material_version=donor.material_version,
                variant_id=span_sha,
                material_tokens=pb - pa,
                material_start=mat_start,
                material_end=mat_end,
                input_start=pa,
                input_end=pb,
                span_token_ids_sha256=span_sha,
                model_id=model_id,
                source_event_ref=f"auto-reuse:{request_uid}:{pa}-{pb}",
                binding_evidence_ref=f"auto-span-matcher:{donor.request_uid}:{mat_start}-{mat_end}",
                source_material_id=donor.mechanism_material_key,
                auto_kind="reuse",
                donor_request_uid=donor.request_uid,
            ))

        # Build fresh-publish complement spans over [search_lo, n) excluding ALL
        # reused spans (both explicit and auto) so newly computed tokens become
        # donor bundles in the exact same native forward pass.
        all_occ = sorted(merged_occ + [(pa, pb) for pa, pb, _, _, _ in chosen])
        comp_merged: list[tuple[int, int]] = []
        for a, z in all_occ:
            if comp_merged and a <= comp_merged[-1][1]:
                comp_merged[-1] = (comp_merged[-1][0], max(comp_merged[-1][1], z))
            else:
                comp_merged.append((a, z))

        fresh_docs: list[dict] = []
        fresh_tokens = 0
        cur = search_lo
        for a, z in comp_merged:
            if a - cur >= self.min_publish_tokens:
                fresh_docs.append(self._make_fresh_doc(request_uid, run, ids, cur, a, model_id))
                fresh_tokens += (a - cur)
            cur = max(cur, z)
        if n - cur >= self.min_publish_tokens:
            fresh_docs.append(self._make_fresh_doc(request_uid, run, ids, cur, n, model_id))
            fresh_tokens += (n - cur)

        with self._lock:
            self.stats["requests_planned"] += 1
            if matched_tokens > 0:
                self.stats["requests_with_auto_reuse"] += 1
            self.stats["total_prompt_tokens"] += n
            self.stats["total_prefix_tokens"] += int(prefix_tokens)
            self.stats["total_auto_matched_tokens"] += matched_tokens
            self.stats["total_auto_skippable_tokens"] += skippable_tokens
            self.stats["total_fresh_published_spans"] += len(fresh_docs)
            self.stats["total_fresh_published_tokens"] += fresh_tokens
            self.stats["active_donors"] = len(self._donors)

        summary = dict(
            prompt_tokens=n,
            prefix_tokens=int(prefix_tokens),
            auto_reuse_spans=len(reuse_docs),
            auto_matched_tokens=matched_tokens,
            auto_skippable_tokens=skippable_tokens,
            fresh_publish_spans=len(fresh_docs),
            fresh_publish_tokens=fresh_tokens,
            nonprefix_tokens=max(0, n - int(prefix_tokens)),
            effective_reuse_ratio=(
                round((int(prefix_tokens) + skippable_tokens) / n, 4) if n > 0 else 0.0
            ),
            raw_matched_reuse_ratio=(
                round((int(prefix_tokens) + matched_tokens) / n, 4) if n > 0 else 0.0
            ),
        )
        return reuse_docs, fresh_docs, summary

    @staticmethod
    def _make_fresh_doc(
        request_uid: str,
        run_id: str,
        ids: tuple[int, ...],
        lo: int,
        hi: int,
        model_id: str,
    ) -> dict:
        span_sha = _sha256_json(list(ids[lo:hi]))
        mech = f"auto:donor:{request_uid}:{lo}-{hi}"
        return dict(
            material_id=mech,
            mechanism_material_key=mech,
            mechanism_identity=dict(kind="auto_fresh_donor", run_id=run_id, request_uid=request_uid, span=[lo, hi]),
            material_version=span_sha,
            variant_id=span_sha,
            material_tokens=hi - lo,
            material_start=0,
            material_end=hi - lo,
            input_start=lo,
            input_end=hi,
            span_token_ids_sha256=span_sha,
            model_id=model_id,
            source_event_ref=f"auto-donor:{request_uid}:{lo}-{hi}",
            binding_evidence_ref=f"auto-fresh-complement:{request_uid}:{lo}-{hi}",
            source_material_id=mech,
            auto_kind="fresh_publish",
        )

    def snapshot_stats(self) -> dict:
        with self._lock:
            st = dict(self.stats)
            st["index_anchors"] = len(self._index)
            total = st["total_prompt_tokens"]
            st["overall_effective_reuse_ratio"] = (
                round((st["total_prefix_tokens"] + st["total_auto_skippable_tokens"]) / total, 4)
                if total > 0 else 0.0
            )
            st["overall_matched_reuse_ratio"] = (
                round((st["total_prefix_tokens"] + st["total_auto_matched_tokens"]) / total, 4)
                if total > 0 else 0.0
            )
            return st
