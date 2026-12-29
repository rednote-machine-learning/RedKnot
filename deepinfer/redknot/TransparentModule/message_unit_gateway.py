"""Zero-Touch Transparent Message-Unit Non-Prefix KV Gateway (`TransparentMessageKVGateway`).

Framework-agnostic, user-transparent KV cache management implementing the unified
**Prefix-First + Complete Message/Tool-Result Granularity + Sliding-TTL Auto-Expiry** model:

  1. **Zero Client Changes**: Accepts standard OpenAI `/v1/chat/completions` and Anthropic
     `/v1/messages` (JSON + SSE) with ZERO custom headers or framework edits. Tenant isolation
     is derived automatically from `Authorization` / `x-api-key` (defaulting to `"default"`).
  2. **Complete Semantic Granularity (No Small-Chunk Bloat, No Accuracy Loss)**:
       * Never chops documents into tiny fragments!
       * Each complete `message`, `tool_result`, or multi-part `content_block` meeting the
         admission threshold (`min_unit_chars=2048` chars ~ 512 tokens) maps to ONE single
         content-addressed `HackID` (`hk_msg_*` / `hk_tool_*`).
       * Short messages (< `min_unit_chars`) bypass the HashMap completely (dense compute).
  3. **Prefix-First, Non-Prefix Automatic Takeover**:
       * Maintains a chained prefix hash `H_i = sha256(H_{i-1} || unit_i)` per tenant.
       * When the leading prefix matches (e.g., same agent multi-turn append), marks those
         units as exact Prefix Cache hits (0 boundary overhead, 0 accuracy loss).
       * The moment the prefix diverges (e.g., Agent B uses a distinct system prompt), every
         subsequent qualifying complete unit is looked up O(1) in `HackIDRegistry`:
           - Hit  -> refreshes sliding TTL, fires async SSD->HBM prefetch, attaches `X-RedKnot-Hack-Ids`
           - Miss -> registers in HashMap, attaches `X-RedKnot-Publish-Hack-Ids`
       * Also runs lightweight **co-occurrence speculative prefetch** across recent tenant units.
  4. **Automatic Sliding-TTL & Quota Expiry (Background GC)**:
       * Built-in periodic sweeper automatically deletes expired SSD blobs + HashMap records
         when idle beyond `ssd_idle_ttl_s` or exceeding `ssd_quota_bytes` (no `task_end` needed!).
       * Exposes `/v1/redknot/kv/status` and `/v1/redknot/kv/gc` for live observability.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
import urllib.parse

from .hack_id_registry import make_hack_id
from .hack_kv_backend import RedKnotHackKVBackend, unique_preserve_order
from .prefetch_proxy import (
    _anthropic_sse_from_message,
    _anthropic_to_openai_simple,
    _flatten_message_text,
    _openai_to_anthropic_simple,
)


@dataclass(frozen=True)
class MessageUnit:
    """One complete semantic message / tool_result / content block extracted from an HTTP request."""

    index: int
    role: str
    kind: str  # "sysm" | "tool" | "msg"
    text: str
    char_len: int


def derive_tenant_scope(headers: Any) -> str:
    """Derive implicit tenant/run isolation scope purely from standard auth headers (zero custom headers)."""
    explicit = headers.get("x-redknot-run-id") or headers.get("x-redknot-task")
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    auth = str(headers.get("authorization") or headers.get("x-api-key") or "").strip()
    if auth.lower().startswith("bearer "):
        auth = auth[7:].strip()
    if not auth or auth in ("EMPTY", "sk-redknot-local", "sk-local", "dummy"):
        return "tenant-default"
    digest = hashlib.sha256(auth.encode("utf-8")).hexdigest()[:16]
    return f"tenant-{digest}"


def extract_message_units(payload: dict[str, Any]) -> list[MessageUnit]:
    """Extract complete message / tool_result / content-block units without arbitrary text fragmentation."""
    units: list[MessageUnit] = []
    idx = 0

    # Anthropic top-level `system`
    sys_field = payload.get("system")
    if sys_field:
        txt = _flatten_message_text(sys_field).strip()
        if txt:
            units.append(MessageUnit(index=idx, role="system", kind="sysm", text=txt, char_len=len(txt)))
            idx += 1

    for msg in payload.get("messages") or ():
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").lower()
        content = msg.get("content")
        if isinstance(content, str):
            txt = content.strip()
            if txt:
                kind = "sysm" if role in ("system", "developer") else ("tool" if role == "tool" else "msg")
                units.append(MessageUnit(index=idx, role=role, kind=kind, text=txt, char_len=len(txt)))
                idx += 1
        elif isinstance(content, list):
            # Preserve each complete content block (`tool_result` or `text`) as an intact semantic unit
            for blk in content:
                if isinstance(blk, str):
                    txt = blk.strip()
                    if txt:
                        units.append(MessageUnit(index=idx, role=role, kind="msg", text=txt, char_len=len(txt)))
                        idx += 1
                elif isinstance(blk, dict):
                    btype = str(blk.get("type") or "text").lower()
                    if btype == "tool_result":
                        txt = _flatten_message_text(blk.get("content", "")).strip()
                        if txt:
                            units.append(MessageUnit(index=idx, role="tool", kind="tool", text=txt, char_len=len(txt)))
                            idx += 1
                    elif btype == "text":
                        txt = str(blk.get("text") or "").strip()
                        if txt:
                            kind = "sysm" if role == "system" else "msg"
                            units.append(MessageUnit(index=idx, role=role, kind=kind, text=txt, char_len=len(txt)))
                            idx += 1
    return units


class TransparentMessageKVGateway:
    """Universal Zero-Touch Gateway: Prefix-First + Complete Message-Unit Non-Prefix Reuse + Auto-Expiry GC."""

    def __init__(
        self,
        upstream_url: str = "http://127.0.0.1:18410/v1",
        *,
        model_name: str = "deepseek-v4.1-flash",
        ssd_cache_dir: str | Path = "/tmp/redknot_transparent_ssd_kv",
        min_unit_chars: int = 2048,  # ~512 tokens floor: prevents HashMap bloat & small-chunk accuracy drop
        ssd_idle_ttl_s: float = 1800.0,  # 30 min sliding TTL
        ssd_quota_bytes: int = 200 << 30,
        gc_interval_s: float = 30.0,
        max_tokens_cap: int = 16384,
        speculative_prefetch_topk: int = 2,
        backend: RedKnotHackKVBackend | None = None,
    ) -> None:
        parsed = urllib.parse.urlsplit(upstream_url)
        self.up_host = parsed.hostname or "127.0.0.1"
        self.up_port = parsed.port or 18410
        self.model_name = str(model_name)
        self.min_unit_chars = max(64, int(min_unit_chars))
        self.ssd_idle_ttl_s = max(0.0, float(ssd_idle_ttl_s))
        self.ssd_quota_bytes = max(1, int(ssd_quota_bytes))
        self.gc_interval_s = max(0.5, float(gc_interval_s))
        self.max_tokens_cap = int(max_tokens_cap)
        self.speculative_prefetch_topk = max(0, int(speculative_prefetch_topk))

        self._owns_backend = backend is None
        self.backend = (
            backend
            if backend is not None
            else RedKnotHackKVBackend(
                endpoint=upstream_url,
                model=model_name,
                ssd_cache_dir=ssd_cache_dir,
            )
        )
        self._lock = threading.RLock()
        # Prefix-chain hash set per tenant: (tenant_scope, chained_sha256) -> last_seen_ns
        self._prefix_chains: dict[tuple[str, str], int] = {}
        # Lightweight co-occurrence transitions: hack_id -> {next_hack_id: count}
        self._cooccurrence: dict[str, dict[str, int]] = {}
        self._last_tenant_units: dict[str, list[str]] = {}
        self.records: list[dict[str, Any]] = []
        self._gc_stats = {
            "sweeps": 0,
            "expired_ssd_entries": 0,
            "quota_evicted_entries": 0,
            "expired_prefix_chains": 0,
            "freed_ssd_bytes": 0,
            "speculative_prefetches": 0,
        }
        self._stop_gc = threading.Event()
        self._gc_thread: threading.Thread | None = None
        self._server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self.port: int = 0

    def analyze_and_prefetch(self, payload: dict[str, Any], *, tenant_scope: str) -> dict[str, Any]:
        """Classify complete message units into Prefix-Hit vs Non-Prefix Reuse vs First-Touch Publish."""
        units = extract_message_units(payload)
        now_ns = time.time_ns()

        prefix_hit_ids: list[str] = []
        nonprefix_reuse_ids: list[str] = []
        publish_ids: list[str] = []
        bypassed_short = 0

        # Step 1: Prefix-First check via chained message hashes
        chain_hash = f"ROOT:{tenant_scope}"
        prefix_intact = True

        with self._lock:
            for u in units:
                u_digest = hashlib.sha256(f"{u.role}:{u.kind}:{u.text}".encode("utf-8", errors="surrogatepass")).hexdigest()
                next_chain = hashlib.sha256(f"{chain_hash}|{u_digest}".encode("utf-8")).hexdigest()[:32]
                chain_key = (tenant_scope, next_chain)
                was_seen_prefix = chain_key in self._prefix_chains
                self._prefix_chains[chain_key] = now_ns
                chain_hash = next_chain

                if u.char_len < self.min_unit_chars:
                    bypassed_short += 1
                    if not was_seen_prefix:
                        prefix_intact = False
                    continue

                hid = make_hack_id(u.text, kind=u.kind, run_id=tenant_scope, model_id=self.model_name)
                if prefix_intact and was_seen_prefix:
                    # Exact prefix match: refresh sliding TTL in HashMap if tracked, ZERO non-prefix overhead!
                    self.backend.registry.get(hid, touch=True)
                    prefix_hit_ids.append(hid)
                    continue

                # Prefix has diverged -> Non-Prefix Complete Message-Unit O(1) HashMap lookup!
                prefix_intact = False
                existing = self.backend.registry.get(hid, touch=True)
                if existing is not None:
                    nonprefix_reuse_ids.append(hid)
                else:
                    self.backend.register_artifact(
                        u.text,
                        kind=u.kind,
                        run_id=tenant_scope,
                        producer_role=f"transparent:{u.role}",
                        metadata={"gateway": "transparent_message_unit", "role": u.role},
                    )
                    publish_ids.append(hid)

            # Update lightweight co-occurrence table for speculative SSD lookahead prefetch
            active_ids = unique_preserve_order(prefix_hit_ids + nonprefix_reuse_ids + publish_ids)
            prev_ids = self._last_tenant_units.get(tenant_scope, ())
            for p_hid in prev_ids:
                trans = self._cooccurrence.setdefault(p_hid, {})
                for cur_hid in active_ids:
                    if cur_hid != p_hid:
                        trans[cur_hid] = trans.get(cur_hid, 0) + 1
            if active_ids:
                self._last_tenant_units[tenant_scope] = active_ids

            # Predict top-K co-occurring chunks likely needed next turn
            spec_candidates: list[tuple[int, str]] = []
            for cur_hid in active_ids:
                for nxt_hid, cnt in self._cooccurrence.get(cur_hid, {}).items():
                    if nxt_hid not in active_ids and self.backend.registry.get(nxt_hid, touch=False) is not None:
                        spec_candidates.append((cnt, nxt_hid))
            spec_candidates.sort(key=lambda x: -x[0])
            spec_ids = unique_preserve_order([h for _, h in spec_candidates])[: self.speculative_prefetch_topk]
            if spec_ids:
                self._gc_stats["speculative_prefetches"] += len(spec_ids)

        reuse_ordered = unique_preserve_order(nonprefix_reuse_ids)
        pub_ordered = unique_preserve_order(publish_ids)
        prefetch_union = unique_preserve_order(reuse_ordered + spec_ids)

        prefetch_receipt = None
        if prefetch_union:
            prefetch_receipt = self.backend.prefetch_hack_ids(
                prefetch_union,
                run_id=tenant_scope,
                notify_remote=True,
                blocking_remote=False,
            )

        return {
            "tenant_scope": tenant_scope,
            "total_units": len(units),
            "bypassed_short_units": bypassed_short,
            "prefix_hit_ids": unique_preserve_order(prefix_hit_ids),
            "nonprefix_reuse_ids": reuse_ordered,
            "publish_ids": pub_ordered,
            "speculative_prefetch_ids": spec_ids,
            "prefetch_receipt": prefetch_receipt,
        }

    def run_gc_sweep(self, *, now_ns: int | None = None) -> dict[str, Any]:
        """Automatically delete expired SSD blobs, HashMap entries, and stale prefix chains."""
        ts = int(time.time_ns() if now_ns is None else now_ns)
        ttl_ns = int(self.ssd_idle_ttl_s * 1e9)
        reg = self.backend.registry
        ssd = self.backend.ssd_cache

        entries = reg.list_entries()
        expired_ids: list[str] = []
        expired_bytes = 0
        surviving = []
        for entry in entries:
            if ttl_ns > 0 and (ts - int(entry.last_access_epoch_ns)) >= ttl_ns:
                expired_ids.append(entry.hack_id)
                expired_bytes += int(entry.nbytes_ssd)
            else:
                surviving.append(entry)

        quota_ids: list[str] = []
        quota_bytes = 0
        total_bytes = sum(int(e.nbytes_ssd) for e in surviving)
        if total_bytes > self.ssd_quota_bytes:
            surviving.sort(key=lambda e: int(e.last_access_epoch_ns))
            for entry in surviving:
                if total_bytes <= self.ssd_quota_bytes:
                    break
                quota_ids.append(entry.hack_id)
                b = int(entry.nbytes_ssd)
                quota_bytes += b
                total_bytes -= b

        deleted_ids = expired_ids + quota_ids
        if deleted_ids:
            ssd.evict_hack_ids(deleted_ids, delete_ssd=True)
            for hid in deleted_ids:
                reg.evict_hack_id(hid)

        # Clean stale prefix chains and co-occurrence references
        expired_chains = 0
        with self._lock:
            if ttl_ns > 0:
                stale_chains = [ck for ck, seen_ns in self._prefix_chains.items() if (ts - seen_ns) >= ttl_ns]
                for ck in stale_chains:
                    self._prefix_chains.pop(ck, None)
                expired_chains = len(stale_chains)
            for hid in deleted_ids:
                self._cooccurrence.pop(hid, None)
            self._gc_stats["sweeps"] += 1
            self._gc_stats["expired_ssd_entries"] += len(expired_ids)
            self._gc_stats["quota_evicted_entries"] += len(quota_ids)
            self._gc_stats["expired_prefix_chains"] += expired_chains
            self._gc_stats["freed_ssd_bytes"] += expired_bytes + quota_bytes

        return {
            "epoch_ns": ts,
            "expired_entries": len(expired_ids),
            "quota_evicted_entries": len(quota_ids),
            "expired_prefix_chains": expired_chains,
            "freed_ssd_bytes": expired_bytes + quota_bytes,
            "remaining_entries": len(reg.list_entries()),
        }

    def start(self, host: str = "127.0.0.1", port: int = 0) -> int:
        gw = self

        # Start automatic background expiry GC daemon
        self._stop_gc.clear()

        def _gc_loop() -> None:
            while not gw._stop_gc.wait(gw.gc_interval_s):
                try:
                    gw.run_gc_sweep()
                except Exception:
                    pass

        self._gc_thread = threading.Thread(target=_gc_loop, daemon=True, name="rk-transparent-gc")
        self._gc_thread.start()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any], *, extra_headers: dict[str, str] | None = None) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                for k, v in (extra_headers or {}).items():
                    self.send_header(k, str(v))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self) -> None:
                path = urllib.parse.urlsplit(self.path).path
                if path.endswith("/models"):
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": gw.model_name, "object": "model", "owned_by": "redknot"}]},
                    )
                    return
                if path in ("/v1/redknot/kv/status", "/stats", "/health"):
                    self._send_json(200, gw.status())
                    return
                self._send_json(404, {"error": "Unknown route"})

            def _read_request_body(self) -> bytes:
                te = str(self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    buf = bytearray()
                    while True:
                        size_line = self.rfile.readline()
                        if not size_line:
                            break
                        size_str = size_line.split(b";", 1)[0].strip()
                        if not size_str:
                            continue
                        chunk_len = int(size_str, 16)
                        if chunk_len == 0:
                            # Drain trailing CRLF / optional trailers
                            while True:
                                trailer = self.rfile.readline()
                                if not trailer or trailer in (b"\r\n", b"\n"):
                                    break
                            break
                        buf.extend(self.rfile.read(chunk_len))
                        self.rfile.read(2)  # trailing CRLF
                    return bytes(buf) if buf else b"{}"
                clen = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(clen) if clen > 0 else b"{}"

            def do_POST(self) -> None:
                raw_body = self._read_request_body()
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                    return

                path = urllib.parse.urlsplit(self.path).path
                if path == "/v1/redknot/kv/gc":
                    self._send_json(200, gw.run_gc_sweep())
                    return
                if path.endswith("/count_tokens"):
                    self._send_json(200, {"input_tokens": max(1, len(raw_body) // 4)})
                    return

                t_req_start = time.perf_counter()
                tenant = derive_tenant_scope(self.headers)
                decision = gw.analyze_and_prefetch(payload, tenant_scope=tenant)
                is_anthropic = path.endswith("/messages")
                orig_model = str(payload.get("model") or gw.model_name)

                if is_anthropic:
                    fwd_payload = _anthropic_to_openai_simple(payload, gw.model_name, gw.max_tokens_cap)
                else:
                    fwd_payload = dict(payload)
                    fwd_payload["model"] = gw.model_name
                    # Normalize modern OpenAI SDK fields for frozen-config DeepSeek-V4.1-Flash serving
                    norm_msgs = []
                    for m in fwd_payload.get("messages") or ():
                        if not isinstance(m, dict):
                            continue
                        nm = dict(m)
                        if nm.get("role") == "developer":
                            nm["role"] = "system"
                        if isinstance(nm.get("content"), list):
                            nm["content"] = _flatten_message_text(nm["content"])
                        elif nm.get("content") is None:
                            nm["content"] = ""
                        norm_msgs.append(nm)
                    if norm_msgs:
                        fwd_payload["messages"] = norm_msgs
                    if fwd_payload.get("max_tokens") is not None:
                        try:
                            fwd_payload["max_tokens"] = min(int(fwd_payload["max_tokens"]), gw.max_tokens_cap)
                        except Exception:
                            fwd_payload["max_tokens"] = gw.max_tokens_cap
                    elif fwd_payload.get("max_completion_tokens") is not None:
                        try:
                            fwd_payload["max_tokens"] = min(int(fwd_payload.pop("max_completion_tokens")), gw.max_tokens_cap)
                        except Exception:
                            fwd_payload["max_tokens"] = gw.max_tokens_cap
                    else:
                        fwd_payload["max_tokens"] = gw.max_tokens_cap
                    for bad_k in ("store", "reasoning_effort", "stream_options", "parallel_tool_calls", "max_completion_tokens"):
                        fwd_payload.pop(bad_k, None)

                fwd_headers = {
                    "Content-Type": "application/json",
                    "x-redknot-run-id": tenant,
                    "x-redknot-task": tenant,
                    "x-redknot-role": "transparent_gateway",
                }
                if decision["nonprefix_reuse_ids"]:
                    fwd_headers["x-redknot-hack-ids"] = ",".join(decision["nonprefix_reuse_ids"])
                if decision["publish_ids"]:
                    fwd_headers["x-redknot-publish-hack-ids"] = ",".join(decision["publish_ids"])
                if decision["speculative_prefetch_ids"]:
                    fwd_headers["x-redknot-prefetch-hack-ids"] = ",".join(decision["speculative_prefetch_ids"])

                t0 = time.perf_counter()
                analyze_s = round(t0 - t_req_start, 6)
                conn = http.client.HTTPConnection(gw.up_host, gw.up_port, timeout=1800)
                try:
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps(fwd_payload, ensure_ascii=False).encode("utf-8"),
                        headers=fwd_headers,
                    )
                    resp = conn.getresponse()
                    status_code = resp.status
                    if status_code != 200:
                        err_bytes = resp.read()
                        self._send_json(status_code, {"error": {"message": err_bytes.decode("utf-8", errors="ignore")[:800]}})
                        return

                    extra_hdrs = {
                        "x-redknot-gateway-mode": "transparent_message_unit",
                        "x-redknot-gateway-analyze-ms": f"{analyze_s * 1000.0:.2f}",
                        "x-redknot-prefix-unit-hits": str(len(decision["prefix_hit_ids"])),
                        "x-redknot-nonprefix-unit-hits": str(len(decision["nonprefix_reuse_ids"])),
                        "x-redknot-published-units": str(len(decision["publish_ids"])),
                    }
                    if fwd_payload.get("stream"):
                        # True zero-buffering HTTP/1.1 chunked SSE pass-through (sub-ms TTFT overhead!)
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        for k, v in extra_hdrs.items():
                            self.send_header(k, v)
                        self.end_headers()
                        sse_tail = bytearray()
                        first_chunk_t = None
                        while True:
                            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                            if not chunk:
                                break
                            if first_chunk_t is None:
                                first_chunk_t = time.perf_counter()
                            try:
                                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                break
                            sse_tail.extend(chunk)
                            if len(sse_tail) > 16384:
                                del sse_tail[:-8192]
                        try:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        usage = {}
                        for line in sse_tail.decode("utf-8", errors="ignore").splitlines():
                            if line.startswith("data: ") and '"usage"' in line:
                                try:
                                    ev = json.loads(line[6:])
                                    if isinstance(ev.get("usage"), dict):
                                        usage = ev["usage"]
                                except Exception:
                                    pass
                        ttft_s = round((first_chunk_t - t0), 4) if first_chunk_t is not None else round(time.perf_counter() - t0, 4)
                    else:
                        resp_bytes = resp.read()
                        ttft_s = round(time.perf_counter() - t0, 4)
                        oai_resp = json.loads(resp_bytes.decode("utf-8"))
                        usage = oai_resp.get("usage") or {}
                        if is_anthropic:
                            anth_msg = _openai_to_anthropic_simple(oai_resp, orig_model)
                            if payload.get("stream"):
                                sse = _anthropic_sse_from_message(anth_msg)
                                self.send_response(200)
                                self.send_header("Content-Type", "text/event-stream")
                                self.send_header("Content-Length", str(len(sse)))
                                self.send_header("Connection", "close")
                                for k, v in extra_hdrs.items():
                                    self.send_header(k, v)
                                self.end_headers()
                                self.wfile.write(sse)
                            else:
                                self._send_json(200, anth_msg, extra_headers=extra_hdrs)
                        else:
                            self._send_json(200, oai_resp, extra_headers=extra_hdrs)
                finally:
                    conn.close()

                elapsed = time.perf_counter() - t0

                det = usage.get("prompt_tokens_details") or {}
                with gw._lock:
                    gw.records.append(
                        {
                            "tenant": tenant,
                            "path": path,
                            "analyze_ms": round(analyze_s * 1000.0, 3),
                            "ttft_s": ttft_s,
                            "elapsed_s": round(elapsed, 4),
                            "prefix_unit_hits": len(decision["prefix_hit_ids"]),
                            "nonprefix_unit_hits": len(decision["nonprefix_reuse_ids"]),
                            "published_units": len(decision["publish_ids"]),
                            "bypassed_short_units": decision["bypassed_short_units"],
                            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                            "prefix_tokens": int(det.get("redknot_prefix_tokens", 0)),
                            "nonprefix_matched_tokens": int(det.get("redknot_nonprefix_matched_tokens", 0)),
                            "deep_skipped_tokens": int(det.get("redknot_deep_skipped_tokens", 0)),
                        }
                    )

        self._server = ThreadingHTTPServer((host, int(port)), Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._http_thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="rk-transparent-gw")
        self._http_thread.start()
        return self.port

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": "transparent_message_unit_gateway",
                "port": self.port,
                "min_unit_chars": self.min_unit_chars,
                "ssd_idle_ttl_s": self.ssd_idle_ttl_s,
                "ssd_quota_bytes": self.ssd_quota_bytes,
                "requests_served": len(self.records),
                "requests_with_prefix_unit_hit": sum(1 for r in self.records if r["prefix_unit_hits"] > 0),
                "requests_with_nonprefix_unit_hit": sum(1 for r in self.records if r["nonprefix_unit_hits"] > 0),
                "tracked_prefix_chains": len(self._prefix_chains),
                "gc": dict(self._gc_stats),
                "backend": self.backend.stats(),
            }

    def stop(self) -> None:
        self._stop_gc.set()
        if self._gc_thread is not None and self._gc_thread.is_alive():
            self._gc_thread.join(timeout=3.0)
        self._gc_thread = None
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._owns_backend:
            self.backend.close()
