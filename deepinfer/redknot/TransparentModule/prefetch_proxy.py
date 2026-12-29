"""Transparent Loopback HackIDPrefetchProxy for unmodified third-party Agent CLIs.

Implements Section 2.1 of the RedKnot-MLA Technical Report:
  - Supports unmodified OpenAI clients (``Pi Agent``, ``OpenCode``, ``AutoGen``, ``ChatDev``)
    at ``/v1/chat/completions`` AND unmodified Anthropic clients (``Claude Code``)
    at ``/v1/messages`` (with protocol translation via ``eval_6agents/anthropic_openai_proxy.py``
    when available, plus built-in standalone JSON fallback).
  - ``extract_hack_ids`` splits message bodies on blank lines and hashes blocks >= 512 chars
    (falling back to the full message body if no sub-block qualifies) into deterministic
    ``hk_<kind4>_<sha256[:24]>`` keys tagged with the client framework name.
  - Tracks previously seen chunks in ``_seen_hack_ids`` under an internal lock:
      * First occurrence -> registers in HashMap & attaches ``X-RedKnot-Publish-Hack-Ids``
      * Recurring occurrence -> fires non-blocking SSD -> HBM prefetch
        (``POST /v1/redknot/hack/prefetch`` + local ``SSDHBMKVCacheManager``) and attaches
        ``X-RedKnot-Hack-Ids`` + ``X-RedKnot-Run-Id`` on the forwarded request!
"""
from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
import time
from typing import Any
import urllib.parse

from .hack_id_registry import make_hack_id
from .hack_kv_backend import RedKnotHackKVBackend, unique_preserve_order


def _flatten_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict):
                if blk.get("type") == "text" and isinstance(blk.get("text"), str):
                    parts.append(blk["text"])
                elif blk.get("type") == "tool_result":
                    parts.append(_flatten_message_text(blk.get("content", "")))
                elif isinstance(blk.get("content"), str):
                    parts.append(blk["content"])
        return "\n\n".join(p for p in parts if p)
    return ""


def extract_hack_ids(
    payload: dict[str, Any],
    *,
    run_id: str,
    framework_kind: str = "cli",
    model_id: str = "deepseek-v4.1-flash",
    min_block_chars: int = 512,
) -> list[tuple[str, str]]:
    """Split message bodies on blank lines and hash qualifying blocks (>=512 chars).

    Returns a deduplicated list of ``(hack_id, raw_block_text)`` pairs in appearance order.
    """
    raw_texts: list[str] = []
    # Anthropic top-level `system`
    sys_field = payload.get("system")
    if sys_field:
        flat_sys = _flatten_message_text(sys_field)
        if flat_sys:
            raw_texts.append(flat_sys)
    # OpenAI / Anthropic `messages[]`
    for msg in payload.get("messages") or ():
        if not isinstance(msg, dict):
            continue
        txt = _flatten_message_text(msg.get("content", ""))
        if txt:
            raw_texts.append(txt)

    seen_ids: set[str] = set()
    results: list[tuple[str, str]] = []
    for body in raw_texts:
        blocks = [b.strip() for b in body.split("\n\n") if len(b.strip()) >= min_block_chars]
        if not blocks and len(body.strip()) >= max(64, min_block_chars // 4):
            blocks = [body.strip()]
        for blk in blocks:
            hid = make_hack_id(blk, kind=framework_kind, run_id=run_id, model_id=model_id)
            if hid not in seen_ids:
                seen_ids.add(hid)
                results.append((hid, blk))
    return results


def _anthropic_to_openai_simple(payload: dict[str, Any], model_override: str, max_tokens_cap: int) -> dict[str, Any]:
    """Use eval_6agents full translator when available; otherwise clean standalone translator."""
    try:
        from eval_6agents.anthropic_openai_proxy import anthropic_to_openai_request  # type: ignore
        out = anthropic_to_openai_request(
            payload,
            model_override=model_override,
            max_tokens_cap=max_tokens_cap,
            stream=False,
        )
        out["stream"] = False
        return out
    except Exception:
        msgs: list[dict[str, Any]] = []
        if payload.get("system"):
            msgs.append({"role": "system", "content": _flatten_message_text(payload["system"])})
        for m in payload.get("messages") or ():
            msgs.append({"role": m.get("role", "user"), "content": _flatten_message_text(m.get("content", ""))})
        return {
            "model": model_override,
            "messages": msgs,
            "max_tokens": min(int(payload.get("max_tokens", 4096)), int(max_tokens_cap)),
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": False,
        }


def _anthropic_sse_from_message(msg: dict[str, Any]) -> bytes:
    """Wrap a non-streamed Anthropic message object into valid Anthropic SSE events."""
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"type": "message_start", "message": {**msg, "content": []}}),
    ]
    for idx, blk in enumerate(msg.get("content") or ()):
        if blk.get("type") == "text":
            events.append(("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": blk.get("text", "")}}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
        elif blk.get("type") == "tool_use":
            events.append(("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {**blk, "input": {}}}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": json.dumps(blk.get("input", {}), ensure_ascii=False)}}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
    events.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": msg.get("stop_reason", "end_turn"), "stop_sequence": None}, "usage": {"output_tokens": int((msg.get("usage") or {}).get("output_tokens", 0))}}))
    events.append(("message_stop", {"type": "message_stop"}))
    return "".join(f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for ev, data in events).encode("utf-8")


def _openai_to_anthropic_simple(oai_resp: dict[str, Any], orig_model: str) -> dict[str, Any]:
    try:
        from eval_6agents.anthropic_openai_proxy import openai_to_anthropic_response  # type: ignore
        return openai_to_anthropic_response(oai_resp, orig_model)
    except Exception:
        choice = (oai_resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = oai_resp.get("usage") or {}
        return {
            "id": f"msg_{oai_resp.get('id', 'rk')}",
            "type": "message",
            "role": "assistant",
            "model": orig_model,
            "content": [{"type": "text", "text": msg.get("content") or ""}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
            },
        }


class HackIDPrefetchProxy:
    """Loopback HTTP proxy adding automatic HackID chunking + SSD prefetch for unmodified CLIs."""

    def __init__(
        self,
        upstream_url: str = "http://127.0.0.1:18410/v1",
        *,
        run_id: str,
        framework_kind: str = "cli",
        model_name: str = "deepseek-v4.1-flash",
        min_block_chars: int = 512,
        max_tokens_cap: int = 16384,
        backend: RedKnotHackKVBackend | None = None,
        ssd_cache_dir: str = "/tmp/redknot_ssd_kv_cache",
    ) -> None:
        parsed = urllib.parse.urlsplit(upstream_url)
        self.up_host = parsed.hostname or "127.0.0.1"
        self.up_port = parsed.port or 18410
        self.run_id = str(run_id)
        self.framework_kind = str(framework_kind)
        self.model_name = str(model_name)
        self.min_block_chars = int(min_block_chars)
        self.max_tokens_cap = int(max_tokens_cap)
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
        self._lock = threading.Lock()
        self._seen_hack_ids: set[str] = set()
        self.records: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def classify_and_prefetch(self, payload: dict[str, Any]) -> tuple[list[str], list[str], dict[str, Any] | None]:
        """Extract chunk HackIDs, classify into (reuse_ids, publish_ids), and fire prefetch."""
        pairs = extract_hack_ids(
            payload,
            run_id=self.run_id,
            framework_kind=self.framework_kind,
            model_id=self.model_name,
            min_block_chars=self.min_block_chars,
        )
        reuse_ids: list[str] = []
        publish_ids: list[str] = []
        with self._lock:
            for hid, text in pairs:
                if hid in self._seen_hack_ids:
                    reuse_ids.append(hid)
                else:
                    self._seen_hack_ids.add(hid)
                    publish_ids.append(hid)
                    self.backend.register_artifact(
                        text,
                        kind=self.framework_kind,
                        run_id=self.run_id,
                        producer_role=f"proxy:{self.framework_kind}",
                    )
        prefetch_receipt = None
        if reuse_ids:
            prefetch_receipt = self.backend.prefetch_hack_ids(
                reuse_ids,
                run_id=self.run_id,
                notify_remote=True,
            )
        return unique_preserve_order(reuse_ids), unique_preserve_order(publish_ids), prefetch_receipt

    def start(self, host: str = "127.0.0.1", port: int = 0) -> int:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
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
                        {"object": "list", "data": [{"id": proxy.model_name, "object": "model", "owned_by": "redknot"}]},
                    )
                    return
                if path.endswith("/stats"):
                    self._send_json(200, proxy.stats())
                    return
                self._send_json(200, {"status": "ok", "run_id": proxy.run_id, "framework": proxy.framework_kind})

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                    return

                path = urllib.parse.urlsplit(self.path).path
                if path.endswith("/count_tokens"):
                    self._send_json(200, {"input_tokens": max(1, len(raw_body) // 4)})
                    return

                reuse_ids, publish_ids, prefetch_receipt = proxy.classify_and_prefetch(payload)
                is_anthropic = path.endswith("/messages")
                orig_model = str(payload.get("model") or proxy.model_name)
                if is_anthropic:
                    fwd_payload = _anthropic_to_openai_simple(payload, proxy.model_name, proxy.max_tokens_cap)
                else:
                    fwd_payload = dict(payload)
                    fwd_payload["model"] = proxy.model_name
                    fwd_payload["temperature"] = 0.0
                    fwd_payload["top_p"] = 1.0
                    if "max_tokens" in fwd_payload and isinstance(fwd_payload["max_tokens"], int):
                        fwd_payload["max_tokens"] = min(fwd_payload["max_tokens"], proxy.max_tokens_cap)

                fwd_headers = {
                    "Content-Type": "application/json",
                    "x-redknot-run-id": proxy.run_id,
                    "x-redknot-task": proxy.run_id,
                    "x-redknot-role": f"proxy:{proxy.framework_kind}",
                }
                if reuse_ids:
                    fwd_headers["x-redknot-hack-ids"] = ",".join(reuse_ids)
                if publish_ids:
                    fwd_headers["x-redknot-publish-hack-ids"] = ",".join(publish_ids)

                t0 = time.perf_counter()
                conn = http.client.HTTPConnection(proxy.up_host, proxy.up_port, timeout=1800)
                try:
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps(fwd_payload, ensure_ascii=False).encode("utf-8"),
                        headers=fwd_headers,
                    )
                    resp = conn.getresponse()
                    status = resp.status
                    resp_bytes = resp.read()
                finally:
                    conn.close()

                elapsed = time.perf_counter() - t0
                if status != 200:
                    self._send_json(status, {"error": {"message": resp_bytes.decode("utf-8", errors="ignore")[:800]}})
                    return

                if fwd_payload.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(resp_bytes)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(resp_bytes)
                    usage = {}
                else:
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
                            self.end_headers()
                            self.wfile.write(sse)
                        else:
                            self._send_json(200, anth_msg)
                    else:
                        self._send_json(200, oai_resp)

                with proxy._lock:
                    proxy.records.append(
                        {
                            "path": path,
                            "elapsed_s": round(elapsed, 4),
                            "reuse_hack_ids": reuse_ids,
                            "publish_hack_ids": publish_ids,
                            "prefetch_submitted": bool(prefetch_receipt),
                            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                            "deep_skipped_tokens": int((usage.get("prompt_tokens_details") or {}).get("redknot_deep_skipped_tokens", 0)),
                        }
                    )

        self._server = ThreadingHTTPServer((host, int(port)), Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name=f"rk-proxy-{self.framework_kind}")
        self._thread.start()
        return self.port

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "run_id": self.run_id,
                "framework_kind": self.framework_kind,
                "port": self.port,
                "seen_hack_ids": len(self._seen_hack_ids),
                "requests_forwarded": len(self.records),
                "requests_with_hack_reuse": sum(1 for r in self.records if r["reuse_hack_ids"]),
                "backend": self.backend.stats(),
            }

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._owns_backend:
            self.backend.close()
