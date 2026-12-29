"""RedKnot Hack-KV Backend bridging Agent Harnesses, SSD Cache, and DeepInfer HTTP API.

Coordinates:
  1. HackID HashMap registration (``HackIDRegistry``)
  2. Atomic SSD KV persistence & async HBM prefetch (``SSDHBMKVCacheManager``)
  3. Remote RedKnot/DeepInfer HTTP control-plane calls:
       - ``POST /v1/redknot/hack/prefetch``  (async SSD->HBM preload ticket)
       - ``POST /v1/chat/completions``       (annotated with X-RedKnot-Run-Id / Hack-Ids / Critical-Path)
       - ``POST /v1/redknot/tasks/release``  (deterministic task HBM + SSD reclamation)
"""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from .hack_id_registry import HackEntry, HackIDRegistry
from .ssd_kv_cache import PrefetchTicket, SSDHBMKVCacheManager


def unique_preserve_order(items: list[str] | tuple[str, ...]) -> list[str]:
    """Return deduplicated list preserving first-occurrence order (Eq. 2)."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


class RedKnotHackKVBackend:
    """Unified Hack-KV + HashMap + SSD-Prefetch backend for local and remote serving."""

    def __init__(
        self,
        *,
        endpoint: str = "http://127.0.0.1:18410/v1",
        model: str = "deepseek-v4.1-flash",
        ssd_cache_dir: str | Path = "/tmp/redknot_ssd_kv_cache",
        hbm_budget_bytes: int = 2 << 30,
        target_device: str = "cpu",
        remote_prefetch_enabled: bool = True,
        http_timeout_s: float = 600.0,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.base_url = self.endpoint[:-3] if self.endpoint.endswith("/v1") else self.endpoint
        self.model = str(model)
        self.remote_prefetch_enabled = bool(remote_prefetch_enabled)
        self.http_timeout_s = float(http_timeout_s)
        self.registry = HackIDRegistry(ssd_cache_dir, default_model_id=self.model, persist=True)
        self.ssd_cache = SSDHBMKVCacheManager(
            ssd_cache_dir,
            registry=self.registry,
            hbm_budget_bytes=hbm_budget_bytes,
            target_device=target_device,
        )
        self._remote_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="rk-remote-prefetch",
        )

    def register_artifact(
        self,
        text: str,
        *,
        kind: str = "file",
        run_id: str = "global",
        artifact_name: str = "",
        token_count: int = 0,
        producer_step: str = "",
        producer_role: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> HackEntry:
        return self.registry.register(
            text,
            kind=kind,
            run_id=run_id,
            model_id=self.model,
            artifact_name=artifact_name,
            token_count=token_count,
            producer_step=producer_step,
            producer_role=producer_role,
            metadata=metadata,
        )

    def store_hack_kv(
        self,
        hack_id: str,
        tensor_dict: dict[str, Any],
        *,
        run_id: str = "global",
        kind: str = "kv",
        token_count: int = 0,
        admit_hot: bool = False,
    ) -> dict[str, Any]:
        return self.ssd_cache.store(
            hack_id,
            tensor_dict,
            run_id=run_id,
            kind=kind,
            token_count=token_count,
            admit_hot=admit_hot,
        )

    def resolve_hack_kv(self, hack_id: str, *, timeout_s: float = 30.0) -> dict[str, Any] | None:
        return self.ssd_cache.get_hbm(hack_id, timeout_s=timeout_s)

    def _http_post_json(self, path: str, payload: dict[str, Any], *, headers: dict[str, str] | None = None, timeout_s: float | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s or self.http_timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def prefetch_hack_ids(
        self,
        hack_ids: list[str] | tuple[str, ...],
        *,
        run_id: str = "global",
        critical_path: bool = False,
        notify_remote: bool | None = None,
        blocking_remote: bool = True,
    ) -> dict[str, Any]:
        """Trigger local SSD->HBM prefetch AND optional remote server prefetch (sync or async)."""
        ordered = unique_preserve_order(list(hack_ids))
        local_tickets: list[PrefetchTicket] = self.ssd_cache.prefetch_batch(ordered)
        remote_resp = None
        do_remote = self.remote_prefetch_enabled if notify_remote is None else bool(notify_remote)
        if do_remote and ordered:
            def _fire_remote() -> dict[str, Any]:
                try:
                    return self._http_post_json(
                        "/v1/redknot/hack/prefetch",
                        {
                            "run_id": run_id,
                            "hack_ids": ordered,
                            "critical_path": bool(critical_path),
                        },
                        headers={"x-redknot-run-id": run_id},
                        timeout_s=5.0,
                    )
                except Exception as exc:
                    return {"status": "remote_unavailable", "detail": type(exc).__name__}

            if blocking_remote:
                remote_resp = _fire_remote()
            else:
                try:
                    self._remote_pool.submit(_fire_remote)
                    remote_resp = {"status": "async_dispatched", "hack_ids": len(ordered)}
                except Exception as exc:
                    remote_resp = {"status": "async_dispatch_failed", "detail": type(exc).__name__}
        return {
            "run_id": run_id,
            "requested_hack_ids": ordered,
            "local_tickets": [t.to_dict() for t in local_tickets],
            "remote": remote_resp,
        }

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        run_id: str,
        session_id: str = "",
        role: str = "",
        reuse_hack_ids: list[str] | tuple[str, ...] = (),
        publish_hack_ids: list[str] | tuple[str, ...] = (),
        prefetch_hack_ids: list[str] | tuple[str, ...] = (),
        critical_path: bool = False,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Dispatch an annotated OpenAI chat completion request to DeepInfer + RedKnot-MLA."""
        headers: dict[str, str] = {
            "x-redknot-run-id": str(run_id),
            "x-redknot-task": str(run_id),
        }
        if session_id:
            headers["x-redknot-session"] = str(session_id)
        if role:
            headers["x-redknot-role"] = str(role)
        if reuse_hack_ids:
            headers["x-redknot-hack-ids"] = ",".join(unique_preserve_order(list(reuse_hack_ids)))
        if publish_hack_ids:
            headers["x-redknot-publish-hack-ids"] = ",".join(unique_preserve_order(list(publish_hack_ids)))
        if prefetch_hack_ids:
            headers["x-redknot-prefetch-hack-ids"] = ",".join(unique_preserve_order(list(prefetch_hack_ids)))
        if critical_path:
            headers["x-redknot-critical-path"] = "true"
        if extra_headers:
            headers.update(extra_headers)

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": False,
        }
        t0 = time.perf_counter()
        resp = self._http_post_json("/v1/chat/completions", payload, headers=headers)
        wall_s = time.perf_counter() - t0
        usage = resp.get("usage") or {}
        det = usage.get("prompt_tokens_details") or {}
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return {
            "content": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning_content") or "",
            "finish_reason": choice.get("finish_reason"),
            "wall_s": round(wall_s, 4),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "prefix_tokens": int(det.get("redknot_prefix_tokens", 0)),
            "nonprefix_matched_tokens": int(det.get("redknot_nonprefix_matched_tokens", 0)),
            "deep_skipped_tokens": int(det.get("redknot_deep_skipped_tokens", 0)),
            "verified_reuse_ratio": float(det.get("redknot_verified_reuse_ratio", 0.0)),
            "raw_response": resp,
        }

    def release_task(self, run_id: str, *, reason: str = "workflow_complete", delete_ssd: bool = False) -> dict[str, Any]:
        """Release remote server HBM task KV and optionally reclaim local SSD/HashMap entries."""
        local_ev = self.ssd_cache.evict_run(run_id, delete_ssd=delete_ssd) if delete_ssd else {"skipped_local_ssd": True}
        remote_ev = None
        if self.remote_prefetch_enabled:
            try:
                remote_ev = self._http_post_json(
                    "/v1/redknot/tasks/release",
                    {"run_id": run_id, "reason": reason},
                    timeout_s=60.0,
                )
            except Exception as exc:
                remote_ev = {"status": "remote_release_failed", "error": repr(exc)}
        return {"run_id": run_id, "local": local_ev, "remote": remote_ev}

    def stats(self) -> dict[str, Any]:
        return self.ssd_cache.stats()

    def close(self) -> None:
        self._remote_pool.shutdown(wait=False, cancel_futures=True)
        self.ssd_cache.close()
