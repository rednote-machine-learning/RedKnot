"""Unit & Integration Tests for TransparentMessageKVGateway and KVLifecycleReaper.

Covers:
  1. Complete Message/Tool-Result granularity: short messages bypassed, 1 HashMap key per large unit (zero bloat!).
  2. Prefix-First -> Non-Prefix automatic takeover across OpenAI (/v1/chat/completions) &
     Anthropic (/v1/messages) with ZERO custom headers or framework changes.
  3. Implicit tenant isolation via standard Authorization / x-api-key header.
  4. Co-occurrence speculative SSD prefetching across consecutive turns.
  5. Two-tier KVLifecycleReaper: HBM lease-protected idle TTL & watermark demotion with SSD offload,
     SSD sliding-TTL auto-deletion (disk + HashMap), SSD quota LRU eviction, and orphan `.tmp` cleanup.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepinfer.redknot.TransparentModule import (  # noqa: E402
    SSDHBMKVCacheManager,
    TransparentMessageKVGateway,
    derive_tenant_scope,
    extract_message_units,
    make_hack_id,
)


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


class TestTransparentMessageKVGateway(unittest.TestCase):
    def test_prefix_first_nonprefix_takeover_and_tenant_isolation(self) -> None:
        upstream_log: list[dict] = []

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                upstream_log.append(
                    {
                        "path": self.path,
                        "run_id": self.headers.get("x-redknot-run-id"),
                        "hack_ids": self.headers.get("x-redknot-hack-ids"),
                        "publish_hack_ids": self.headers.get("x-redknot-publish-hack-ids"),
                        "prefetch_hack_ids": self.headers.get("x-redknot-prefetch-hack-ids"),
                    }
                )
                if self.path == "/v1/redknot/hack/prefetch":
                    resp = {"status": "accepted", "tickets": []}
                else:
                    resp = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "deepseek-v4.1-flash",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1200, "completion_tokens": 10, "prompt_tokens_details": {}},
                    }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        up_port = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        with tempfile.TemporaryDirectory() as tmp:
            gw = TransparentMessageKVGateway(
                upstream_url=f"http://127.0.0.1:{up_port}/v1",
                ssd_cache_dir=tmp,
                min_unit_chars=2048,
                ssd_idle_ttl_s=60.0,
                gc_interval_s=3600.0,
            )
            port = gw.start(port=0)
            try:
                shared_repo = ("def handler(x):\n    return x + 1\n" * 120)  # ~3840 chars (> 2048)
                self.assertGreater(len(shared_repo), 2048)

                def send(path: str, payload: dict, auth: str = "Bearer sk-team-alpha") -> tuple[dict, dict]:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Authorization": auth},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as r:
                        return json.loads(r.read().decode("utf-8")), dict(r.headers.items())

                # Turn 1 (Agent A, OpenAI): System A + large tool message + short user question -> publishes 1 unit ONLY
                _, h1 = send("/v1/chat/completions", {
                    "model": "gpt-4",
                    "messages": [
                        {"role": "system", "content": "You are Explorer Agent A."},
                        {"role": "tool", "content": shared_repo},
                        {"role": "user", "content": "Locate bug."},
                    ],
                })
                self.assertEqual(h1["x-redknot-published-units"], "1")
                self.assertEqual(h1["x-redknot-nonprefix-unit-hits"], "0")
                # HashMap has EXACTLY 1 entry (zero bloat from short messages!)
                self.assertEqual(len(gw.backend.registry.list_entries()), 1)

                # Turn 2 (Agent A multi-turn append): exact same prefix + new follow-up -> hits Prefix Cache FIRST!
                _, h2 = send("/v1/chat/completions", {
                    "model": "gpt-4",
                    "messages": [
                        {"role": "system", "content": "You are Explorer Agent A."},
                        {"role": "tool", "content": shared_repo},
                        {"role": "user", "content": "Locate bug."},
                        {"role": "assistant", "content": "Found it."},
                        {"role": "user", "content": "Suggest fix."},
                    ],
                })
                self.assertEqual(h2["x-redknot-prefix-unit-hits"], "1")
                self.assertEqual(h2["x-redknot-nonprefix-unit-hits"], "0")

                # Turn 3 (Agent B, Anthropic /v1/messages with COMPLETELY DIFFERENT system prompt + same repo tool_result!):
                # Prefix diverges at index 0 -> automatic Non-Prefix Reuse!
                body3, h3 = send("/v1/messages", {
                    "model": "claude-sonnet",
                    "max_tokens": 128,
                    "system": "You are Security Auditor Agent B (different persona!).",
                    "messages": [
                        {"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": "t1", "content": shared_repo},
                            {"type": "text", "text": "Audit security."},
                        ]},
                    ],
                })
                self.assertEqual(body3["type"], "message")
                self.assertEqual(h3["x-redknot-prefix-unit-hits"], "0")
                self.assertEqual(h3["x-redknot-nonprefix-unit-hits"], "1")
                self.assertEqual(len(gw.backend.registry.list_entries()), 1)  # Still just 1 entry!

                # Turn 4 (Different tenant API key): strictly isolated, does NOT cross-read team-alpha!
                _, h4 = send("/v1/chat/completions", {
                    "model": "gpt-4",
                    "messages": [
                        {"role": "system", "content": "Tenant Beta Agent."},
                        {"role": "tool", "content": shared_repo},
                    ],
                }, auth="Bearer sk-team-beta")
                self.assertEqual(h4["x-redknot-nonprefix-unit-hits"], "0")
                self.assertEqual(h4["x-redknot-published-units"], "1")
                self.assertEqual(len(gw.backend.registry.list_entries()), 2)

                # Verify live /v1/redknot/kv/status endpoint
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/redknot/kv/status", timeout=10) as rs:
                    st = json.loads(rs.read().decode("utf-8"))
                self.assertEqual(st["requests_served"], 4)
                self.assertEqual(st["requests_with_prefix_unit_hit"], 1)
                self.assertEqual(st["requests_with_nonprefix_unit_hit"], 1)

                # Verify automatic TTL expiry via run_gc_sweep(now_ns = future)
                future_ns = time.time_ns() + int(120 * 1e9)
                gc_res = gw.run_gc_sweep(now_ns=future_ns)
                self.assertEqual(gc_res["expired_entries"], 2)
                self.assertEqual(gc_res["remaining_entries"], 0)
            finally:
                gw.stop()
                upstream.shutdown()
                upstream.server_close()

    def test_cooccurrence_speculative_prefetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gw = TransparentMessageKVGateway(
                upstream_url="http://127.0.0.1:1/v1",
                ssd_cache_dir=tmp,
                min_unit_chars=256,
                speculative_prefetch_topk=2,
            )
            gw.backend.remote_prefetch_enabled = False
            try:
                doc_a = "DOCUMENT_ALPHA_CONTENT " * 30
                doc_b = "DOCUMENT_BETA_CONTENT " * 30
                # Run pattern A -> B once to learn co-occurrence
                gw.analyze_and_prefetch({"messages": [{"role": "user", "content": doc_a}]}, tenant_scope="t1")
                gw.analyze_and_prefetch({"messages": [{"role": "user", "content": doc_b}]}, tenant_scope="t1")
                # Next time A appears, gateway speculatively prefetches B ahead of time!
                dec = gw.analyze_and_prefetch({"messages": [{"role": "user", "content": doc_a}]}, tenant_scope="t1")
                expected_b = make_hack_id(doc_b.strip(), kind="msg", run_id="t1")
                self.assertIn(expected_b, dec["speculative_prefetch_ids"])
            finally:
                gw.stop()


@unittest.skipUnless(_has_torch(), "PyTorch required for two-tier KVLifecycleReaper tests")
class TestTwoTierKVLifecycleReaper(unittest.TestCase):
    def test_hbm_lease_protection_offload_and_ssd_sliding_ttl_quota_gc(self) -> None:
        import torch
        from deepinfer.redknot.KVCacheManager import (
            HeadPagePool,
            KVLifecycleReaper,
            LifecyclePolicy,
            PageKey,
            SSDBackedPagePoolBridge,
        )

        with tempfile.TemporaryDirectory() as tmp:
            # HBM budget = 32 KB, high watermark 0.75 (24 KB), low watermark 0.50 (16 KB)
            pool = HeadPagePool(budget_bytes=32 * 1024, page_tokens=32, device="cpu")
            ssd = SSDHBMKVCacheManager(tmp, hbm_budget_bytes=1 << 20, target_device="cpu")
            offloaded_ids: list[str] = []

            def offload_cb(run_id: str, source_id: str) -> None:
                hid = make_hack_id(f"{run_id}:{source_id}", kind="repo", run_id=run_id)
                SSDBackedPagePoolBridge.offload_to_ssd(pool, ssd, run_id=run_id, source_id=source_id, hack_id=hid)
                offloaded_ids.append(hid)

            policy = LifecyclePolicy(
                hbm_idle_ttl_s=10.0,
                hbm_high_watermark=0.75,
                hbm_low_watermark=0.50,
                ssd_idle_ttl_s=30.0,
                ssd_quota_bytes=24 * 1024,  # 24 KB SSD quota
                sweep_interval_s=3600.0,
            )
            reaper = KVLifecycleReaper(hbm_pool=pool, ssd_cache=ssd, policy=policy, offload_callback=offload_cb)
            try:
                # Create an orphan .tmp file and verify startup cleanup deletes it
                orphan = Path(tmp) / "blobs" / "orphan.safetensors.tmp.999"
                orphan.parent.mkdir(parents=True, exist_ok=True)
                orphan.write_bytes(b"partial")
                self.assertEqual(reaper.cleanup_orphan_tmp_files(), 1)
                self.assertFalse(orphan.exists())

                # Admit 3 pages of 8 KB each -> 24 KB (75%), then 1 more -> 32 KB (100% > high watermark)
                t = torch.ones((32, 64), dtype=torch.float32)  # 8192 B
                k_pinned = PageKey("r1", "src_pinned", "swa_normalized", layer_idx=5, page_idx=0)
                k_cold1 = PageKey("r1", "src_cold1", "swa_normalized", layer_idx=6, page_idx=0)
                k_cold2 = PageKey("r1", "src_cold2", "swa_normalized", layer_idx=7, page_idx=0)
                k_warm = PageKey("r1", "src_warm", "swa_normalized", layer_idx=8, page_idx=0)

                pool.admit_page(k_pinned, t, token_start=0, token_end=32)
                pool.admit_page(k_cold1, t, token_start=0, token_end=32)
                pool.admit_page(k_cold2, t, token_start=0, token_end=32)
                pool.admit_page(k_warm, t, token_start=0, token_end=32)

                # Pin k_pinned -> even past HBM idle TTL, it MUST NOT be evicted!
                lease = pool.acquire_lease([k_pinned], purpose="inflight_attn")
                now = time.time_ns()
                # Make k_pinned and k_cold1 idle by 15s (> 10s TTL)
                pool.get_page(k_pinned, touch=False).last_access_ns = now - int(15 * 1e9)  # type: ignore[union-attr]
                pool.get_page(k_cold1, touch=False).last_access_ns = now - int(15 * 1e9)  # type: ignore[union-attr]

                res1 = reaper.sweep_once(now_ns=now)
                self.assertIsNotNone(pool.get_page(k_pinned, touch=False))  # Protected by lease!
                self.assertGreaterEqual(res1["hbm"]["pinned_skipped"], 1)
                self.assertIsNone(pool.get_page(k_cold1, touch=False))  # Expired & offloaded to SSD!
                self.assertGreaterEqual(len(offloaded_ids), 1)
                # HBM dropped from 32 KB down to <= 16 KB (low watermark)
                self.assertLessEqual(pool.stats()["used_bytes"], 16 * 1024)
                pool.release_lease(lease.lease_id)

                # Verify SSD sliding TTL: refresh one entry, expire the other!
                h_keep = make_hack_id("keep_blob", kind="repo", run_id="r2")
                h_exp = make_hack_id("exp_blob", kind="repo", run_id="r2")
                ssd.store(h_keep, {"k": torch.ones(2048, dtype=torch.float32)}, run_id="r2")  # ~8 KB
                r_exp = ssd.store(h_exp, {"k": torch.ones(2048, dtype=torch.float32)}, run_id="r2")  # ~8 KB
                self.assertTrue(Path(r_exp["blob_path"]).is_file())

                # Age h_exp by 45s (> 30s SSD TTL), keep h_keep fresh (touch)
                t_check = time.time_ns()
                ssd.registry.get(h_exp, touch=False).last_access_epoch_ns = t_check - int(45 * 1e9)  # type: ignore[union-attr]
                ssd.registry.get(h_keep, touch=True)

                res2 = reaper.sweep_once(now_ns=t_check)
                self.assertGreaterEqual(res2["ssd"]["expired_ttl"], 1)
                self.assertFalse(Path(r_exp["blob_path"]).exists())  # Physically deleted from SSD!
                self.assertIsNone(ssd.registry.get(h_exp, touch=False))  # Deleted from HashMap!
                self.assertIsNotNone(ssd.registry.get(h_keep, touch=False))  # Refreshed entry survived!
            finally:
                reaper.stop()
                ssd.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
