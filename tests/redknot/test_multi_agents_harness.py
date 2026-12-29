"""Comprehensive unit & integration tests for the RedKnot-MLA Multi-Agent Harness Layer.

Covers:
  1. Deterministic HackID generation & namespace isolation (adapter vs proxy).
  2. Thread-safe HackIDRegistry HashMap deduplication, run-scoped eviction, and cold-restart JSON persistence.
  3. SSDHBMKVCacheManager atomic .safetensors/.pt persistence, Eq. (3) byte-budgeted LRU eviction +
     oversized bypass, and Algorithm 1 coalesced async prefetch & consume.
  4. WorkflowDAG static compilation (topological order, critical path, Eq. (2) F_t = unique(R_t || L_t))
     across ALL 10 Technical Report multi-agent harnesses.
  5. End-to-end BaseAgentAdapter.run_workflow() with real SSD KV snapshots, lookahead prefetching,
     and cross-step HBM reuse verification.
  6. Transparent HackIDPrefetchProxy live loopback HTTP test for BOTH OpenAI (/v1/chat/completions)
     and Anthropic (/v1/messages, JSON + SSE streaming) protocols.
  7. Server-side /v1/redknot/hack/{register,prefetch,stats,evict} HTTP route verification.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request

# Ensure repo root is importable when executed directly
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.redknot_multiagent.harnesses import (  # noqa: E402
    HARNESS_REGISTRY,
    get_harness,
    list_harnesses,
)
from deepinfer.redknot.TransparentModule import (  # noqa: E402
    HackIDPrefetchProxy,
    HackIDRegistry,
    RedKnotHackKVBackend,
    SSDHBMKVCacheManager,
    extract_hack_ids,
    make_hack_id,
    tensor_dict_nbytes,
    unique_preserve_order,
)
from deepinfer.redknot.TransparentModule.base import AgentStepSpec, WorkflowDAG  # noqa: E402


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


class TestHackIDRegistry(unittest.TestCase):
    def test_deterministic_and_namespace_isolated(self) -> None:
        h1 = make_hack_id("shared repo text", kind="repo", run_id="r1")
        h2 = make_hack_id("shared repo text", kind="repo", run_id="r1")
        h_proxy = make_hack_id("shared repo text", kind="clau", run_id="r1")
        h_other_run = make_hack_id("shared repo text", kind="repo", run_id="r2")

        self.assertEqual(h1, h2)
        self.assertTrue(h1.startswith("hk_repo_"))
        self.assertEqual(len(h1), len("hk_repo_") + 24)
        self.assertTrue(h_proxy.startswith("hk_clau_"))
        self.assertNotEqual(h1, h_proxy)
        self.assertNotEqual(h1, h_other_run)

    def test_hashmap_dedup_persistence_and_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = HackIDRegistry(tmp, persist=True)
            e1 = reg.register("hello world" * 100, kind="docs", run_id="run-A", artifact_name="corpus")
            e2 = reg.register("hello world" * 100, kind="docs", run_id="run-A", artifact_name="corpus")
            self.assertEqual(e1.hack_id, e2.hack_id)
            self.assertEqual(reg.stats()["dedup_hits"], 1)
            self.assertEqual(reg.resolve_by_name("run-A", "corpus").hack_id, e1.hack_id)  # type: ignore[union-attr]

            # Cold-restart recovery from hack_id_index.json
            reg2 = HackIDRegistry(tmp, persist=True)
            recovered = reg2.get(e1.hack_id)
            self.assertIsNotNone(recovered)
            self.assertEqual(recovered.artifact_name, "corpus")  # type: ignore[union-attr]

            # Bulk run eviction
            evicted = reg2.evict_run("run-A")
            self.assertEqual(len(evicted), 1)
            self.assertIsNone(reg2.get(e1.hack_id))
            self.assertEqual(reg2.stats()["active_runs"], 0)


@unittest.skipUnless(_has_torch(), "PyTorch required for SSD tensor cache tests")
class TestSSDHBMKVCacheManager(unittest.TestCase):
    def test_atomic_store_eq3_lru_eviction_oversized_and_coalesced_prefetch(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            # Each tensor dict below is 4 * 256 * 4 bytes = 4096 bytes.
            # Set budget = 9000 bytes -> holds at most 2 entries; 3rd forces LRU eviction of oldest.
            mgr = SSDHBMKVCacheManager(tmp, hbm_budget_bytes=9000, target_device="cpu", max_workers=2)
            try:
                t1 = {"k": torch.arange(1024, dtype=torch.float32)}  # 4096 B
                t2 = {"k": torch.arange(1024, dtype=torch.float32) + 1.0}  # 4096 B
                t3 = {"k": torch.arange(1024, dtype=torch.float32) + 2.0}  # 4096 B
                t_big = {"k": torch.zeros(4096, dtype=torch.float32)}  # 16384 B > 9000 B

                h1 = make_hack_id("art1", kind="repo", run_id="r-ssd")
                h2 = make_hack_id("art2", kind="repo", run_id="r-ssd")
                h3 = make_hack_id("art3", kind="repo", run_id="r-ssd")
                h_big = make_hack_id("art_big", kind="repo", run_id="r-ssd")

                r1 = mgr.store(h1, t1, run_id="r-ssd")
                mgr.store(h2, t2, run_id="r-ssd")
                mgr.store(h3, t3, run_id="r-ssd")
                mgr.store(h_big, t_big, run_id="r-ssd")
                self.assertTrue(Path(r1["blob_path"]).is_file())

                # Async lookahead prefetch h1 & h2 (fits in 9000 B budget)
                tickets = mgr.prefetch_batch([h1, h2, h1])  # h1 deduped in batch
                self.assertEqual(len(tickets), 2)
                loaded1 = mgr.get_hbm(h1)
                loaded2 = mgr.get_hbm(h2)
                self.assertIsNotNone(loaded1)
                self.assertTrue(torch.equal(loaded1["k"], t1["k"]))  # type: ignore[index]
                self.assertTrue(torch.equal(loaded2["k"], t2["k"]))  # type: ignore[index]
                self.assertEqual(mgr.stats()["hot_entries"], 2)
                self.assertEqual(mgr.stats()["hot_bytes"], 8192)

                # Touch h1 so h2 becomes LRU, then load h3 -> h2 must be evicted (Eq. 3)
                _ = mgr.get_hbm(h1)
                loaded3 = mgr.get_hbm(h3)
                self.assertTrue(torch.equal(loaded3["k"], t3["k"]))  # type: ignore[index]
                self.assertEqual(mgr.stats()["hot_entries"], 2)
                self.assertEqual(mgr.stats()["lru_evictions"], 1)
                self.assertEqual(mgr.registry.get(h2, touch=False).residency_state, "ssd_stored")  # type: ignore[union-attr]

                # Oversized bypass: b(h_big) > B must still return tensor on demand without evicting hot set
                loaded_big = mgr.get_hbm(h_big)
                self.assertEqual(tensor_dict_nbytes(loaded_big), 16384)  # type: ignore[arg-type]
                self.assertEqual(mgr.stats()["oversized_bypasses"], 1)
                self.assertEqual(mgr.stats()["hot_entries"], 2)

                # Run eviction deletes SSD blobs
                ev = mgr.evict_run("r-ssd", delete_ssd=True)
                self.assertEqual(ev["evicted_hack_ids"], 4)
                self.assertEqual(ev["deleted_ssd_files"], 4)
                self.assertFalse(Path(r1["blob_path"]).exists())
            finally:
                mgr.close()


class TestAllTenHarnessesAndDAG(unittest.TestCase):
    EXPECTED_TEN = {
        "opencode",
        "claude_code",
        "pi_agent",
        "chatdev",
        "repoqa",
        "gpt_researcher",
        "autogen",
        "chateval",
        "society_of_mind",
        "camel",
    }

    def test_all_ten_harnesses_registered_and_compile_valid_dags(self) -> None:
        self.assertEqual(set(HARNESS_REGISTRY.keys()), self.EXPECTED_TEN)
        self.assertEqual(len(list_harnesses()), 10)

        with tempfile.TemporaryDirectory() as tmp:
            for name in sorted(self.EXPECTED_TEN):
                h = get_harness(name, ssd_cache_dir=str(Path(tmp) / name))
                try:
                    plan = h.plan_workflow()
                    self.assertGreaterEqual(plan["num_steps"], 3, f"{name} should have >=3 steps")
                    steps = plan["steps"]
                    # Step 0 must publish at least one shared artifact
                    self.assertTrue(len(steps[0]["publish_artifacts"]) >= 1, f"{name} step 0 must publish")
                    # Every downstream step (idx >= 1) must reuse at least one upstream artifact
                    for st in steps[1:]:
                        self.assertTrue(len(st["reuse_artifacts"]) >= 1, f"{name}:{st['step_id']} must reuse")
                    # Verify Eq. (2): lookahead_union == unique(reuse || prefetch_next)
                    for st in steps:
                        expected_f = unique_preserve_order(st["reuse_artifacts"] + st["prefetch_next_artifacts"])
                        self.assertEqual(st["lookahead_union"], expected_f)
                    # At least one critical-path step marked
                    self.assertTrue(any(st["critical_path"] for st in steps))
                    # Dry-run every harness end-to-end (exercises every prompt template & HashMap)
                    dry = h.run_workflow(h.sample_task(), dry_run=True, release_on_finish=False)
                    self.assertEqual(dry["num_steps"], plan["num_steps"])
                finally:
                    h.backend.close()

    def test_branching_dag_critical_path_gpt_researcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = get_harness("gpt_researcher", ssd_cache_dir=tmp)
            try:
                plan = h.plan_workflow()
                by_id = {s["step_id"]: s for s in plan["steps"]}
                # tech_analyst (cost 3.0) beats comp_analyst (cost 2.5) on critical path
                self.assertTrue(by_id["planner"]["critical_path"])
                self.assertTrue(by_id["tech_analyst"]["critical_path"])
                self.assertFalse(by_id["comp_analyst"]["critical_path"])
                self.assertTrue(by_id["synthesizer"]["critical_path"])
                self.assertTrue(by_id["editor"]["critical_path"])
                # Planner must prefetch web_corpus for downstream parallel analysts
                self.assertIn("web_corpus", by_id["planner"]["prefetch_next_artifacts"])
            finally:
                h.backend.close()

    def test_cycle_detection_in_dag(self) -> None:
        bad = [
            AgentStepSpec(step_id="a", role="A", system_prompt="s", depends_on=("b",)),
            AgentStepSpec(step_id="b", role="B", system_prompt="s", depends_on=("a",)),
        ]
        with self.assertRaises(ValueError):
            WorkflowDAG("bad", bad).topological_order()

    @unittest.skipUnless(_has_torch(), "PyTorch required for SSD workflow E2E test")
    def test_full_workflow_ssd_capture_prefetch_and_hbm_reuse(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            backend = RedKnotHackKVBackend(
                endpoint="http://127.0.0.1:1",  # unused under mock_executor
                ssd_cache_dir=tmp,
                remote_prefetch_enabled=False,
            )
            try:
                harness = get_harness("opencode", backend=backend)

                def fake_llm(step, messages, meta):
                    return {
                        "content": f"Output from {step.role} (reused={len(meta['reuse_hack_ids'])})",
                        "wall_s": 0.01,
                        "prompt_tokens": 500,
                        "completion_tokens": 64,
                        "prefix_tokens": 20,
                        "nonprefix_matched_tokens": 350 if meta["reuse_hack_ids"] else 0,
                        "deep_skipped_tokens": 320 if meta["reuse_hack_ids"] else 0,
                        "verified_reuse_ratio": 0.68 if meta["reuse_hack_ids"] else 0.04,
                    }

                def fake_kv_snapshot(hack_id, art):
                    return {"mla_c": torch.ones((4, 16), dtype=torch.float32) * float(len(art.name))}

                result = harness.run_workflow(
                    harness.sample_task(),
                    run_id="opencode-test-e2e",
                    mock_executor=fake_llm,
                    kv_snapshot_provider=fake_kv_snapshot,
                    release_on_finish=False,
                )
                self.assertEqual(result["num_steps"], 4)
                # Step 0 captures repo_context + exploration_notes to SSD
                self.assertEqual(len(result["steps"][0]["ssd_stored"]), 2)
                # Step 1 (builder) prefetches and consumes repo_context & exploration_notes from SSD -> HBM!
                self.assertEqual(len(result["steps"][1]["hbm_consumed_hack_ids"]), 2)
                # Step 2 (verifier) consumes repo_context & patch_diff
                self.assertEqual(len(result["steps"][2]["hbm_consumed_hack_ids"]), 2)
                # Step 3 (integrator) consumes repo_context, patch_diff & verification_log
                self.assertEqual(len(result["steps"][3]["hbm_consumed_hack_ids"]), 3)
                self.assertGreater(backend.stats()["stores"], 0)
                self.assertGreater(backend.stats()["hbm_hits"], 0)
            finally:
                backend.close()


class TestHackIDPrefetchProxy(unittest.TestCase):
    def test_openai_and_anthropic_proxy_chunk_tracking_and_header_injection(self) -> None:
        recorded_upstream: list[dict] = []

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded_upstream.append(
                    {
                        "path": self.path,
                        "run_id": self.headers.get("x-redknot-run-id"),
                        "hack_ids": self.headers.get("x-redknot-hack-ids"),
                        "publish_hack_ids": self.headers.get("x-redknot-publish-hack-ids"),
                        "body": body,
                    }
                )
                if self.path == "/v1/redknot/hack/prefetch":
                    resp = {"status": "accepted", "tickets": [{"hack_id": h, "status": "prefetching"} for h in body.get("hack_ids", [])]}
                else:
                    resp = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": body.get("model", "deepseek-v4.1-flash"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 400,
                            "completion_tokens": 8,
                            "prompt_tokens_details": {"redknot_deep_skipped_tokens": 300 if self.headers.get("x-redknot-hack-ids") else 0},
                        },
                    }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        up_port = upstream.server_address[1]
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()

        with tempfile.TemporaryDirectory() as tmp:
            proxy = HackIDPrefetchProxy(
                upstream_url=f"http://127.0.0.1:{up_port}/v1",
                run_id="proxy-test-001",
                framework_kind="clau",
                ssd_cache_dir=tmp,
            )
            port = proxy.start(port=0)
            try:
                big_shared_block = "SHARED_REPO_FILE_CONTENT " * 40  # > 512 chars
                self.assertEqual(len(extract_hack_ids({"messages": [{"role": "user", "content": big_shared_block}]}, run_id="proxy-test-001", framework_kind="clau")), 1)

                # Request 1 (Anthropic JSON): first touch -> X-RedKnot-Publish-Hack-Ids
                req1 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/messages",
                    data=json.dumps({
                        "model": "claude-sonnet",
                        "max_tokens": 128,
                        "system": "You are Explorer.",
                        "messages": [{"role": "user", "content": big_shared_block + "\n\nFind bug."}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req1, timeout=10) as r1:
                    body1 = json.loads(r1.read().decode("utf-8"))
                self.assertEqual(body1["type"], "message")

                # Request 2 (Anthropic SSE streaming with different system prompt + same shared block):
                # Must trigger /v1/redknot/hack/prefetch AND set X-RedKnot-Hack-Ids!
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/messages",
                    data=json.dumps({
                        "model": "claude-sonnet",
                        "max_tokens": 128,
                        "stream": True,
                        "system": "You are Reviewer.",
                        "messages": [{"role": "user", "content": big_shared_block + "\n\nReview patch."}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=10) as r2:
                    sse_text = r2.read().decode("utf-8")
                self.assertIn("event: message_start", sse_text)
                self.assertIn("event: message_stop", sse_text)

                # Request 3 (OpenAI /v1/chat/completions reusing same shared block)
                req3 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "deepseek-v4.1-flash",
                        "messages": [{"role": "user", "content": big_shared_block + "\n\nFinal test."}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req3, timeout=10) as r3:
                    body3 = json.loads(r3.read().decode("utf-8"))
                self.assertEqual(body3["choices"][0]["message"]["content"], "ok")

                # Verify upstream received prefetch call + X-RedKnot-Hack-Ids on turns 2 and 3
                prefetch_calls = [u for u in recorded_upstream if u["path"] == "/v1/redknot/hack/prefetch"]
                chat_calls = [u for u in recorded_upstream if u["path"] == "/v1/chat/completions"]
                self.assertEqual(len(prefetch_calls), 2)
                self.assertEqual(len(chat_calls), 3)
                self.assertIsNone(chat_calls[0]["hack_ids"])
                self.assertIsNotNone(chat_calls[0]["publish_hack_ids"])
                self.assertTrue(chat_calls[1]["hack_ids"].startswith("hk_clau_"))
                self.assertTrue(chat_calls[2]["hack_ids"].startswith("hk_clau_"))
                self.assertEqual(proxy.stats()["requests_with_hack_reuse"], 2)
            finally:
                proxy.stop()
                upstream.shutdown()
                upstream.server_close()


class TestServeHackKVEndpoints(unittest.TestCase):
    def test_serve_hack_routes_register_prefetch_stats_evict(self) -> None:
        from deepinfer.redknot.runtime.service.serve import Handler

        with tempfile.TemporaryDirectory() as tmp:
            reg = HackIDRegistry(tmp, persist=True)
            cache = SSDHBMKVCacheManager(tmp, registry=reg, target_device="cpu")
            events: list[dict] = []

            class MiniServer(ThreadingHTTPServer):
                def __init__(self):
                    self.hack_registry = reg
                    self.hack_ssd_cache = cache
                    self.directory = Path(tmp)
                    self.config = {"model_name": "deepseek-v4.1-flash", "model_id": "deepseek-v4.1-flash"}
                    super().__init__(("127.0.0.1", 0), Handler)

                def record(self, **fields):
                    events.append(fields)

            srv = MiniServer()
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                def post(path: str, payload: dict) -> dict:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as r:
                        return json.loads(r.read().decode("utf-8"))

                # 1. Register artifact
                reg_resp = post("/v1/redknot/hack/register", {
                    "text": "shared context body for serve.py route test",
                    "kind": "repo",
                    "run_id": "srv-run-1",
                    "artifact_name": "repo_snapshot",
                })
                self.assertEqual(reg_resp["status"], "registered")
                hid = reg_resp["entry"]["hack_id"]
                self.assertTrue(hid.startswith("hk_repo_"))

                # 2. Store real tensor if torch available, then prefetch via HTTP
                expected_status = "ssd_miss"
                if _has_torch():
                    import torch
                    cache.store(hid, {"kv": torch.ones((2, 8), dtype=torch.float32)}, run_id="srv-run-1")
                    expected_status = "prefetching"

                pf_resp = post("/v1/redknot/hack/prefetch", {
                    "run_id": "srv-run-1",
                    "hack_ids": [hid],
                    "critical_path": True,
                })
                self.assertEqual(pf_resp["status"], "accepted")
                self.assertEqual(pf_resp["tickets"][0]["status"], expected_status)
                self.assertTrue(any(e.get("event") == "hack_kv_prefetch" for e in events))

                # 3. Query stats via GET
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/redknot/hack/stats", timeout=10) as r:
                    st = json.loads(r.read().decode("utf-8"))
                self.assertTrue(st["enabled"])
                self.assertEqual(st["registry"]["total_entries"], 1)

                # 4. Evict run via POST
                ev_resp = post("/v1/redknot/hack/evict", {"run_id": "srv-run-1", "delete_ssd": True})
                self.assertEqual(ev_resp["status"], "evicted")
                self.assertEqual(ev_resp["evicted_hack_ids"], 1)
            finally:
                srv.shutdown()
                srv.server_close()
                cache.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
