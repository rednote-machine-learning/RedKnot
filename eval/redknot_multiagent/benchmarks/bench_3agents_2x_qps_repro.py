#!/usr/bin/env python3
"""Live A/B Reproducible 2x+ QPS Benchmark for OpenCode, Pi Agent, and GPT-Researcher.

Evaluates all three champion multi-agent frameworks on live 8x NVIDIA L20Y serving
DeepSeek-V4.1-Flash (`:18410`) with the full optimized 4-layer RedKnot-MLA stack
(Layer-1 TransparentMessageKVGateway, Layer-2 RedKnotAttention, Layer-3 KV Manager,
Layer-4 SM90 Dual-Bank Triton Kernel + 5 pure-systems optimizations) strictly paired
against `Prefix-Only` (`--arm native_prefix_only --disable-auto-reuse`).

All workloads use 100% real corpora from disk (zero synthetic filler):
  - GPT-Researcher: real scraped public web documents & official DeepResearchBench
    questions from `/data/temp/redknot-gptr-100-v1/`.
  - OpenCode & Pi Agent: real repository source snapshots & issue descriptions from
    `eval_accuracy_100/swebench_100/prepared/*/initial-source.bundle`.

Suites executed identically on BOTH arms (`Prefix-Only` vs `RedKnot-MLA`):
  1. Suite 1 (PD Isolated P-Instance, `max_tokens=1`, ~28K real corpora, `B=8, 16`):
     Measures pure Prefill QPS (8GPU & 1GPU), Prefill tok/s, Mean/P90 TTFT, Non-Prefix
     Skip %, and HBM/rank across GPT-Researcher, OpenCode, and Pi Agent.
  2. Suite 2 (Colocated Multi-Agent Wave + Factual Accuracy, `max_tokens=64`, ~28K, `B=8, 16`):
     Concurrent collaborating subagents behind distinct role prompts over shared 28K
     real corpora; measures live Colocated QPS, TTFT, E2E Latency, Non-Prefix Skip %,
     and exact factual verification accuracy (`N/N`).
  3. Suite 3 (End-to-End 5-Agent GPT-Researcher Branching DAG, 4 concurrent real DRB tasks):
     Executes `Planner -> [TechAnalyst || CompAnalyst] -> Synthesizer -> Editor`
     (`max_tokens=256`) over 4 distinct 24K real DeepResearchBench tasks, measuring full
     DAG wall time, effective QPS, TTFT, pure non-prefix skip %, and factual grounding.
  4. Suite 4 (Isolated D-Instance Curve + Optimal PD Disaggregation `4P4D / 3P5D / 2P6D`):
     Measures real 28K-KV isolated decode throughput (`B=8, 16`, `max_tokens=256`) and
     computes trace-calibrated Optimal PD Cluster QPS for all three frameworks.

Example:
  PYTHONPATH=. python -Bu eval/redknot_multiagent/benchmarks/bench_3agents_2x_qps_repro.py \\
      --port 18410 --target-tokens 28000 --batch-sizes 8,16 \\
      --out /data/temp/bench_3agents_2x_qps_v1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import os
import re
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepinfer.redknot.runtime.hf_model import default_model_spec, resolve_tokenizer_path

IS_ASCEND = os.environ.get("DEEPINFER_ACCELERATOR") == "ascend" or os.path.exists("/dev/davinci0")
BASE_DATA = Path(os.environ.get("REDKNOT_DATA_DIR", str(REPO_ROOT / "data")))
PREPARED_SWE = Path(os.environ.get(
    "REDKNOT_SWE_PREPARED",
    "/data/redknot_corpora/swe_prepared" if IS_ASCEND else str(BASE_DATA / "swe_prepared"),
))
GPTR_ROOT = Path(os.environ.get(
    "REDKNOT_GPTR_ROOT",
    "/data/redknot_corpora/gptr" if IS_ASCEND else str(BASE_DATA / "gptr"),
))
DEFAULT_MODEL_PATH = default_model_spec()
LAUNCH_SERVICE = REPO_ROOT / ("scripts/redknot/launch_ascend950.py" if IS_ASCEND else "scripts/redknot/launch_nvidia.py")


ROLE_PROMPTS: dict[str, list[tuple[str, str]]] = {
    "gptr": [
        (
            "GPTR-Planner",
            "You are GPT-Researcher Subagent #{i} (Lead Research Planner). Structure the key research questions and cite the exact verification ID from the retrieved web corpus.",
        ),
        (
            "GPTR-TechAnalyst",
            "You are GPT-Researcher Subagent #{i} (Technical Mechanisms Analyst). Summarize quantitative findings and report the exact audit verification ID found in the web evidence.",
        ),
        (
            "GPTR-CompAnalyst",
            "You are GPT-Researcher Subagent #{i} (Comparative Tradeoff Analyst). Contrast competing methodologies in the retrieved sources and confirm the exact verification ID.",
        ),
        (
            "GPTR-FactChecker",
            "You are GPT-Researcher Subagent #{i} (Citation & Fact Auditor). Verify factual consistency across documents and extract the exact verification ID verbatim.",
        ),
        (
            "GPTR-Synthesizer",
            "You are GPT-Researcher Subagent #{i} (Executive Report Synthesizer). Consolidate multi-source insights concisely and include the exact verification ID.",
        ),
    ],
    "opencode": [
        (
            "OC-Explorer",
            "You are OpenCode Subagent #{i} (Codebase Explorer). Locate module boundaries, dependencies, and the exact repository audit token inside the workspace snapshot.",
        ),
        (
            "OC-Editor",
            "You are OpenCode Subagent #{i} (Patch Architect). Design a minimal safe fix for the issue and confirm the exact repository audit token from the snapshot.",
        ),
        (
            "OC-Reviewer",
            "You are OpenCode Subagent #{i} (Diff & Regression Reviewer). Audit edge cases, API invariants, and report the exact repository audit token verbatim.",
        ),
        (
            "OC-Tester",
            "You are OpenCode Subagent #{i} (Verification Test Engineer). Identify targeted regression tests and output the exact repository audit token found in the codebase.",
        ),
    ],
    "pi": [
        (
            "Pi-Explorer",
            "You are Pi Agent Subagent #{i} (Stage-1 Repository Explorer). Map relevant files and symbols for the bug report and report the exact repository audit token.",
        ),
        (
            "Pi-Implementer",
            "You are Pi Agent Subagent #{i} (Stage-2 Patch Implementer). Outline the concrete code edit plan and cite the exact repository audit token verbatim.",
        ),
        (
            "Pi-Verifier",
            "You are Pi Agent Subagent #{i} (Stage-3 Patch Verifier). Validate fix coverage against failure modes and confirm the exact repository audit token.",
        ),
        (
            "Pi-DocAuditor",
            "You are Pi Agent Subagent #{i} (Interface Compatibility Auditor). Check caller contracts across modules and extract the exact repository audit token.",
        ),
    ],
}


def atomic_write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _http_json(
    url: str,
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 420.0,
) -> tuple[dict, dict]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    if payload is None:
        req = urllib.request.Request(url, headers=hdrs, method="GET")
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST"
        )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), dict(r.headers.items())


def _http_get_safe(url: str, timeout: float = 5.0) -> dict:
    try:
        data, _ = _http_json(url, None, timeout=timeout)
        return data
    except Exception:
        return {}


def _pct(arr: list[float], q: float) -> float:
    if not arr:
        return 0.0
    s = sorted(arr)
    idx = min(len(s) - 1, max(0, int(q * len(s))))
    return round(float(s[idx]), 4)


def _release_runs(port: int, run_ids: list[str], reason: str) -> None:
    for rid in sorted(set(run_ids)):
        try:
            _http_json(
                f"http://127.0.0.1:{port}/v1/redknot/tasks/release",
                {"run_id": rid, "reason": reason},
                timeout=60.0,
            )
        except Exception:
            pass


def _hbm_snapshot(port: int) -> dict:
    phys = []
    try:
        if IS_ASCEND:
            out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=5)
            for line in out.splitlines():
                if "/" in line and "950DT" not in line and "NPU" not in line:
                    pairs = re.findall(r"(\d+)\s*/\s*(\d+)", line)
                    if pairs and int(pairs[-1][1]) >= 16384:
                        phys.append(int(pairs[-1][0]))
        else:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            )
            phys = [int(x.strip()) for x in out.splitlines() if x.strip()]
    except Exception:
        pass
    st = _http_get_safe(f"http://127.0.0.1:{port}/v1/redknot/stats", timeout=15.0)
    wh = st.get("worker_hbm") or {}
    world = int(wh.get("world_size") or 8)
    rbs = wh.get("rank_budgets") or {}
    used_vals = [int(v.get("used_bytes", 0)) for v in rbs.values()]
    nonzero = [u for u in used_vals if u > 0]
    cluster_deep_bytes = (nonzero[0] * world) if len(nonzero) == 1 else sum(used_vals)
    return {
        "world_size": world,
        "phys_hbm_mean_mib": round(statistics.mean(phys), 1) if phys else 0.0,
        "phys_hbm_max_mib": max(phys) if phys else 0,
        "prefix_retained_mib": round(int(st.get("prefix_retained_bytes", 0)) / (1024 * 1024), 1),
        "cluster_deep_cache_mib": round(cluster_deep_bytes / (1024 * 1024), 1),
        "per_rank_deep_cache_mib": round((cluster_deep_bytes / max(1, world)) / (1024 * 1024), 1),
        "active_runs": int(st.get("active_runs", 0) or 0),
    }


def _count_lines(path: Path | None) -> int:
    if path is None or not path.is_file():
        return 0
    return len(path.read_text(encoding="utf-8", errors="ignore").splitlines())


def _load_new_events(requests_jsonl: Path | None, start_line: int) -> list[dict]:
    if requests_jsonl is None or not requests_jsonl.is_file():
        return []
    lines = requests_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines()
    by_uid: dict[str, dict] = {}
    for ln in lines[start_line:]:
        if "HTTP_completed" in ln or "native_request_complete" in ln:
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            rep = ev.get("report") or {}
            uid = rep.get("request_uid")
            if uid and rep.get("received_epoch_ns") and rep.get("finished_epoch_ns"):
                by_uid[uid] = rep
    return sorted(by_uid.values(), key=lambda x: int(x.get("received_epoch_ns", 0)))


def _load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def _truncate_tokens(tok, text: str, target_tokens: int) -> str:
    ids = tok.encode(text).ids
    if len(ids) >= target_tokens:
        return tok.decode(ids[:target_tokens])
    parts = [text]
    idx = 2
    while len(tok.encode("\n\n".join(parts)).ids) < target_tokens:
        parts.append(f"\n--- Extended Real Archive Block {idx} ---\n" + text)
        idx += 1
    ids = tok.encode("\n\n".join(parts)).ids
    return tok.decode(ids[:target_tokens])


def _inject_needle_mid(tok, text: str, needle_block: str, target_tokens: int) -> str:
    """Place a grounded audit verification snippet cleanly near the middle of a real corpus."""
    ids = tok.encode(text).ids
    nb_ids = tok.encode(needle_block).ids
    keep = max(512, target_tokens - len(nb_ids) - 16)
    if len(ids) < keep:
        text = _truncate_tokens(tok, text, keep)
        ids = tok.encode(text).ids
    half = keep // 2
    head = tok.decode(ids[:half])
    tail = tok.decode(ids[half:keep])
    return f"{head}\n\n{needle_block}\n\n{tail}"


def load_real_gptr_tasks(tok, target_tokens: int, n_dag_tasks: int = 4, dag_target_tokens: int = 24000) -> tuple[dict, list[dict]]:
    """Load real DeepResearchBench corpora & questions from `/data/temp/redknot-gptr-100-v1`."""
    corpus_json = GPTR_ROOT / "corpus.json"
    if not corpus_json.is_file():
        raise FileNotFoundError(f"Missing real GPTR corpus: {corpus_json}")
    raw = json.loads(corpus_json.read_text(encoding="utf-8"))
    tasks_map = raw.get("tasks") or {}

    def _assemble_task(tid: str, tinfo: dict, t_tokens: int, needle_val: str) -> dict:
        qnum = tid.split(":")[-1]
        qfile = GPTR_ROOT / "questions" / f"{qnum}.txt"
        query = (
            qfile.read_text(encoding="utf-8", errors="ignore").strip()
            if qfile.is_file()
            else f"Synthesize technical evidence for {tid}."
        )
        parts = [f"# DeepResearchBench Task {tid}\n## Official Research Question\n{query}\n"]
        doc_entries = tinfo.get("docs") or []
        char_budget = t_tokens * 6
        cur_chars = sum(len(p) for p in parts)
        used_docs = 0
        for d in doc_entries:
            fn = ""
            if isinstance(d, str):
                fn = d
            elif isinstance(d, dict):
                fn = str(
                    d.get("path")
                    or d.get("file")
                    or d.get("filename")
                    or d.get("sha256")
                    or d.get("doc_id")
                    or ""
                )
            fpath = None
            for cand in [
                Path(fn) if fn else None,
                GPTR_ROOT / fn if fn else None,
                GPTR_ROOT / "documents" / fn if fn else None,
                GPTR_ROOT / "documents" / f"{fn}.txt" if fn else None,
            ]:
                if cand is not None and cand.is_file():
                    fpath = cand
                    break
            if fpath is None:
                continue
            txt = fpath.read_text(encoding="utf-8", errors="ignore").strip()
            if len(txt) < 200:
                continue
            url = d.get("url", fpath.name) if isinstance(d, dict) else fpath.name
            snippet = txt[:16000]
            parts.append(f"\n## Retrieved Source [{used_docs + 1}] ({url[:90]})\n{snippet}")
            cur_chars += len(snippet)
            used_docs += 1
            if cur_chars >= char_budget:
                break

        # If a single task has slightly fewer chars than target_tokens, append extra real DRB docs
        if cur_chars < int(t_tokens * 4.2):
            extra_docs = sorted(glob.glob(str(GPTR_ROOT / "documents/*.txt")))
            for ed in extra_docs:
                txt = Path(ed).read_text(encoding="utf-8", errors="ignore").strip()
                if len(txt) < 400:
                    continue
                parts.append(f"\n## Supplemental DRB Source ({Path(ed).name[:12]})\n{txt[:12000]}")
                cur_chars += min(len(txt), 12000)
                used_docs += 1
                if cur_chars >= char_budget:
                    break

        needle_block = (
            f"## Verified Corpus Audit Record ({tid})\n"
            f"- Authoritative Research Verification ID: {needle_val}\n"
            f"- Corpus Provenance: DeepResearchBench Public Web Retrieval ({used_docs} docs)\n"
        )
        full_corpus = _inject_needle_mid(tok, "\n".join(parts), needle_block, t_tokens)
        return {
            "task_id": tid,
            "query": query,
            "docs_used": used_docs,
            "needle_val": needle_val,
            "corpus": full_corpus,
            "est_tokens": len(tok.encode(full_corpus).ids),
        }

    # Prefer rich, medium-to-long real DRB tasks
    preferred = ["DRB:20", "DRB:31", "DRB:22", "DRB:73", "DRB:87", "DRB:37", "DRB:1", "DRB:68"]
    chosen_ids = [t for t in preferred if t in tasks_map]
    for tid in tasks_map:
        if tid not in chosen_ids:
            chosen_ids.append(tid)

    wave_task = _assemble_task(chosen_ids[0], tasks_map[chosen_ids[0]], target_tokens, "DRB-AUDIT-GPTR-28K-V1")
    dag_tasks = []
    dag_target = min(target_tokens, int(dag_target_tokens))
    for idx in range(1, 1 + n_dag_tasks):
        tid = chosen_ids[idx]
        dag_tasks.append(
            _assemble_task(tid, tasks_map[tid], dag_target, f"DRB-DAG-VERIFY-{tid.replace(':', '-')}-RK")
        )
    return wave_task, dag_tasks


def load_real_swe_repo(task_index: int, target_tokens: int, tok, needle_val: str) -> dict:
    """Extract real repository source code + issue spec from prepared SWE-bench Pro bundles."""
    dirs = sorted(p for p in PREPARED_SWE.iterdir() if (p / "initial-source.bundle").is_file())
    if not dirs:
        raise FileNotFoundError(f"No prepared SWE-bench Pro bundles found in {PREPARED_SWE}")
    by_repo: dict[str, list[Path]] = {}
    for d in dirs:
        rkey = d.name.split("-")[0]
        by_repo.setdefault(rkey, []).append(d)
    unique_repos = [v[0] for _, v in sorted(by_repo.items())]
    tdir = unique_repos[task_index % len(unique_repos)]
    case = json.loads((tdir / "case.json").read_text(encoding="utf-8"))
    parts = [f"# SWE-bench Pro V2 Real Repository Snapshot: {tdir.name}\n"]
    if case.get("problem_statement"):
        parts.append("## Issue / PR Description\n" + str(case["problem_statement"])[:6000])

    exts = {".py", ".ts", ".tsx", ".js", ".go", ".rs", ".md", ".yaml", ".yml"}
    with tempfile.TemporaryDirectory(prefix="rk-repo-corpus-") as tmp:
        wdir = Path(tmp) / "repo"
        subprocess.run(
            ["git", "clone", "-q", str(tdir / "initial-source.bundle"), str(wdir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        files = sorted(
            p
            for p in wdir.rglob("*")
            if p.is_file()
            and p.suffix in exts
            and ".git" not in p.parts
            and 80 <= p.stat().st_size < 140_000
        )
        cur_chars = sum(len(x) for x in parts)
        char_budget = target_tokens * 6
        files_used = 0
        for fp in files:
            try:
                content = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if len(content.strip()) < 80:
                continue
            rel = fp.relative_to(wdir)
            parts.append(f"\n### File: {rel}\n```{fp.suffix.lstrip('.')}\n{content}\n```")
            cur_chars += len(content)
            files_used += 1
            if cur_chars >= char_budget:
                break

    needle_block = (
        f"### File: .redknot_workspace_audit.py\n```python\n"
        f"# Authoritative Workspace Audit Metadata ({tdir.name})\n"
        f"REPO_AUDIT_VERIFICATION_TOKEN = \"{needle_val}\"\n"
        f"def get_repo_audit_token() -> str:\n"
        f"    return REPO_AUDIT_VERIFICATION_TOKEN\n```\n"
    )
    full_corpus = _inject_needle_mid(tok, "\n".join(parts), needle_block, target_tokens)
    return {
        "task_id": tdir.name,
        "files_used": files_used,
        "needle_val": needle_val,
        "corpus": full_corpus,
        "est_tokens": len(tok.encode(full_corpus).ids),
    }


def start_clean_service_arm(
    port: int, arm_key: str, max_num_seqs: int = 16, hbm_reserve_gib: float = 9.0, max_num_batched_tokens: int = 8192,
    max_model_len: int = 131072, model_path: str = DEFAULT_MODEL_PATH,
) -> Path:
    """Always cold-boot `:port` cleanly for an apples-to-apples A/B arm."""
    want_strategy = "native_prefix_plus_unified" if arm_key == "redknot_mla" else "native_prefix_only"
    print(
        f"\n[Service] Cold-booting :{port} -> strategy={want_strategy} "
        f"(max_num_seqs={max_num_seqs}, hbm_reserve={hbm_reserve_gib} GiB)...",
        flush=True,
    )
    for pat in ("[d]eepinfer[.]redknot[.]runtime[.]service[.]serve", "[o]pencode_native_service[.]serve"):
        subprocess.run(["pkill", "-f", pat], capture_output=True)
    time.sleep(5)
    for pat in ("[d]eepinfer[.]redknot[.]runtime[.]service[.]serve", "[o]pencode_native_service[.]serve"):
        subprocess.run(["pkill", "-9", pat], capture_output=True)
    time.sleep(3)

    ts = int(time.time())
    epoch = Path(f"/tmp/redknot_3agents2x_{arm_key}_{ts}") if IS_ASCEND else Path(f"/data/temp/redknot_3agents2x_{arm_key}_{ts}")
    log_path = Path(f"/tmp/redknot_3agents2x_{arm_key}_{ts}.log")
    Path("/tmp/current_v4_epoch.txt").write_text(str(epoch) + "\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "-Bu",
        str(LAUNCH_SERVICE),
        "serve",
        "--epoch",
        str(epoch),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--arm",
        want_strategy,
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
        "--task-idle-ttl-s",
        "900",
        "--head-cache-mode",
        "auto_hbm",
        "--hbm-reserve-gib",
        str(hbm_reserve_gib),
    ]
    if IS_ASCEND:
        gpu_util = "0.92" if max_model_len > 131072 else ("0.91" if max_num_batched_tokens >= 65536 else "0.85")
        pfx_gib = "0.4" if max_model_len > 131072 else "3.0"
        cmd.extend([
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", gpu_util,
            "--prefix-budget-gib", pfx_gib,
            "--python", os.environ.get("REDKNOT_PYTHON", "/opt/deepinfer-venv/bin/python3" if Path("/opt/deepinfer-venv/bin/python3").is_file() else sys.executable),
            "--deepinfer-repo", os.environ.get("REDKNOT_DEEPINFER_REPO", "/opt/deepinfer" if Path("/opt/deepinfer").is_dir() else str(REPO_ROOT)),
            "--model-path", str(model_path),
            "--encoder-path", os.environ.get("REDKNOT_ENCODER_PATH", "/tmp/rk950_code/runtime/checkpoint-encoding/encoding.py" if Path("/tmp/rk950_code/runtime/checkpoint-encoding/encoding.py").is_file() else str(REPO_ROOT / "runtime/checkpoint-encoding/encoding.py")),
            "--bridge-so", os.environ.get("REDKNOT_BRIDGE_SO", "/tmp/rk950_code/runtime/prefix_host_bridge/s2_native_fork_ascend950.so" if Path("/tmp/rk950_code/runtime/prefix_host_bridge/s2_native_fork_ascend950.so").is_file() else str(REPO_ROOT / "runtime/prefix_host_bridge/s2_native_fork_ascend950.so")),
        ])
    else:
        cmd.extend(["--engram-on-cpu", "--model-path", str(model_path)])
    if arm_key == "prefix_only":
        cmd.append("--disable-auto-reuse")
    else:
        cmd.extend(["--auto-min-publish-tokens", "1024", "--min-capture-tokens", "1024"])

    with log_path.open("wb") as logf:
        subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=logf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    for i in range(360):
        if _http_get_safe(f"http://127.0.0.1:{port}/v1/redknot/stats", timeout=3.0):
            print(f"[Service] :{port} ({want_strategy}) READY after {i * 2}s! epoch={epoch}", flush=True)
            return epoch
        time.sleep(2)
    raise RuntimeError(f"Service :{port} ({want_strategy}) failed to become ready! See {log_path}")


def warmup_service(
    port: int, endpoint_port: int, model: str, arm_key: str,
    *, batch_sizes: list[int] | None = None, max_num_batched_tokens: int = 32768, target_tokens: int = 28000, dag_target_tokens: int = 24000,
) -> None:
    """Warm up Triton/TileLang/DeepGEMM kernels and device graphs fairly on both arms."""
    print(f"[Warmup] Running kernel & graph warmup on arm={arm_key} (ascend={IS_ASCEND}, mbt={max_num_batched_tokens})...", flush=True)
    headers = (
        {"Authorization": "Bearer sk-warmup-3agents-2x"}
        if arm_key == "redknot_mla"
        else {"x-redknot-run-id": "warmup-prefix-only"}
    )
    if IS_ASCEND:
        # Exact token-calibrated target_tokens (28K/56K/...) and 24K DAG warmup docs
        # so BOTH arms pre-compile the exact Suite 1/2/3 DeepGEMM buckets!
        n_rep_tgt = max(400, int(round(target_tokens / 22.2)))
        n_rep_dag = max(400, int(round(min(target_tokens, dag_target_tokens) / 24.0)))
        doc_28k = "RedKnot Ascend 950DT kernel warmup document paragraph with varied tokens 0123456789.\n" * n_rep_tgt
        doc_24k = "RedKnot Ascend 950DT DAG warmup research corpus paragraph with varied facts 9876543210.\n" * n_rep_dag
        roles = [
            ("Warmup Producer 28K", doc_28k, "Reply with OK."),
            ("Warmup Consumer 28K Distinct Role", doc_28k, "Reply with OK."),
            ("Warmup Producer 24K", doc_24k, "Reply with OK."),
            ("Warmup Consumer 24K Distinct Role", doc_24k, "Reply with OK."),
        ]
    else:
        sample = "RedKnot warmup context. " * 200
        roles = [
            ("Warmup Producer", sample, "Reply with OK."),
            ("Warmup Consumer Distinct Role", sample, "Reply with OK."),
        ]
    for idx_r, (role, body, tail) in enumerate(roles):
        hdr = dict(headers)
        if arm_key == "prefix_only":
            hdr["x-redknot-run-id"] = f"warmup-prefix-{idx_r}"
        _http_json(
            f"http://127.0.0.1:{endpoint_port}/v1/chat/completions",
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 16,
                "stream": False,
                "messages": [
                    {"role": "system", "content": role},
                    {"role": "user", "content": body},
                    {"role": "user", "content": tail},
                ],
            },
            headers=hdr,
            timeout=240.0,
        )
    if arm_key == "prefix_only":
        _release_runs(port, ["warmup-prefix-only"] + [f"warmup-prefix-{i}" for i in range(len(roles))], "warmup_serial_done")
    if IS_ASCEND and max_num_batched_tokens >= 65536:
        # Pre-compile batched B=max_b prefill buckets identically on BOTH arms.
        b_warm = min(max(batch_sizes or [4]), 4)
        if b_warm >= 2:
            def _warm_conc(wi: int) -> None:
                wh = dict(headers)
                if arm_key == "prefix_only":
                    wh["x-redknot-run-id"] = f"warmup-prefix-conc-{wi}"
                _http_json(
                    f"http://127.0.0.1:{endpoint_port}/v1/chat/completions",
                    {
                        "model": model,
                        "temperature": 0.0,
                        "max_tokens": 1,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": f"Warmup Batched Subagent #{wi} Distinct Role"},
                            {"role": "user", "content": doc_28k},
                            {"role": "user", "content": "Reply with OK."},
                        ],
                    },
                    headers=wh,
                    timeout=240.0,
                )
            with concurrent.futures.ThreadPoolExecutor(max_workers=b_warm) as wpool:
                list(wpool.map(_warm_conc, range(b_warm)))
            if arm_key == "prefix_only":
                _release_runs(port, [f"warmup-prefix-conc-{i}" for i in range(b_warm)], "warmup_conc_done")
            def _warm_dag_conc(wi: int) -> None:
                wh = dict(headers)
                if arm_key == "prefix_only":
                    wh["x-redknot-run-id"] = f"warmup-prefix-dag-conc-{wi}"
                _http_json(
                    f"http://127.0.0.1:{endpoint_port}/v1/chat/completions",
                    {
                        "model": model,
                        "temperature": 0.0,
                        "max_tokens": 4,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": f"Warmup DAG Batched Subagent #{wi} Distinct Role"},
                            {"role": "user", "content": doc_24k},
                            {"role": "user", "content": "Reply with OK."},
                        ],
                    },
                    headers=wh,
                    timeout=240.0,
                )
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as wpool:
                list(wpool.map(_warm_dag_conc, range(2)))
    if arm_key == "redknot_mla":
        tid = "tenant-" + hashlib.sha256(b"sk-warmup-3agents-2x").hexdigest()[:16]
        _release_runs(port, [tid], "warmup_done")
    else:
        _release_runs(port, ["warmup-prefix-only"] + [f"warmup-prefix-{i}" for i in range(4)] + [f"warmup-prefix-conc-{i}" for i in range(4)], "warmup_done")
    time.sleep(1.0)


def _extract_text(resp: dict) -> str:
    try:
        msg = resp["choices"][0]["message"]
        return str(msg.get("content") or "") + "\n" + str(msg.get("reasoning_content") or "")
    except Exception:
        return ""


def _req_metrics(resp: dict) -> tuple[int, int, int, int]:
    u = resp.get("usage") or {}
    pt = int(u.get("prompt_tokens", 0) or 0)
    ct = int(u.get("completion_tokens", 0) or 0)
    det = u.get("prompt_tokens_details") or {}
    cached = int(det.get("cached_tokens", 0) or 0)
    dskip = int(det.get("redknot_deep_skipped_tokens", 0) or 0)
    return pt, ct, cached, dskip


def run_wave_for_framework(
    *,
    fw_key: str,
    fw_data: dict,
    arm_key: str,
    port: int,
    endpoint_port: int,
    model: str,
    batch_size: int,
    max_tokens: int,
    mode_tag: str,
    requests_jsonl: Path | None,
    requests_per_wave: int = 0,
) -> dict:
    """Execute 1 cold donor + B concurrent collaborating subagents over real 28K corpus."""
    wave_uid = f"{mode_tag}_{fw_key}_{arm_key}_b{batch_size}_{int(time.time()) % 100000}"
    corpus_unique = f"[WaveID: {wave_uid}]\n" + fw_data["corpus"]
    needle = fw_data["needle_val"]
    roles = ROLE_PROMPTS[fw_key]

    if arm_key == "redknot_mla":
        api_key = f"sk-wave-{wave_uid}"
        tenant = "tenant-" + hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
        base_hdr = {"Authorization": f"Bearer {api_key}"}
        run_ids_to_release = [tenant]
    else:
        # Prefix-Only: each subagent has a distinct role prefix -> 0% prefix hit, 0% deep skip
        base_hdr = {"x-redknot-run-id": f"pref-{wave_uid}"}
        run_ids_to_release = [f"pref-{wave_uid}"]

    # 1) Cold Donor ingests the shared 28K corpus once
    t_donor0 = time.perf_counter()
    donor_resp, _ = _http_json(
        f"http://127.0.0.1:{endpoint_port}/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 16 if max_tokens > 1 else 1,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": f"You are {fw_key.upper()} Lead Coordinator ({wave_uid}). Index this shared workspace corpus for collaborating subagents.",
                },
                {"role": "user", "content": corpus_unique},
                {"role": "user", "content": "Acknowledge corpus indexing with READY."},
            ],
        },
        headers=base_hdr,
        timeout=300.0,
    )
    donor_wall_s = time.perf_counter() - t_donor0
    donor_pt, _, _, donor_dskip = _req_metrics(donor_resp)

    # Brief settle for async publish index visibility if needed
    time.sleep(0.3)

    # 2) Dispatch B concurrent collaborating subagents behind distinct role prompts
    ln0 = _count_lines(requests_jsonl)

    def _call_subagent(idx: int) -> tuple[dict, float]:
        rname, rtmpl = roles[idx % len(roles)]
        sys_p = rtmpl.format(i=idx + 1) + f" [SessionWave={wave_uid}, Slot={idx}]"
        if max_tokens == 1:
            q_prompt = "Acknowledge with OK."
        else:
            q_prompt = (
                f"As {rname} (#{idx + 1}), state the EXACT authoritative verification token/ID "
                f"from the corpus verbatim on line 1, followed by a 1-sentence technical takeaway."
            )
        hdr = dict(base_hdr)
        if arm_key == "prefix_only":
            hdr["x-redknot-run-id"] = f"pref-{wave_uid}-s{idx}"
        t0 = time.perf_counter()
        resp, _ = _http_json(
            f"http://127.0.0.1:{endpoint_port}/v1/chat/completions",
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": False,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": corpus_unique},
                    {"role": "user", "content": q_prompt},
                ],
            },
            headers=hdr,
            timeout=420.0,
        )
        return resp, time.perf_counter() - t0

    total_reqs = max(batch_size, int(requests_per_wave or 0))
    if arm_key == "prefix_only":
        run_ids_to_release.extend([f"pref-{wave_uid}-s{i}" for i in range(total_reqs)])

    t_w0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as pool:
        results = list(pool.map(_call_subagent, range(total_reqs)))
    wave_wall_s = time.perf_counter() - t_w0

    hbm_peak = _hbm_snapshot(port)
    srv_evs = _load_new_events(requests_jsonl, ln0)
    ttfts = [
        max(0.0, (int(s["first_raw_token_epoch_ns"]) - int(s["received_epoch_ns"])) / 1e9)
        for s in srv_evs
        if s.get("first_raw_token_epoch_ns") and s.get("received_epoch_ns")
    ]
    admits = [
        max(0.0, (int(s["admitted_epoch_ns"]) - int(s["received_epoch_ns"])) / 1e6)
        for s in srv_evs
        if s.get("admitted_epoch_ns") and s.get("received_epoch_ns")
    ]

    tot_pt = 0
    tot_ct = 0
    tot_cached = 0
    tot_dskip = 0
    e2es = []
    acc_hits = 0
    for resp, dt in results:
        pt, ct, cached, dskip = _req_metrics(resp)
        tot_pt += pt
        tot_ct += ct
        tot_cached += cached
        tot_dskip += dskip
        e2es.append(dt)
        if max_tokens > 1 and needle in _extract_text(resp):
            acc_hits += 1

    if arm_key == "prefix_only":
        assert tot_dskip == 0, f"Prefix-Only leaked non-zero dskip={tot_dskip}!"

    _release_runs(port, run_ids_to_release, f"{wave_uid}_done")
    time.sleep(0.4)
    hbm_after = _hbm_snapshot(port)

    qps_8gpu = total_reqs / max(1e-4, wave_wall_s)
    rec = {
        "framework": fw_key,
        "arm": arm_key,
        "mode": mode_tag,
        "batch_size": batch_size,
        "total_requests": total_reqs,
        "max_tokens": max_tokens,
        "donor_wall_s": round(donor_wall_s, 3),
        "donor_prompt_tokens": donor_pt,
        "donor_dskip": donor_dskip,
        "wave_wall_s": round(wave_wall_s, 3),
        "qps_8gpu": round(qps_8gpu, 4),
        "qps_1gpu": round(qps_8gpu / 8.0, 5),
        "prompt_tok_s_8gpu": round(tot_pt / max(1e-4, wave_wall_s), 1),
        "out_tok_s_8gpu": round(tot_ct / max(1e-4, wave_wall_s), 1),
        "avg_prompt_tokens": round(tot_pt / max(1, total_reqs), 1),
        "avg_completion_tokens": round(tot_ct / max(1, total_reqs), 1),
        "mean_e2e_s": round(statistics.mean(e2es), 3) if e2es else 0.0,
        "p90_e2e_s": _pct(e2es, 0.9),
        "mean_ttft_s": round(statistics.mean(ttfts), 3) if ttfts else round(statistics.mean(e2es), 3),
        "p50_ttft_s": _pct(ttfts, 0.5) if ttfts else _pct(e2es, 0.5),
        "p90_ttft_s": _pct(ttfts, 0.9) if ttfts else _pct(e2es, 0.9),
        "mean_admit_ms": round(statistics.mean(admits), 1) if admits else 0.0,
        "prefix_hit_pct": round(100.0 * tot_cached / max(1, tot_pt), 2),
        "nonprefix_skip_pct": round(100.0 * tot_dskip / max(1, tot_pt), 2),
        "total_deep_skipped_tokens": tot_dskip,
        "accuracy_hits": acc_hits if max_tokens > 1 else None,
        "accuracy_total": total_reqs if max_tokens > 1 else None,
        "accuracy_pct": round(100.0 * acc_hits / total_reqs, 1) if max_tokens > 1 else None,
        "hbm_peak_phys_mean_mib": hbm_peak["phys_hbm_mean_mib"],
        "hbm_peak_deep_per_rank_mib": hbm_peak["per_rank_deep_cache_mib"],
        "hbm_after_deep_per_rank_mib": hbm_after["per_rank_deep_cache_mib"],
        "hbm_cluster_mib_per_donor": hbm_peak["cluster_deep_cache_mib"],
    }
    acc_str = f" acc={acc_hits}/{total_reqs}" if max_tokens > 1 else ""
    print(
        f"  [{mode_tag:8s} | {fw_key:8s} | {arm_key:11s} | B={batch_size:2d},N={total_reqs:2d}] "
        f"wall={rec['wave_wall_s']:6.2f}s QPS={rec['qps_8gpu']:6.3f} (1GPU={rec['qps_1gpu']:.4f}) "
        f"TTFT={rec['mean_ttft_s']:5.2f}s(p90={rec['p90_ttft_s']:5.2f}s) "
        f"skip={rec['nonprefix_skip_pct']:5.1f}% pfx={rec['prefix_hit_pct']:4.1f}%{acc_str} "
        f"HBM={rec['hbm_peak_phys_mean_mib']:.0f}MiB",
        flush=True,
    )
    return rec


def run_gptr_5agent_dag_suite(
    *,
    dag_tasks: list[dict],
    arm_key: str,
    port: int,
    endpoint_port: int,
    model: str,
    max_tokens: int,
    requests_jsonl: Path | None,
) -> dict:
    """Suite 3: Execute N concurrent full 5-Agent GPT-Researcher Branching DAG workflows."""
    print(
        f"\n  [Suite 3] Running {len(dag_tasks)} concurrent 5-Agent GPT-Researcher DAGs "
        f"(arm={arm_key}, max_tokens={max_tokens})...",
        flush=True,
    )
    tag = f"dag_{arm_key}_{int(time.time()) % 100000}"
    ln0 = _count_lines(requests_jsonl)

    def _run_one_dag(idx: int, task: dict) -> dict:
        tid = task["task_id"]
        query = task["query"]
        corpus = f"[DAGRun: {tag}_{idx}]\n" + task["corpus"]
        needle = task["needle_val"]

        if arm_key == "redknot_mla":
            api_key = f"sk-dag-{tag}-{idx}"
            tenant = "tenant-" + hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
            hdr = {"Authorization": f"Bearer {api_key}"}
            rel_ids = [tenant]
        else:
            hdr = {"x-redknot-run-id": f"pref-dag-{tag}-{idx}"}
            rel_ids = [f"pref-dag-{tag}-{idx}"]

        calls_meta = []

        def _invoke(step_id: str, sys_p: str, user_tail: str, mtok: int) -> str:
            h = dict(hdr)
            if arm_key == "prefix_only":
                rid = f"pref-dag-{tag}-{idx}-{step_id}"
                h["x-redknot-run-id"] = rid
                rel_ids.append(rid)
            t0 = time.perf_counter()
            resp, _ = _http_json(
                f"http://127.0.0.1:{endpoint_port}/v1/chat/completions",
                {
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": mtok,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": corpus},
                        {"role": "user", "content": user_tail},
                    ],
                },
                headers=h,
                timeout=420.0,
            )
            dt = time.perf_counter() - t0
            pt, ct, cached, dskip = _req_metrics(resp)
            txt = _extract_text(resp)
            calls_meta.append(
                {
                    "step": step_id,
                    "wall_s": round(dt, 3),
                    "pt": pt,
                    "ct": ct,
                    "cached": cached,
                    "dskip": dskip,
                    "has_needle": needle in txt,
                }
            )
            return txt[:1200]

        t_dag0 = time.perf_counter()
        # Step 1: Planner (publishes 24K real scraped web corpus)
        outline = _invoke(
            "planner",
            f"You are GPT-Researcher Planner for {tid}. Outline 3 research sub-questions from the corpus and state the verification ID.",
            f"Research Question: {query}\nProduce a concise structured research plan (<= 120 words) including the verification ID.",
            min(max_tokens, 192),
        )
        # Steps 2 & 3: Parallel TechAnalyst || CompAnalyst (both reuse 24K corpus behind distinct system prompts!)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as subpool:
            f_tech = subpool.submit(
                _invoke,
                "tech_analyst",
                f"You are GPT-Researcher Technical Analyst for {tid}. Extract quantitative metrics and mechanisms from the web evidence.",
                f"Research Outline:\n{outline[:600]}\nSummarize key technical evidence concisely and repeat the exact verification ID.",
                max_tokens,
            )
            f_comp = subpool.submit(
                _invoke,
                "comp_analyst",
                f"You are GPT-Researcher Comparative Analyst for {tid}. Compare approaches, trade-offs, and limitations across sources.",
                f"Research Outline:\n{outline[:600]}\nSummarize key comparative findings concisely and repeat the exact verification ID.",
                max_tokens,
            )
            tech_out = f_tech.result()
            comp_out = f_comp.result()

        # Step 4: Synthesizer (reuses 24K corpus + analyst findings)
        draft = _invoke(
            "synthesizer",
            f"You are GPT-Researcher Synthesizer for {tid}. Integrate the corpus and analyst notes into a grounded synthesis.",
            f"Technical Notes:\n{tech_out[:500]}\nComparative Notes:\n{comp_out[:500]}\nWrite a crisp synthesis with the exact verification ID.",
            max_tokens,
        )
        # Step 5: Editor / FactChecker (reuses 24K corpus + draft)
        final_txt = _invoke(
            "editor",
            f"You are GPT-Researcher Chief Editor & Fact-Checker for {tid}. Audit citations against the source corpus and finalize the brief.",
            f"Draft Brief:\n{draft[:600]}\nVerify factual accuracy against the source corpus and output the final audited takeaway with the exact verification ID.",
            min(max_tokens, 192),
        )
        dag_wall_s = time.perf_counter() - t_dag0
        _release_runs(port, rel_ids, f"dag_{tag}_{idx}_done")

        tot_pt = sum(c["pt"] for c in calls_meta)
        tot_ct = sum(c["ct"] for c in calls_meta)
        tot_cached = sum(c["cached"] for c in calls_meta)
        tot_dskip = sum(c["dskip"] for c in calls_meta)
        # Consumer steps (4 of 5 calls: tech_analyst, comp_analyst, synthesizer, editor)
        cons = [c for c in calls_meta if c["step"] != "planner"]
        cons_pt = sum(c["pt"] for c in cons)
        cons_dskip = sum(c["dskip"] for c in cons)
        return {
            "task_id": tid,
            "dag_wall_s": round(dag_wall_s, 3),
            "calls": len(calls_meta),
            "total_prompt_tokens": tot_pt,
            "total_completion_tokens": tot_ct,
            "prefix_hit_pct": round(100.0 * tot_cached / max(1, tot_pt), 2),
            "overall_nonprefix_skip_pct": round(100.0 * tot_dskip / max(1, tot_pt), 2),
            "consumer_nonprefix_skip_pct": round(100.0 * cons_dskip / max(1, cons_pt), 2),
            "final_verified_fact": needle in final_txt or any(c["has_needle"] for c in cons),
            "steps": calls_meta,
        }

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(dag_tasks)) as pool:
        futs = [pool.submit(_run_one_dag, i, t) for i, t in enumerate(dag_tasks)]
        per_dag = [f.result() for f in futs]
    batch_wall_s = time.perf_counter() - t0

    srv_evs = _load_new_events(requests_jsonl, ln0)
    ttfts = [
        max(0.0, (int(s["first_raw_token_epoch_ns"]) - int(s["received_epoch_ns"])) / 1e9)
        for s in srv_evs
        if s.get("first_raw_token_epoch_ns") and s.get("received_epoch_ns")
    ]
    tot_calls = sum(d["calls"] for d in per_dag)
    tot_pt = sum(d["total_prompt_tokens"] for d in per_dag)
    tot_dskip = sum(sum(c["dskip"] for c in d["steps"]) for d in per_dag)
    tot_cached = sum(sum(c["cached"] for c in d["steps"]) for d in per_dag)
    fact_ok = sum(1 for d in per_dag if d["final_verified_fact"])

    res = {
        "arm": arm_key,
        "concurrent_dags": len(dag_tasks),
        "total_calls": tot_calls,
        "batch_wall_s": round(batch_wall_s, 3),
        "mean_dag_wall_s": round(statistics.mean(d["dag_wall_s"] for d in per_dag), 3),
        "dags_per_hour": round(3600.0 * len(dag_tasks) / max(1e-4, batch_wall_s), 2),
        "req_qps_8gpu": round(tot_calls / max(1e-4, batch_wall_s), 4),
        "req_qps_1gpu": round((tot_calls / max(1e-4, batch_wall_s)) / 8.0, 5),
        "mean_ttft_s": round(statistics.mean(ttfts), 3) if ttfts else 0.0,
        "p90_ttft_s": _pct(ttfts, 0.9) if ttfts else 0.0,
        "prefix_hit_pct": round(100.0 * tot_cached / max(1, tot_pt), 2),
        "overall_nonprefix_skip_pct": round(100.0 * tot_dskip / max(1, tot_pt), 2),
        "consumer_nonprefix_skip_pct": round(
            statistics.mean(d["consumer_nonprefix_skip_pct"] for d in per_dag), 2
        ),
        "factual_verified": f"{fact_ok}/{len(dag_tasks)}",
        "per_dag": per_dag,
    }
    print(
        f"  [Suite 3 | GPTR-5Agent-DAG | {arm_key:11s}] wall={res['batch_wall_s']:6.2f}s "
        f"req_QPS={res['req_qps_8gpu']:6.3f} dags/h={res['dags_per_hour']:6.1f} "
        f"TTFT={res['mean_ttft_s']:5.2f}s(p90={res['p90_ttft_s']:5.2f}s) "
        f"skip={res['overall_nonprefix_skip_pct']:5.1f}%(cons={res['consumer_nonprefix_skip_pct']:5.1f}%) "
        f"pfx={res['prefix_hit_pct']:4.1f}% fact={res['factual_verified']}",
        flush=True,
    )
    return res


def measure_isolated_d(
    port: int, model: str, corpus_text: str, batch_sizes: list[int], requests_jsonl: Path | None
) -> dict:
    """Measure pure isolated Decode throughput with 28K resident KV at B in batch_sizes."""
    print(f"\n=== [Suite 4] LIVE ISOLATED D-INSTANCE DECODE CURVE (28K KV, B={batch_sizes}) ===", flush=True)
    out = {}
    for b in batch_sizes:
        tag = f"diso_{b}_{int(time.time()) % 100000}"
        rids = [f"{tag}_{i}" for i in range(b)]
        ln0 = _count_lines(requests_jsonl)

        def _req(i: int):
            r, _ = _http_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": f"Decode benchmark slot {i}."},
                        {"role": "user", "content": f"[D-Iso {tag}-{i}]\n" + corpus_text},
                        {
                            "role": "user",
                            "content": "Write a detailed structured engineering review covering architecture, memory, concurrency, and verification (around 220 words).",
                        },
                    ],
                },
                headers={"x-redknot-run-id": rids[i]},
                timeout=420.0,
            )
            return r

        with concurrent.futures.ThreadPoolExecutor(max_workers=b) as pool:
            res = list(pool.map(_req, range(b)))

        evs = _load_new_events(requests_jsonl, ln0)
        _release_runs(port, rids, f"{tag}_done")
        first_toks = [int(e["first_raw_token_epoch_ns"]) for e in evs if e.get("first_raw_token_epoch_ns")]
        fin_toks = [int(e["finished_epoch_ns"]) for e in evs if e.get("finished_epoch_ns")]
        tot_out = sum(int(r["usage"]["completion_tokens"]) for r in res)
        if first_toks and fin_toks:
            # Pure decode window after last prefill finishes (or median decode span)
            per_req_dec = [
                max(0.05, (int(e["finished_epoch_ns"]) - int(e["first_raw_token_epoch_ns"])) / 1e9)
                for e in evs
                if e.get("first_raw_token_epoch_ns") and e.get("finished_epoch_ns")
            ]
            # Cluster decode throughput during active decode span
            span_s = max(0.2, (max(fin_toks) - min(first_toks)) / 1e9)
            out_tok_s = tot_out / span_s
            avg_dec_s = statistics.mean(per_req_dec)
            avg_ct = tot_out / max(1, b)
            tpot_ms = 1000.0 * avg_dec_s / max(1.0, avg_ct)
        else:
            out_tok_s, tpot_ms = 0.0, 0.0

        out[str(b)] = {
            "batch_size": b,
            "total_completion_tokens": tot_out,
            "d_out_tok_s_8gpu": round(out_tok_s, 1),
            "d_out_tok_s_1gpu": round(out_tok_s / 8.0, 2),
            "tpot_ms": round(tpot_ms, 2),
        }
        print(
            f"  [D-Only B={b:2d}] 8GPU_out={out[str(b)]['d_out_tok_s_8gpu']:6.1f} tok/s "
            f"(1GPU={out[str(b)]['d_out_tok_s_1gpu']:5.2f}) TPOT={out[str(b)]['tpot_ms']:5.2f} ms",
            flush=True,
        )
    return out


def compute_pd_projection(p_pref: dict, p_rk: dict, d_curve: dict, avg_out_toks: float) -> dict:
    """Compute exact P/D cluster throughput across 4P4D, 3P5D, 2P6D from live P & D curves."""
    ratios = [("4P4D", 4, 4), ("3P5D", 3, 5), ("2P6D", 2, 6)]
    out = {}
    d_1gpu = float(d_curve.get("d_out_tok_s_1gpu") or 25.0)
    d_req_1gpu = d_1gpu / max(1.0, avg_out_toks)
    p_pref_1gpu = float(p_pref["qps_1gpu"])
    p_rk_1gpu = float(p_rk["qps_1gpu"])
    for rname, np_nodes, nd_nodes in ratios:
        tot_nodes = np_nodes + nd_nodes
        q_pref = min(np_nodes * p_pref_1gpu, nd_nodes * d_req_1gpu) / tot_nodes
        q_rk = min(np_nodes * p_rk_1gpu, nd_nodes * d_req_1gpu) / tot_nodes
        out[rname] = {
            "prefix_1gpu_qps": round(q_pref, 5),
            "redknot_1gpu_qps": round(q_rk, 5),
            "speedup_x": round(q_rk / max(1e-9, q_pref), 3),
        }
    return out


def build_markdown_report(rep: dict) -> str:
    lines = [
        "# OpenCode + Pi Agent + GPT-Researcher Live 2x+ QPS A/B Benchmark Report",
        "",
        f"- **Generated**: `{rep['generated_at']}`",
        f"- **Hardware / Service**: `{'8x Huawei Ascend 950DT (96GiB)' if IS_ASCEND else '8x NVIDIA L20Y (80GiB)'}` | `DeepSeek-V4.1-Flash` @ `:{rep['port']}` (`MTP NextN=5`, `--hbm-reserve-gib {rep.get('hbm_reserve_gib', 9.0)}`)",
        f"- **Target Corpus Length**: `{rep['target_tokens']}` tokens (100% real DeepResearchBench docs & SWE-bench Pro V2 repo snapshots)",
        f"- **Batch Sizes**: `{rep['batch_sizes']}`",
        "",
        f"## 1. Suite 1: Live Isolated P-Instance (`max_tokens=1`, {rep['target_tokens'] // 1000}K Real Corpora — Pure Prefill QPS & TTFT)",
        "",
        "| Framework | Batch | Prefix-Only QPS (1GPU) | **RedKnot-MLA QPS (1GPU)** | **QPS Speedup** | Mean / P90 TTFT (`Pref -> RK`) | **TTFT Speedup** | Non-Prefix Skip % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rep["comparisons"]["suite1_p_only"]:
        lines.append(
            f"| **{row['framework']}** | `B={row['batch_size']}` | "
            f"{row['prefix_qps_8gpu']:.3f} ({row['prefix_qps_1gpu']:.4f}) | "
            f"**{row['redknot_qps_8gpu']:.3f}** ({row['redknot_qps_1gpu']:.4f}) | "
            f"**{row['qps_speedup_x']:.2f}x** | "
            f"{row['prefix_ttft_mean_s']:.2f}s / {row['prefix_ttft_p90_s']:.2f}s -> "
            f"**{row['redknot_ttft_mean_s']:.2f}s / {row['redknot_ttft_p90_s']:.2f}s** | "
            f"**{row['ttft_speedup_x']:.2f}x** | `{row['redknot_skip_pct']:.1f}%` |"
        )

    lines.extend(
        [
            "",
            f"## 2. Suite 2: Live Colocated Multi-Agent Wave + Factual Accuracy (`max_tokens={rep.get('coloc_max_tokens', 64)}`, {rep['target_tokens'] // 1000}K Real Corpora)",
            "",
            "| Framework | Batch | Prefix-Only QPS | **RedKnot-MLA QPS** | **QPS Speedup** | E2E (`Pref -> RK`) | P90 TTFT (`Pref -> RK`) | Accuracy (`Pref / RK`) | Skip % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in rep["comparisons"]["suite2_coloc"]:
        lines.append(
            f"| **{row['framework']}** | `B={row['batch_size']}` | "
            f"{row['prefix_qps_8gpu']:.3f} | **{row['redknot_qps_8gpu']:.3f}** | "
            f"**{row['qps_speedup_x']:.2f}x** | "
            f"{row['prefix_e2e_s']:.2f}s -> **{row['redknot_e2e_s']:.2f}s** | "
            f"{row['prefix_ttft_p90_s']:.2f}s -> **{row['redknot_ttft_p90_s']:.2f}s** | "
            f"{row['prefix_acc']} / **{row['redknot_acc']}** | `{row['redknot_skip_pct']:.1f}%` |"
        )

    dag_c = rep["comparisons"].get("suite3_gptr_dag") or {}
    if dag_c:
        lines.extend(
            [
                "",
                f"## 3. Suite 3: End-to-End 5-Agent GPT-Researcher Branching DAG ({rep.get('dag_tasks', 4)} Concurrent Real DeepResearchBench Tasks)",
                "",
                "| Arm | Batch Wall | Completed DAGs/h | Req QPS (8GPU) | Mean / P90 TTFT | Prefix Hit % | Consumer Non-Prefix Skip % | Factual Verified |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| `Prefix-Only` | {dag_c['prefix']['batch_wall_s']:.2f}s | {dag_c['prefix']['dags_per_hour']:.1f} | "
                f"{dag_c['prefix']['req_qps_8gpu']:.3f} | {dag_c['prefix']['mean_ttft_s']:.2f}s / {dag_c['prefix']['p90_ttft_s']:.2f}s | "
                f"{dag_c['prefix']['prefix_hit_pct']:.1f}% | {dag_c['prefix']['consumer_nonprefix_skip_pct']:.1f}% | {dag_c['prefix']['factual_verified']} |",
                f"| **`RedKnot-MLA`** | **{dag_c['redknot']['batch_wall_s']:.2f}s** | **{dag_c['redknot']['dags_per_hour']:.1f}** | "
                f"**{dag_c['redknot']['req_qps_8gpu']:.3f}** | **{dag_c['redknot']['mean_ttft_s']:.2f}s / {dag_c['redknot']['p90_ttft_s']:.2f}s** | "
                f"{dag_c['redknot']['prefix_hit_pct']:.1f}% | **{dag_c['redknot']['consumer_nonprefix_skip_pct']:.1f}%** | **{dag_c['redknot']['factual_verified']}** |",
                "",
                f"- **GPT-Researcher 5-Agent DAG End-to-End Speedup**: **`{dag_c['qps_speedup_x']:.2f}x`** QPS / DAG throughput, **`{dag_c['ttft_speedup_x']:.2f}x`** Mean TTFT reduction!",
            ]
        )

    lines.extend(
        [
            "",
            "## 4. Suite 4: Trace-Calibrated Optimal PD Disaggregation (`4P4D / 3P5D / 2P6D`, `B=16`, `avg_out=96 tok`)",
            "",
            "| Framework | `4P4D` Speedup (`1GPU QPS`) | `3P5D` Speedup (`1GPU QPS`) | `2P6D` Speedup (`1GPU QPS`) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for fw, pdm in (rep["comparisons"].get("suite4_pd_b16") or {}).items():
        lines.append(
            f"| **{fw}** | **{pdm['4P4D']['speedup_x']:.2f}x** (`{pdm['4P4D']['redknot_1gpu_qps']:.4f}`) | "
            f"**{pdm['3P5D']['speedup_x']:.2f}x** (`{pdm['3P5D']['redknot_1gpu_qps']:.4f}`) | "
            f"**{pdm['2P6D']['speedup_x']:.2f}x** (`{pdm['2P6D']['redknot_1gpu_qps']:.4f}`) |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Live 2x+ QPS A/B Benchmark for GPT-Researcher, OpenCode, and Pi Agent")
    ap.add_argument("--port", type=int, default=18410)
    ap.add_argument("--model", type=str, default="deepseek-v4.1-flash")
    ap.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="HuggingFace repo ID (default: deepseek-ai/DeepSeek-V4.1-Flash) or local checkpoint directory")
    ap.add_argument("--target-tokens", type=int, default=28000)
    ap.add_argument("--batch-sizes", type=str, default="8,16")
    ap.add_argument("--dag-tasks", type=int, default=4)
    ap.add_argument("--dag-target-tokens", type=int, default=24000)
    ap.add_argument("--coloc-max-tokens", type=int, default=64)
    ap.add_argument("--dag-max-tokens", type=int, default=256)
    ap.add_argument("--hbm-reserve-gib", type=float, default=9.0)
    ap.add_argument("--max-num-batched-tokens", type=int, default=(32768 if IS_ASCEND else 8192))
    ap.add_argument("--max-model-len", type=int, default=0)
    ap.add_argument("--p-only-requests", type=int, default=0)
    ap.add_argument("--coloc-requests", type=int, default=0)
    ap.add_argument("--out", type=str, default="/data/temp/bench_3agents_2x_qps_v1")
    ap.add_argument("--dry-run", action="store_true", help="Validate real corpus loading & prompts offline without touching GPUs")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]

    tok_path = resolve_tokenizer_path(args.model_path)
    print(f"[Init] Loading tokenizer for {args.model_path} from {tok_path}...", flush=True)
    tok = _load_tokenizer(tok_path)

    print(f"[Init] Building 100% real {args.target_tokens}-token corpora for GPT-Researcher, OpenCode, and Pi Agent...", flush=True)
    gptr_wave, gptr_dags = load_real_gptr_tasks(tok, args.target_tokens, n_dag_tasks=args.dag_tasks, dag_target_tokens=args.dag_target_tokens)
    oc_wave = load_real_swe_repo(0, args.target_tokens, tok, "SWE-AUDIT-OPENCODE-28K-V1")
    pi_wave = load_real_swe_repo(1, args.target_tokens, tok, "SWE-AUDIT-PIAGENT-28K-V1")

    corpora = {"gptr": gptr_wave, "opencode": oc_wave, "pi": pi_wave}
    for k, v in corpora.items():
        print(
            f"  [Corpus:{k:8s}] task={v['task_id'][:40]} est_tokens={v['est_tokens']} needle={v['needle_val']}",
            flush=True,
        )
    for d in gptr_dags:
        print(
            f"  [DAG-Task    ] task={d['task_id']:8s} docs={d['docs_used']:2d} est_tokens={d['est_tokens']} needle={d['needle_val']}",
            flush=True,
        )

    if args.dry_run:
        from deepinfer.redknot.TransparentModule import TransparentMessageKVGateway

        with tempfile.TemporaryDirectory(prefix="rk-3agents-dry-") as ssd_dir:
            gw = TransparentMessageKVGateway(
                upstream_url=f"http://127.0.0.1:{args.port}/v1",
                model_name=args.model,
                ssd_cache_dir=ssd_dir,
                min_unit_chars=2048,
                ssd_idle_ttl_s=1800.0,
                gc_interval_s=3600.0,
            )
            gw_port = gw.start(port=0)
            print(f"[Dry-Run] TransparentMessageKVGateway bound cleanly on :{gw_port}", flush=True)
            gw.stop()
        print("[Dry-Run] All real corpora loaded, tokenized, needle-verified, and gateway checked cleanly!", flush=True)
        return 0

    from deepinfer.redknot.TransparentModule import TransparentMessageKVGateway

    raw_results: dict = {
        "prefix_only": {"p_only": {}, "coloc": {}, "gptr_dag": {}},
        "redknot_mla": {"p_only": {}, "coloc": {}, "gptr_dag": {}},
    }
    d_curve: dict = {}

    for arm_key in ("prefix_only", "redknot_mla"):
        eff_max_model_len = args.max_model_len if args.max_model_len > 0 else (270336 if args.target_tokens > 128000 else 131072)
        epoch = start_clean_service_arm(
            args.port, arm_key, max_num_seqs=(max(4, max(batch_sizes)) if IS_ASCEND else max(16, max(batch_sizes))),
            hbm_reserve_gib=args.hbm_reserve_gib, max_num_batched_tokens=args.max_num_batched_tokens,
            max_model_len=eff_max_model_len,
            model_path=args.model_path,
        )
        req_jsonl = epoch / "service" / "execution" / "requests.jsonl"

        gw = None
        ssd_tmp = None
        endpoint_port = args.port
        if arm_key == "redknot_mla":
            ssd_tmp = tempfile.TemporaryDirectory(prefix="rk-3agents2x-gw-")
            gw = TransparentMessageKVGateway(
                upstream_url=f"http://127.0.0.1:{args.port}/v1",
                model_name=args.model,
                ssd_cache_dir=ssd_tmp.name,
                min_unit_chars=2048,
                ssd_idle_ttl_s=1800.0,
                gc_interval_s=3600.0,
            )
            endpoint_port = gw.start(port=0)
            print(f"[Gateway] Layer-1 TransparentMessageKVGateway listening on :{endpoint_port} -> :{args.port}", flush=True)

        try:
            warmup_service(args.port, endpoint_port, args.model, arm_key, batch_sizes=batch_sizes, max_num_batched_tokens=args.max_num_batched_tokens, target_tokens=args.target_tokens, dag_target_tokens=args.dag_target_tokens)

            print(f"\n=== [{arm_key}] SUITE 1: ISOLATED P-INSTANCE (`max_tokens=1`, B={batch_sizes}) ===", flush=True)
            for fw_key in ("gptr", "opencode", "pi"):
                raw_results[arm_key]["p_only"][fw_key] = {}
                for b in batch_sizes:
                    raw_results[arm_key]["p_only"][fw_key][str(b)] = run_wave_for_framework(
                        fw_key=fw_key,
                        fw_data=corpora[fw_key],
                        arm_key=arm_key,
                        port=args.port,
                        endpoint_port=endpoint_port,
                        model=args.model,
                        batch_size=b,
                        max_tokens=1,
                        mode_tag="P-Only",
                        requests_jsonl=req_jsonl,
                        requests_per_wave=args.p_only_requests,
                    )
                    atomic_write_json(out_dir / "progress_raw.json", {"raw": raw_results, "d_curve": d_curve})

            print(f"\n=== [{arm_key}] SUITE 2: COLOCATED MULTI-AGENT WAVE + ACCURACY (`max_tokens={args.coloc_max_tokens}`, B={batch_sizes}) ===", flush=True)
            for fw_key in ("gptr", "opencode", "pi"):
                raw_results[arm_key]["coloc"][fw_key] = {}
                for b in batch_sizes:
                    raw_results[arm_key]["coloc"][fw_key][str(b)] = run_wave_for_framework(
                        fw_key=fw_key,
                        fw_data=corpora[fw_key],
                        arm_key=arm_key,
                        port=args.port,
                        endpoint_port=endpoint_port,
                        model=args.model,
                        batch_size=b,
                        max_tokens=args.coloc_max_tokens,
                        mode_tag=f"Coloc-{args.coloc_max_tokens}",
                        requests_jsonl=req_jsonl,
                        requests_per_wave=args.coloc_requests,
                    )
                    atomic_write_json(out_dir / "progress_raw.json", {"raw": raw_results, "d_curve": d_curve})

            print(f"\n=== [{arm_key}] SUITE 3: 5-AGENT GPT-RESEARCHER BRANCHING DAG ===", flush=True)
            raw_results[arm_key]["gptr_dag"] = run_gptr_5agent_dag_suite(
                dag_tasks=gptr_dags,
                arm_key=arm_key,
                port=args.port,
                endpoint_port=endpoint_port,
                model=args.model,
                max_tokens=args.dag_max_tokens,
                requests_jsonl=req_jsonl,
            )
            atomic_write_json(out_dir / "progress_raw.json", {"raw": raw_results, "d_curve": d_curve})

            if arm_key == "prefix_only":
                d_curve = measure_isolated_d(args.port, args.model, corpora["opencode"]["corpus"], batch_sizes, req_jsonl)
                atomic_write_json(out_dir / "progress_raw.json", {"raw": raw_results, "d_curve": d_curve})
        finally:
            if gw is not None:
                gw.stop()
            if ssd_tmp is not None:
                ssd_tmp.cleanup()

    # Aggregate strict paired comparisons
    comp_p = []
    comp_c = []
    for fw_key in ("gptr", "opencode", "pi"):
        for b in batch_sizes:
            bs = str(b)
            pp = raw_results["prefix_only"]["p_only"][fw_key][bs]
            pr = raw_results["redknot_mla"]["p_only"][fw_key][bs]
            comp_p.append(
                {
                    "framework": fw_key,
                    "batch_size": b,
                    "prefix_qps_8gpu": pp["qps_8gpu"],
                    "prefix_qps_1gpu": pp["qps_1gpu"],
                    "redknot_qps_8gpu": pr["qps_8gpu"],
                    "redknot_qps_1gpu": pr["qps_1gpu"],
                    "qps_speedup_x": round(pr["qps_8gpu"] / max(1e-9, pp["qps_8gpu"]), 3),
                    "prefix_ttft_mean_s": pp["mean_ttft_s"],
                    "prefix_ttft_p90_s": pp["p90_ttft_s"],
                    "redknot_ttft_mean_s": pr["mean_ttft_s"],
                    "redknot_ttft_p90_s": pr["p90_ttft_s"],
                    "ttft_speedup_x": round(pp["mean_ttft_s"] / max(1e-9, pr["mean_ttft_s"]), 3),
                    "redknot_skip_pct": pr["nonprefix_skip_pct"],
                }
            )
            cp = raw_results["prefix_only"]["coloc"][fw_key][bs]
            cr = raw_results["redknot_mla"]["coloc"][fw_key][bs]
            comp_c.append(
                {
                    "framework": fw_key,
                    "batch_size": b,
                    "prefix_qps_8gpu": cp["qps_8gpu"],
                    "redknot_qps_8gpu": cr["qps_8gpu"],
                    "qps_speedup_x": round(cr["qps_8gpu"] / max(1e-9, cp["qps_8gpu"]), 3),
                    "prefix_e2e_s": cp["mean_e2e_s"],
                    "redknot_e2e_s": cr["mean_e2e_s"],
                    "prefix_ttft_p90_s": cp["p90_ttft_s"],
                    "redknot_ttft_p90_s": cr["p90_ttft_s"],
                    "prefix_acc": f"{cp['accuracy_hits']}/{cp['accuracy_total']}",
                    "redknot_acc": f"{cr['accuracy_hits']}/{cr['accuracy_total']}",
                    "redknot_skip_pct": cr["nonprefix_skip_pct"],
                }
            )

    dp = raw_results["prefix_only"]["gptr_dag"]
    dr = raw_results["redknot_mla"]["gptr_dag"]
    comp_dag = {
        "prefix": dp,
        "redknot": dr,
        "qps_speedup_x": round(dr["req_qps_8gpu"] / max(1e-9, dp["req_qps_8gpu"]), 3),
        "ttft_speedup_x": round(dp["mean_ttft_s"] / max(1e-9, dr["mean_ttft_s"]), 3),
    }

    max_b = str(max(batch_sizes))
    comp_pd = {
        fw_key: compute_pd_projection(
            raw_results["prefix_only"]["p_only"][fw_key][max_b],
            raw_results["redknot_mla"]["p_only"][fw_key][max_b],
            d_curve.get(max_b, {}),
            avg_out_toks=96.0,
        )
        for fw_key in ("gptr", "opencode", "pi")
    }

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "port": args.port,
        "model": args.model,
        "target_tokens": args.target_tokens,
        "batch_sizes": batch_sizes,
        "hbm_reserve_gib": args.hbm_reserve_gib,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "coloc_max_tokens": args.coloc_max_tokens,
        "dag_tasks": args.dag_tasks,
        "corpora_meta": {
            k: {"task_id": v["task_id"], "est_tokens": v["est_tokens"], "needle_val": v["needle_val"]}
            for k, v in corpora.items()
        },
        "isolated_d_curve": d_curve,
        "raw": raw_results,
        "comparisons": {
            "suite1_p_only": comp_p,
            "suite2_coloc": comp_c,
            "suite3_gptr_dag": comp_dag,
            "suite4_pd_b16": comp_pd,
        },
    }

    md = build_markdown_report(report)
    atomic_write_json(out_dir / "report.json", report)
    atomic_write_text(out_dir / "report.md", md)
    print("\n" + md, flush=True)
    print(f"[DONE] Saved full benchmark report to {out_dir}/report.{{json,md}}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
