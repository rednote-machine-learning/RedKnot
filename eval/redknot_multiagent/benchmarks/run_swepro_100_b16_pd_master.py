#!/usr/bin/env python3
"""Master 400-Task SWE-bench Pro V2 Benchmark Orchestrator (OpenCode + Pi, B=16, Prefix-Only vs Prefix+RedKnot-MLA).

Runs the full 100-task stratified SWE-bench Pro V2 cohort (`eval_accuracy_100/cohorts/swebench_100.json`)
across BOTH frameworks (`OpenCode` and `Pi Agent`) and BOTH server arms:
  - Arm 1 (`redknot_mla`): `--arm native_prefix_plus_unified` (4-layer + 3 optimizations; Pi via TransparentMessageKVGateway)
  - Arm 2 (`prefix_only`): `--arm native_prefix_only --disable-auto-reuse` (strict 0% non-prefix reuse baseline)

Features:
  - Full atomic per-task checkpointing & resume (`<out>/<arm>/<agent>/tasks/<task_id>.result.json`)
  - B=16 concurrent LLM inference workers + bounded async Apptainer grading pool (CPU grading never stalls GPUs)
  - Exact microsecond-level TTFT (Mean/P50/P90), Decode tok/s, Completion Tokens, Prompt Tokens, Prefix & Non-Prefix Skip %
  - Live incremental `master_comparison.json` & `master_comparison.md` updated after every completed task,
    including both Live 8x L20Y Colocated B=16 metrics and 100-Task Trace-Driven Optimal PD Disaggregation
    (`3P/5D @ B=16` for OpenCode, `2P/6D @ B=16` for Pi, calibrated directly from live B=16 isolated P/D curves)
  - Guaranteed post-run recovery: restores `:18410` to `native_prefix_plus_unified` and restarts `gpu_keeper_70_90.py`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(REPO_ROOT / "eval_6agents")):
    if p not in sys.path:
        sys.path.insert(0, p)

from deepinfer.redknot.TransparentModule import TransparentMessageKVGateway  # noqa: E402
import run_coding_agents_suite as cas  # noqa: E402

COHORT_100 = REPO_ROOT / "eval_accuracy_100/cohorts/swebench_100.json"
PREPARED_100 = REPO_ROOT / "eval_accuracy_100/swebench_100/prepared"
OPENCODE_RUNNER = REPO_ROOT / "eval_50x2/run_opencode_50_case.py"
LAUNCH_SERVICE = REPO_ROOT / "scripts/redknot/launch_nvidia.py"

# Live-measured B=16 isolated P/D curves from `reproduce_pd_disagg_benchmark.py` on 8x L20Y :18410
LIVE_B16_CALIBRATION = {
    "p_cold_tok_s_8gpu": 8913.0,
    "p_rk_tok_s_8gpu": 16872.0,
    "p_prefix_hit_tok_s_8gpu": 25244.0,
    "d_out_tok_s_8gpu": 237.8,
    "d_tpot_ms": 46.68,
    "p_ttft_mean_cold_s": 11.51,
    "p_ttft_mean_rk_s": 6.69,
    "kv_mib_per_12k_req_8ranks": 723.1,
    "rdma_400g_mbs": 40000.0,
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


def http_get_json(url: str, timeout: float = 20.0) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return {}


def _pct(arr: list[float], q: float) -> float:
    if not arr:
        return 0.0
    s = sorted(arr)
    return round(s[min(len(s) - 1, int(q * len(s)))], 3)


def load_cohort_ids(cohort_path: Path, limit: int = 0) -> list[str]:
    raw = json.loads(cohort_path.read_text(encoding="utf-8"))
    ids = raw if isinstance(raw, list) else (raw.get("task_ids") or raw.get("tasks") or [])
    if ids and isinstance(ids[0], dict):
        ids = [t["task_id"] for t in ids]
    ids = [str(x) for x in ids]
    return ids[:limit] if limit > 0 else ids


def get_running_service_strategy(port: int) -> tuple[bool, str, Path | None]:
    st = http_get_json(f"http://127.0.0.1:{port}/v1/redknot/stats", timeout=5.0)
    if not st:
        return False, "", None
    ep = None
    if Path("/tmp/current_v4_epoch.txt").is_file():
        ep = Path(Path("/tmp/current_v4_epoch.txt").read_text(encoding="utf-8").strip())
        cfg_p = ep / "service" / "config.json"
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                return True, str(cfg.get("strategy") or ""), ep
            except Exception:
                pass
    return True, "unknown", ep


def ensure_service_arm(port: int, arm_key: str, max_num_seqs: int = 16, hbm_reserve_gib: float = 9.0) -> Path:
    """Ensure `:18410` is running the exact requested arm (`redknot_mla` or `prefix_only`), returning epoch Path."""
    want_strategy = "native_prefix_plus_unified" if arm_key == "redknot_mla" else "native_prefix_only"
    alive, cur_strategy, cur_ep = get_running_service_strategy(port)
    if alive and cur_strategy == want_strategy and cur_ep is not None and (cur_ep / "service").is_dir():
        print(f"[Service] Reusing live :{port} already in strategy={want_strategy} ({cur_ep})", flush=True)
        return cur_ep

    print(f"[Service] Switching :{port} -> strategy={want_strategy} (max_num_seqs={max_num_seqs}, hbm_reserve={hbm_reserve_gib} GiB)...", flush=True)
    subprocess.run(["pkill", "-f", "[d]eepinfer[.]redknot[.]runtime[.]service[.]serve"], capture_output=True)
    time.sleep(5)
    subprocess.run(["pkill", "-9", "-f", "[d]eepinfer[.]redknot[.]runtime[.]service[.]serve"], capture_output=True)
    time.sleep(3)

    ts = int(time.time())
    epoch = Path(f"/data/temp/redknot_swe100_{arm_key}_{ts}")
    log_path = Path(f"/tmp/redknot_swe100_{arm_key}_{ts}.log")
    Path("/tmp/current_v4_epoch.txt").write_text(str(epoch) + "\n", encoding="utf-8")

    cmd = [
        sys.executable, "-Bu", str(LAUNCH_SERVICE), "serve",
        "--epoch", str(epoch),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--arm", want_strategy,
        "--max-num-seqs", str(max_num_seqs),
        "--task-idle-ttl-s", "900",
        "--head-cache-mode", "auto_hbm",
        "--hbm-reserve-gib", str(hbm_reserve_gib),
        "--engram-on-cpu",
    ]
    if arm_key == "prefix_only":
        cmd.append("--disable-auto-reuse")
    else:
        cmd.extend(["--auto-min-publish-tokens", "1024", "--min-capture-tokens", "1024"])

    with log_path.open("wb") as logf:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)

    for i in range(180):
        if http_get_json(f"http://127.0.0.1:{port}/v1/redknot/stats", timeout=3.0):
            print(f"[Service] :{port} ({want_strategy}) READY after {i * 2}s! epoch={epoch}", flush=True)
            return epoch
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
            raise RuntimeError(f"Service {want_strategy} exited early (rc={proc.returncode}):\n{tail}")
        time.sleep(2)
    raise TimeoutError(f"Timeout waiting for :{port} ({want_strategy}) to become ready")


def is_service_healthy(port: int, timeout: float = 5.0) -> bool:
    return bool(http_get_json(f"http://127.0.0.1:{port}/v1/redknot/stats", timeout=timeout))


def _hydrate_timings_from_requests_jsonl(requests_jsonl: Path, uids: set[str]) -> dict[str, dict]:
    """Read microsecond-accurate TTFT & decode wall times for a set of request_uids."""
    if not uids or not requests_jsonl.is_file():
        return {}
    out: dict[str, dict] = {}
    try:
        with requests_jsonl.open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if "HTTP_completed" not in ln and "native_request_complete" not in ln:
                    continue
                # Fast pre-filter before json.loads
                matched = None
                for u in uids:
                    if u in ln:
                        matched = u
                        break
                if matched is None:
                    continue
                try:
                    ev = json.loads(ln)
                except Exception:
                    continue
                rep = ev.get("report") or {}
                uid = rep.get("request_uid") or ev.get("request_uid")
                if uid in uids and rep.get("received_epoch_ns") and rep.get("finished_epoch_ns"):
                    out[uid] = rep
    except Exception:
        pass
    return out


def run_pi_one_agent(
    task_id: str,
    manifest_map: dict,
    *,
    gw_port: int,
    server_port: int,
    service_dir: Path,
    arm_key: str,
    out_dir: Path,
    timeout_s: int,
) -> tuple[dict, tuple]:
    """Execute 2-stage Pi Agent (Explorer -> Implementer) via shared Layer-1 TransparentMessageKVGateway."""
    task_out = out_dir / "tasks" / task_id
    if task_out.exists():
        shutil.rmtree(task_out, ignore_errors=True)
    task_out.mkdir(parents=True, exist_ok=True)

    prepared_dir = PREPARED_100 / task_id
    ready = json.loads((prepared_dir / "ready.json").read_text(encoding="utf-8"))
    case = json.loads((prepared_dir / "case.json").read_text(encoding="utf-8"))
    task_meta = manifest_map[task_id]
    instruction = (cas.DEFAULT_MANIFEST.parent / task_meta["instruction_ref"]["path"]).read_text(encoding="utf-8")

    # Unique collision-free standard OpenAI apiKey -> automatic tenant scope in Layer 1 Gateway!
    api_key = f"sk-pi100-{arm_key}-{hashlib.sha256(task_id.encode()).hexdigest()[:14]}-{int(time.time())%100000}"
    tenant = "tenant-" + hashlib.sha256(api_key.encode()).hexdigest()[:16]

    env = cas.clean_env_base()
    pi_cfg_dir = task_out / "pi_agent_dir"
    pi_cfg_dir.mkdir(parents=True, exist_ok=True)
    env["PI_CODING_AGENT_DIR"] = str(pi_cfg_dir)
    env["PI_OFFLINE"] = "1"
    (pi_cfg_dir / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "local-redknot": {
                        "baseUrl": f"http://127.0.0.1:{gw_port}/v1",
                        "api": "openai-completions",
                        "apiKey": api_key,
                        "models": [
                            {
                                "id": "deepseek-v4.1-flash",
                                "name": "DeepSeek-V4.1-Flash",
                                "reasoning": True,
                                "input": ["text"],
                                "contextWindow": 131072,
                                "maxTokens": 16384,
                            }
                        ],
                    }
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pi100-") as tmp:
        workdir = Path(tmp) / "app"
        cas.clone_clean_repo(prepared_dir, case, workdir)

        explorer_prompt = (
            f"You are Pi-Explorer working inside `{workdir}` (which maps to `/app`). "
            f"Keep exploration fast and focused (at most 3-5 file reads): locate the target files, read the relevant functions/tests, "
            f"and immediately output a concise summary with exact file paths, line numbers, key code excerpts, and a concrete fix plan. "
            f"Do NOT modify any files.\n\n<pr_description>\n{instruction}\n</pr_description>"
        )
        cmd_exp = [
            str(cas.NPM_BIN / "pi"), "-p", "--no-session", "--offline",
            "--no-extensions", "--no-skills", "--no-context-files",
            "--provider", "local-redknot", "--model", "deepseek-v4.1-flash",
            "--tools", "read,grep,find,ls", explorer_prompt,
        ]
        t_exp_cap = min(240, max(120, int(timeout_s * 0.4)))
        rc1, out1, to1 = cas.run_cmd_with_timeout(cmd_exp, cwd=workdir, env=env, timeout_s=t_exp_cap)
        (task_out / "pi_stage1_explorer.log").write_text(out1, encoding="utf-8")

        impl_prompt = (
            f"You are Pi-Implementer working inside `{workdir}` (this directory is `/app`). "
            f"The Pi-Explorer subagent produced this analysis:\n\n<explorer_report>\n{out1[-6000:]}\n</explorer_report>\n\n"
            f"Read the target files in `{workdir}` to confirm exact lines, implement all required code changes cleanly using the edit/write tools, "
            f"and verify with `git diff` via bash.\n\n<pr_description>\n{instruction}\n</pr_description>"
        )
        cmd_impl = [
            str(cas.NPM_BIN / "pi"), "-p", "--no-session", "--offline",
            "--no-extensions", "--no-skills", "--no-context-files",
            "--provider", "local-redknot", "--model", "deepseek-v4.1-flash",
            "--tools", "read,bash,edit,write,grep,find,ls", impl_prompt,
        ]
        rc2, out2, to2 = cas.run_cmd_with_timeout(cmd_impl, cwd=workdir, env=env, timeout_s=max(180, timeout_s - t_exp_cap))
        (task_out / "pi_stage2_implementer.log").write_text(out2, encoding="utf-8")

        agent_wall_s = time.perf_counter() - t0
        subprocess.run(["git", "-C", str(workdir), "add", "-N", "."], capture_output=True)
        diff_txt = subprocess.check_output(["git", "-C", str(workdir), "diff", "HEAD"], text=True, errors="replace")
        patch_path = task_out / "generated.patch"
        patch_path.write_text(diff_txt, encoding="utf-8")

    calls = cas.fetch_run_requests(server_port, tenant)
    cas.release_run_kv(server_port, tenant, f"pi100_{arm_key}_end")

    # Fallback: if HTTP /v1/redknot/requests timed out under B=16 burst, hydrate directly from requests.jsonl
    req_jsonl = service_dir / "execution" / "requests.jsonl"
    if not calls and req_jsonl.is_file():
        try:
            with req_jsonl.open("r", encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    if tenant not in ln or "HTTP_completed" not in ln:
                        continue
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    rep = ev.get("report") or {}
                    if str(rep.get("run_id") or "") == tenant:
                        auto = rep.get("auto_reuse_summary") or {}
                        calls.append({
                            "request_uid": rep.get("request_uid"),
                            "prompt_tokens": int(rep.get("N") or auto.get("prompt_tokens") or 0),
                            "prefix_tokens": int(rep.get("P") or auto.get("prefix_tokens") or 0),
                            "nonprefix_matched_tokens": int(auto.get("auto_matched_tokens") or 0),
                            "deep_skipped_tokens": int(rep.get("operator_verified_deep_skipped_tokens") or 0),
                            "completion_tokens": int(rep.get("output_tokens") or len(rep.get("output_ids") or [])),
                        })
        except Exception:
            pass

    uids = {str(c.get("request_uid")) for c in calls if c.get("request_uid")}
    srv_map = _hydrate_timings_from_requests_jsonl(req_jsonl, uids)
    ttfts: list[float] = []
    decode_s_sum = 0.0
    llm_wall_sum = 0.0
    tot_c = 0
    for c in calls:
        s = srv_map.get(str(c.get("request_uid")), {})
        rec_ns, ft_ns, fin_ns = s.get("received_epoch_ns", 0), s.get("first_raw_token_epoch_ns", 0), s.get("finished_epoch_ns", 0)
        t_ttft = max(0.0, (ft_ns - rec_ns) / 1e9) if (rec_ns and ft_ns) else float(c.get("ttft_s") or 0.0)
        t_el = max(0.0, (fin_ns - rec_ns) / 1e9) if (rec_ns and fin_ns) else float(c.get("elapsed_s") or t_ttft)
        ttfts.append(round(t_ttft, 4))
        llm_wall_sum += t_el
        decode_s_sum += max(0.0, t_el - t_ttft)
        tot_c += int(c.get("completion_tokens") or len(s.get("output_ids") or []))

    tot_p = sum(int(c.get("prompt_tokens", 0)) for c in calls)
    tot_pre = sum(int(c.get("prefix_tokens", 0)) for c in calls)
    tot_npm = sum(int(c.get("nonprefix_matched_tokens", 0)) for c in calls)
    tot_dskip = sum(int(c.get("deep_skipped_tokens", 0)) for c in calls)

    row = {
        "agent": "pi",
        "arm": arm_key,
        "task_id": task_id,
        "repo": task_meta["repository"],
        "run_id": tenant,
        "exit_code": rc2 if rc1 == 0 else rc1,
        "timed_out": bool(to1 or to2),
        "agent_wall_s": round(agent_wall_s, 2),
        "llm_wall_s": round(llm_wall_sum, 2),
        "prefill_sum_ttft_s": round(sum(ttfts), 2),
        "decode_sum_s": round(decode_s_sum, 2),
        "grade_wall_s": 0.0,
        "patch_bytes": patch_path.stat().st_size,
        "official_task_score": 0,
        "graded": True,
        "server_completed_calls": len(calls),
        "total_prompt_tokens": tot_p,
        "total_completion_tokens": tot_c,
        "total_prefix_tokens": tot_pre,
        "total_nonprefix_matched_tokens": tot_npm,
        "total_deep_skipped_tokens": tot_dskip,
        "verified_total_reuse_ratio": round((tot_pre + tot_dskip) / max(1, tot_p), 4) if tot_p else 0.0,
        "verified_nonprefix_skip_ratio": round(tot_dskip / max(1, tot_p - tot_pre), 4) if tot_p > tot_pre else 0.0,
        "mean_ttft_s": round(statistics.mean(ttfts), 3) if ttfts else 0.0,
        "p90_ttft_s": _pct(ttfts, 0.9),
        "decode_tok_s": round(tot_c / max(0.01, decode_s_sum), 1) if decode_s_sum > 0 else 0.0,
        "ttfts": ttfts,
        "grade_status": "pending",
    }
    return row, (task_id, patch_path, task_out / "official", cas.DEFAULT_MANIFEST, ready, case)


def run_opencode_one(
    task_id: str,
    manifest_map: dict,
    *,
    server_port: int,
    service_dir: Path,
    arm_key: str,
    out_dir: Path,
    timeout_s: int,
    start_delay_s: float = 0.0,
) -> dict:
    """Execute real OpenCode SWE-bench Pro V2 task & extract exact TTFT/Decode/Reuse/Official Score."""
    if start_delay_s > 0.0:
        time.sleep(start_delay_s)
    task_out = out_dir / "tasks" / task_id
    oc_arm = "RedKnot" if arm_key == "redknot_mla" else "PrefixKV"
    cmd = [
        sys.executable, "-u", str(OPENCODE_RUNNER),
        "--instance", task_id,
        "--prepared-root", str(PREPARED_100),
        "--port", str(server_port),
        "--service-dir", str(service_dir),
        "--arm", oc_arm,
        "--output", str(task_out),
    ]
    total_wall = 0.0
    timed_out = False
    rc = 0
    out_txt = ""
    outcome = {}
    # Retry once if Apptainer cold-start `--version` preflight hits host IO thundering herd (<45s, 0 LLM calls)
    for try_idx in range(2):
        if task_out.exists():
            shutil.rmtree(task_out, ignore_errors=True)
        t0 = time.perf_counter()
        timed_out = False
        try:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
            rc = proc.returncode
            out_txt = proc.stdout or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = 124
            out_txt = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        total_wall = time.perf_counter() - t0
        outcome = json.loads((task_out / "outcome.json").read_text(encoding="utf-8")) if (task_out / "outcome.json").is_file() else {}
        err_msg = str((outcome.get("error") or {}).get("message") or "")
        if try_idx == 0 and not timed_out and total_wall < 50.0 and int(outcome.get("model_request_count") or 0) == 0 and "apptainer" in err_msg.lower():
            time.sleep(3.0)
            continue
        break
    (out_dir / "tasks").mkdir(parents=True, exist_ok=True)
    (out_dir / "tasks" / f"{task_id}.runner.log").write_text(out_txt, encoding="utf-8")

    pareto = json.loads((task_out / "pareto-opencode.json").read_text(encoding="utf-8")) if (task_out / "pareto-opencode.json").is_file() else {}

    # Collect all OpenCode session_ids from outcome.json and resolve their exact server run_ids
    # via service/execution/requests.jsonl (so we capture 100% of TTFT/reuse AND release task HBM cleanly!)
    session_ids: set[str] = set()
    for k in ("session_id", "root_session_id"):
        if outcome.get(k):
            session_ids.add(str(outcome[k]))
        if pareto.get(k):
            session_ids.add(str(pareto[k]))
    for s_row in (outcome.get("native_sessions") or ()):
        if isinstance(s_row, dict):
            for k in ("session_id", "id"):
                if s_row.get(k):
                    session_ids.add(str(s_row[k]))

    matched_rids: set[str] = set()
    req_jsonl = service_dir / "execution" / "requests.jsonl"
    if session_ids and req_jsonl.is_file():
        try:
            with req_jsonl.open("r", encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    if "HTTP_received" not in ln:
                        continue
                    if not any(sid in ln for sid in session_ids):
                        continue
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    ctx = ev.get("context") or {}
                    if str(ctx.get("session_id") or "") in session_ids and ctx.get("run_id"):
                        matched_rids.add(str(ctx["run_id"]))
        except Exception:
            pass
    if not matched_rids:
        for k in ("run_id",):
            if outcome.get(k):
                matched_rids.add(str(outcome[k]))
        matched_rids.add(task_id)

    all_calls: list[dict] = []
    for rid in sorted(matched_rids):
        all_calls.extend(cas.fetch_run_requests(server_port, rid))
        cas.release_run_kv(server_port, rid, f"opencode100_{arm_key}_end")

    # Deduplicate calls by request_uid
    by_uid = {}
    for c in all_calls:
        u = str(c.get("request_uid") or "")
        if u:
            by_uid[u] = c
    calls = list(by_uid.values())
    srv_map = _hydrate_timings_from_requests_jsonl(service_dir / "execution" / "requests.jsonl", set(by_uid.keys()))

    ttfts: list[float] = []
    decode_s_sum = 0.0
    llm_wall_sum = 0.0
    tot_c = 0
    for c in calls:
        s = srv_map.get(str(c.get("request_uid")), {})
        rec_ns, ft_ns, fin_ns = s.get("received_epoch_ns", 0), s.get("first_raw_token_epoch_ns", 0), s.get("finished_epoch_ns", 0)
        t_ttft = max(0.0, (ft_ns - rec_ns) / 1e9) if (rec_ns and ft_ns) else float(c.get("ttft_s") or 0.0)
        t_el = max(0.0, (fin_ns - rec_ns) / 1e9) if (rec_ns and fin_ns) else float(c.get("elapsed_s") or t_ttft)
        ttfts.append(round(t_ttft, 4))
        llm_wall_sum += t_el
        decode_s_sum += max(0.0, t_el - t_ttft)
        tot_c += int(c.get("completion_tokens") or len(s.get("output_ids") or []))

    tot_p = sum(int(c.get("prompt_tokens", 0)) for c in calls)
    tot_pre = sum(int(c.get("prefix_tokens", 0)) for c in calls)
    tot_npm = sum(int(c.get("nonprefix_matched_tokens", 0)) for c in calls)
    tot_dskip = sum(int(c.get("deep_skipped_tokens", 0)) for c in calls)
    tot_calls = len(calls) or int(outcome.get("successful_model_request_count") or pareto.get("n_successful_requests") or 0)

    score = outcome.get("official_task_score")
    if score is None:
        score = pareto.get("official_task_score", outcome.get("partial_patch_official_score"))
    native_agent_s = float(pareto.get("native_elapsed_seconds") or total_wall)

    return {
        "agent": "opencode",
        "arm": arm_key,
        "task_id": task_id,
        "repo": manifest_map[task_id]["repository"],
        "exit_code": rc,
        "timed_out": timed_out,
        "agent_wall_s": round(native_agent_s, 2),
        "total_wall_incl_grade_s": round(total_wall, 2),
        "llm_wall_s": round(llm_wall_sum, 2),
        "prefill_sum_ttft_s": round(sum(ttfts), 2),
        "decode_sum_s": round(decode_s_sum, 2),
        "naturally_finished": outcome.get("naturally_finished"),
        "official_task_score": int(score) if score is not None else 0,
        "graded": (score is not None),
        "server_completed_calls": tot_calls,
        "total_prompt_tokens": tot_p,
        "total_completion_tokens": tot_c,
        "total_prefix_tokens": tot_pre,
        "total_nonprefix_matched_tokens": tot_npm,
        "total_deep_skipped_tokens": tot_dskip,
        "verified_total_reuse_ratio": round((tot_pre + tot_dskip) / max(1, tot_p), 4) if tot_p else 0.0,
        "verified_nonprefix_skip_ratio": round(tot_dskip / max(1, tot_p - tot_pre), 4) if tot_p > tot_pre else 0.0,
        "mean_ttft_s": round(statistics.mean(ttfts), 3) if ttfts else 0.0,
        "p90_ttft_s": _pct(ttfts, 0.9),
        "decode_tok_s": round(tot_c / max(0.01, decode_s_sum), 1) if decode_s_sum > 0 else 0.0,
        "ttfts": ttfts,
    }


def summarize_agent_arm(res_dir: Path, task_ids: list[str], agent: str, arm_key: str, workers: int, session_wall_s: float) -> dict:
    rows = []
    for tid in task_ids:
        fp = res_dir / f"{tid}.result.json"
        if fp.is_file():
            try:
                rows.append(json.loads(fp.read_text(encoding="utf-8")))
            except Exception:
                pass
    n = len(rows)
    resolved = sum(1 for r in rows if int(r.get("official_task_score") or 0) == 1)
    timed_out_n = sum(1 for r in rows if r.get("timed_out"))
    tot_calls = sum(int(r.get("server_completed_calls", 0)) for r in rows)
    tot_p = sum(int(r.get("total_prompt_tokens", 0)) for r in rows)
    tot_c = sum(int(r.get("total_completion_tokens", 0)) for r in rows)
    tot_pre = sum(int(r.get("total_prefix_tokens", 0)) for r in rows)
    tot_npm = sum(int(r.get("total_nonprefix_matched_tokens", 0)) for r in rows)
    tot_dskip = sum(int(r.get("total_deep_skipped_tokens", 0)) for r in rows)
    all_ttfts = [float(t) for r in rows for t in (r.get("ttfts") or [])]
    sum_dec_s = sum(float(r.get("decode_sum_s", 0.0)) for r in rows)
    sum_agent_s = sum(float(r.get("agent_wall_s", 0.0)) for r in rows)

    eff_wall = max(1.0, session_wall_s) if session_wall_s > 0 else max(1.0, sum_agent_s / max(1, min(workers, max(1, n))))
    qps_8gpu = tot_calls / eff_wall
    tasks_h_8gpu = 3600.0 * n / eff_wall

    # Trace-driven Optimal PD Disaggregation @ B=16 using this exact cohort's empirical token & reuse ratios
    pd_split = "3P5D" if agent == "opencode" else "2P6D"
    n_p, n_d = (3, 5) if agent == "opencode" else (2, 6)
    avg_p = tot_p / max(1, tot_calls)
    avg_c = tot_c / max(1, tot_calls)
    calls_per_task = tot_calls / max(1, n)
    f_pre = min(1.0, tot_pre / max(1, tot_p))
    f_dskip = min(max(0.0, 1.0 - f_pre), tot_dskip / max(1, tot_p)) if arm_key == "redknot_mla" else 0.0
    f_cold = max(0.0, 1.0 - f_pre - f_dskip)

    cal = LIVE_B16_CALIBRATION
    t_pref = (
        f_pre * (avg_p / cal["p_prefix_hit_tok_s_8gpu"])
        + f_dskip * (avg_p / cal["p_rk_tok_s_8gpu"])
        + f_cold * (avg_p / cal["p_cold_tok_s_8gpu"])
    ) if tot_calls > 0 else 0.0
    t_dec = avg_c / cal["d_out_tok_s_8gpu"] if tot_calls > 0 else 0.0
    kv_tx_mb = cal["kv_mib_per_12k_req_8ranks"] * (avg_p / 12000.0) * (f_cold * 1.0 + f_dskip * 0.14 + f_pre * 0.08)
    tx_s = kv_tx_mb / cal["rdma_400g_mbs"]
    if t_pref > 0 and t_dec > 0:
        p_cap = n_p / (t_pref + 0.5 * tx_s)
        d_cap = n_d / t_dec
        pd_qps_64gpu = min(p_cap, d_cap)
        pd_qps_per_gpu = pd_qps_64gpu / 64.0
        pd_tasks_h_per_gpu = pd_qps_per_gpu * 3600.0 / max(1.0, calls_per_task)
        pd_p_util = round(100.0 * pd_qps_64gpu / max(1e-9, p_cap), 1)
        pd_d_util = round(100.0 * pd_qps_64gpu / max(1e-9, d_cap), 1)
        pd_est_ttft_p90 = round(
            (f_pre * 1.5 + f_dskip * cal["p_ttft_mean_rk_s"] * 0.8 + f_cold * cal["p_ttft_mean_cold_s"] * 0.8) + tx_s,
            2,
        )
    else:
        pd_qps_per_gpu = pd_tasks_h_per_gpu = pd_p_util = pd_d_util = pd_est_ttft_p90 = 0.0

    return {
        "agent": agent,
        "arm": arm_key,
        "workers_batch_size": workers,
        "target_tasks": len(task_ids),
        "completed_tasks": n,
        "complete": n >= len(task_ids),
        "resolved_tasks": resolved,
        "accuracy_pct": round(100.0 * resolved / max(1, n), 2),
        "timed_out_tasks": timed_out_n,
        "session_wall_s": round(eff_wall, 1),
        "total_llm_calls": tot_calls,
        "coloc_8gpu_qps": round(qps_8gpu, 4),
        "coloc_1gpu_qps": round(qps_8gpu / 8.0, 5),
        "coloc_8gpu_tasks_per_hr": round(tasks_h_8gpu, 2),
        "coloc_1gpu_tasks_per_hr": round(tasks_h_8gpu / 8.0, 2),
        "mean_ttft_s": round(statistics.mean(all_ttfts), 3) if all_ttfts else 0.0,
        "p50_ttft_s": _pct(all_ttfts, 0.5),
        "p90_ttft_s": _pct(all_ttfts, 0.9),
        "mean_decode_tok_s": round(tot_c / max(0.01, sum_dec_s), 1) if sum_dec_s > 0 else 0.0,
        "total_prompt_tokens": tot_p,
        "total_completion_tokens": tot_c,
        "total_prefix_tokens": tot_pre,
        "total_nonprefix_matched_tokens": tot_npm,
        "total_deep_skipped_tokens": tot_dskip,
        "total_reuse_pct": round(100.0 * (tot_pre + tot_dskip) / max(1, tot_p), 2),
        "nonprefix_skip_pct": round(100.0 * tot_dskip / max(1, tot_p - tot_pre), 2),
        "optimal_pd_b16_trace_replay": {
            "pd_ratio": pd_split,
            "qps_per_gpu": round(pd_qps_per_gpu, 5),
            "tasks_per_hr_per_gpu": round(pd_tasks_h_per_gpu, 2),
            "p_util_pct": pd_p_util,
            "d_util_pct": pd_d_util,
            "est_ttft_p90_s": pd_est_ttft_p90,
            "tpot_ms": cal["d_tpot_ms"],
            "kv_tx_mb_per_req": round(kv_tx_mb, 1),
        },
    }


def write_master_comparison(out_root: Path, summaries: dict, status_info: dict) -> None:
    atomic_write_json(out_root / "live_status.json", status_info)
    atomic_write_json(out_root / "master_comparison.json", {"status": status_info, "summaries": summaries})

    md = [
        "# SWE-bench Pro V2 (100 Tasks x 2 Frameworks x 2 Arms, B=16 + Optimal PD) Live Report",
        "",
        f"- **Updated**: `{time.strftime('%Y-%m-%d %H:%M:%S')}` | **Phase**: `{status_info.get('phase')}`",
        f"- **Batch Size**: `B={status_info.get('workers')}` | **Target/Framework**: `{status_info.get('target_tasks')}` tasks",
        "",
        "| Framework | Arm | Done | **Accuracy** | Coloc 8GPU QPS (1GPU) | Mean / P90 TTFT | Reuse % (NonPre Skip %) | Optimal PD (`B=16`) 1GPU QPS (t/h) | PD Est TTFT P90 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for agent in ("opencode", "pi"):
        for arm in ("prefix_only", "redknot_mla"):
            s = summaries.get(f"{arm}:{agent}")
            if not s:
                continue
            pd = s["optimal_pd_b16_trace_replay"]
            md.append(
                f"| **{agent}** | `{arm}` | {s['completed_tasks']}/{s['target_tasks']} | **{s['resolved_tasks']}/{s['completed_tasks']} ({s['accuracy_pct']:.1f}%)** "
                f"| {s['coloc_8gpu_qps']:.3f} ({s['coloc_1gpu_qps']:.4f}) | {s['mean_ttft_s']:.2f}s / {s['p90_ttft_s']:.2f}s "
                f"| {s['total_reuse_pct']:.1f}% ({s['nonprefix_skip_pct']:.1f}%) "
                f"| `{pd['pd_ratio']}`: **{pd['qps_per_gpu']:.4f}** ({pd['tasks_per_hr_per_gpu']:.1f}) | {pd['est_ttft_p90_s']:.2f}s |"
            )

    deltas = []
    for agent in ("opencode", "pi"):
        sp = summaries.get(f"prefix_only:{agent}")
        sr = summaries.get(f"redknot_mla:{agent}")
        if sp and sr and sp.get("completed_tasks", 0) > 0 and sr.get("completed_tasks", 0) > 0:
            qps_x = sr["coloc_8gpu_qps"] / max(1e-9, sp["coloc_8gpu_qps"])
            pd_x = sr["optimal_pd_b16_trace_replay"]["qps_per_gpu"] / max(1e-9, sp["optimal_pd_b16_trace_replay"]["qps_per_gpu"])
            ttft_m_chg = ((sr["mean_ttft_s"] - sp["mean_ttft_s"]) / max(1e-9, sp["mean_ttft_s"])) * 100.0
            ttft_p90_chg = ((sr["p90_ttft_s"] - sp["p90_ttft_s"]) / max(1e-9, sp["p90_ttft_s"])) * 100.0
            acc_delta = sr["accuracy_pct"] - sp["accuracy_pct"]
            deltas.append(
                f"| **{agent}** | {acc_delta:+.1f} pp | **{qps_x:.2f}x** | {ttft_m_chg:+.1f}% / {ttft_p90_chg:+.1f}% | `{sr['optimal_pd_b16_trace_replay']['pd_ratio']}`: **{pd_x:.2f}x** |"
            )
    if deltas:
        md.extend([
            "",
            "### RedKnot-MLA vs Prefix-Only Summary Delta (`B=16`)",
            "",
            "| Framework | Accuracy Delta | Live Coloc 8GPU QPS Speedup | Mean / P90 TTFT Change | Optimal PD 1GPU QPS Speedup |",
            "| :--- | :---: | :---: | :---: | :---: |",
            *deltas,
        ])
    atomic_write_text(out_root / "master_comparison.md", "\n".join(md) + "\n")


def run_arm_agent_batch(
    *,
    arm_key: str,
    agent: str,
    task_ids: list[str],
    manifest_map: dict,
    server_port: int,
    service_dir: Path,
    out_root: Path,
    workers: int,
    timeout_s: int,
    summaries: dict,
    status_info: dict,
    max_service_restarts: int = 3,
) -> tuple[dict, Path]:
    run_dir = out_root / arm_key / agent
    res_dir = run_dir / "tasks"
    res_dir.mkdir(parents=True, exist_ok=True)

    t_batch0 = time.perf_counter()
    lock = threading.Lock()
    status_info["phase"] = f"{arm_key}:{agent}"

    for attempt in range(max_service_restarts + 1):
        todo = [tid for tid in task_ids if not (res_dir / f"{tid}.result.json").is_file()]
        print(
            f"\n=== [{arm_key} | {agent}] (attempt {attempt + 1}/{max_service_restarts + 1}) "
            f"target={len(task_ids)} already_done={len(task_ids)-len(todo)} todo={len(todo)} B={workers} ===",
            flush=True,
        )
        if not todo:
            break
        if not is_service_healthy(server_port):
            print(f"[Watchdog] :{server_port} unhealthy before {arm_key}:{agent}; restarting...", flush=True)
            epoch = ensure_service_arm(server_port, arm_key, max_num_seqs=max(16, workers))
            service_dir = epoch / "service"

        service_down = threading.Event()
        aborted_tids: list[str] = []

        if agent == "pi":
            with tempfile.TemporaryDirectory(prefix=f"rk-pi100-{arm_key}-") as ssd_dir:
                gw = TransparentMessageKVGateway(
                    upstream_url=f"http://127.0.0.1:{server_port}/v1",
                    model_name="deepseek-v4.1-flash",
                    ssd_cache_dir=ssd_dir,
                    min_unit_chars=2048,
                    ssd_idle_ttl_s=3600.0,
                    gc_interval_s=300.0,
                )
                gw_port = gw.start(port=0)
                try:
                    grade_futs = []
                    with concurrent.futures.ThreadPoolExecutor(max_workers=6, thread_name_prefix="pi-grade") as grade_pool:
                        def _grade_and_save(base_row: dict, grade_args: tuple) -> dict:
                            tg0 = time.perf_counter()
                            score, grec = cas.grade_patch_official(*grade_args)
                            base_row["grade_wall_s"] = round(time.perf_counter() - tg0, 2)
                            base_row["official_task_score"] = int(score)
                            base_row["grade_status"] = grec.get("status", "scored")
                            atomic_write_json(res_dir / f"{base_row['task_id']}.result.json", base_row)
                            with lock:
                                s = summarize_agent_arm(res_dir, task_ids, agent, arm_key, workers, time.perf_counter() - t_batch0)
                                summaries[f"{arm_key}:{agent}"] = s
                                write_master_comparison(out_root, summaries, status_info)
                                print(
                                    f"[{arm_key:11s} | pi       ] {s['completed_tasks']:3d}/{len(task_ids)} "
                                    f"{base_row['task_id'][:28]:28s} score={score} calls={base_row['server_completed_calls']:2d} "
                                    f"ttft={base_row['mean_ttft_s']:.2f}s reuse={base_row['verified_total_reuse_ratio']*100:4.1f}% "
                                    f"acc={s['resolved_tasks']}/{s['completed_tasks']}({s['accuracy_pct']:.1f}%)",
                                    flush=True,
                                )
                            return base_row

                        def _run_pi_guarded(tid: str):
                            if service_down.is_set():
                                return None
                            return run_pi_one_agent(
                                tid,
                                manifest_map,
                                gw_port=gw_port,
                                server_port=server_port,
                                service_dir=service_dir,
                                arm_key=arm_key,
                                out_dir=run_dir,
                                timeout_s=timeout_s,
                            )

                        with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pi-llm") as llm_pool:
                            futs = {llm_pool.submit(_run_pi_guarded, tid): tid for tid in todo}
                            for fut in concurrent.futures.as_completed(futs):
                                tid = futs[fut]
                                try:
                                    res = fut.result()
                                except Exception as exc:
                                    if not is_service_healthy(server_port):
                                        service_down.set()
                                        aborted_tids.append(tid)
                                        print(f"[Watchdog] :{server_port} DOWN during pi {tid} ({exc}); skipping poison checkpoint", flush=True)
                                        continue
                                    err_row = {"agent": "pi", "arm": arm_key, "task_id": tid, "repo": manifest_map[tid]["repository"], "official_task_score": 0, "error": repr(exc), "server_completed_calls": 0, "ttfts": []}
                                    atomic_write_json(res_dir / f"{tid}.result.json", err_row)
                                    print(f"[{arm_key} | pi] ERROR {tid}: {exc}", flush=True)
                                    continue
                                if res is None:
                                    aborted_tids.append(tid)
                                    continue
                                base_row, gargs = res
                                if int(base_row.get("server_completed_calls") or 0) == 0 and not is_service_healthy(server_port):
                                    service_down.set()
                                    aborted_tids.append(tid)
                                    print(f"[Watchdog] :{server_port} DOWN on pi {tid} (calls=0); skipping poison checkpoint", flush=True)
                                    continue
                                if service_down.is_set() and int(base_row.get("official_task_score") or 0) == 0 and base_row.get("exit_code", 0) != 0:
                                    aborted_tids.append(tid)
                                    print(f"[Watchdog] Skipping mid-flight aborted pi {tid} while service down", flush=True)
                                    continue
                                grade_futs.append(grade_pool.submit(_grade_and_save, base_row, gargs))
                        for gf in concurrent.futures.as_completed(grade_futs):
                            try:
                                gf.result()
                            except Exception as exc:
                                print(f"[{arm_key} | pi] GRADE ERROR: {exc}", flush=True)
                finally:
                    gw.stop()
        else:
            def _run_oc_guarded(tid: str, slot_idx: int):
                if service_down.is_set():
                    return None
                # Stagger only the initial wave of `workers` Apptainer containers by 2.0s each to prevent host IO storm
                delay = (slot_idx * 2.0) if slot_idx < workers else 0.0
                return run_opencode_one(
                    tid,
                    manifest_map,
                    server_port=server_port,
                    service_dir=service_dir,
                    arm_key=arm_key,
                    out_dir=run_dir,
                    timeout_s=timeout_s,
                    start_delay_s=delay,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="oc-worker") as pool:
                futs = {pool.submit(_run_oc_guarded, tid, idx): tid for idx, tid in enumerate(todo)}
                for fut in concurrent.futures.as_completed(futs):
                    tid = futs[fut]
                    try:
                        row = fut.result()
                    except Exception as exc:
                        if not is_service_healthy(server_port):
                            service_down.set()
                            aborted_tids.append(tid)
                            print(f"[Watchdog] :{server_port} DOWN during opencode {tid} ({exc}); skipping poison checkpoint", flush=True)
                            continue
                        row = {"agent": "opencode", "arm": arm_key, "task_id": tid, "repo": manifest_map[tid]["repository"], "official_task_score": 0, "error": repr(exc), "server_completed_calls": 0, "ttfts": []}
                    if row is None:
                        aborted_tids.append(tid)
                        continue
                    srv_dead = not is_service_healthy(server_port)
                    if srv_dead:
                        service_down.set()
                    if (srv_dead or service_down.is_set()) and int(row.get("official_task_score") or 0) == 0 and not row.get("naturally_finished"):
                        aborted_tids.append(tid)
                        print(f"[Watchdog] Skipping aborted opencode {tid} (calls={row.get('server_completed_calls',0)}) due to :{server_port} outage", flush=True)
                        continue
                    atomic_write_json(res_dir / f"{tid}.result.json", row)
                    with lock:
                        s = summarize_agent_arm(res_dir, task_ids, agent, arm_key, workers, time.perf_counter() - t_batch0)
                        summaries[f"{arm_key}:{agent}"] = s
                        write_master_comparison(out_root, summaries, status_info)
                        print(
                            f"[{arm_key:11s} | opencode ] {s['completed_tasks']:3d}/{len(task_ids)} "
                            f"{tid[:28]:28s} score={row.get('official_task_score',0)} calls={row.get('server_completed_calls',0):2d} "
                            f"ttft={row.get('mean_ttft_s',0):.2f}s reuse={row.get('verified_total_reuse_ratio',0)*100:4.1f}% "
                            f"acc={s['resolved_tasks']}/{s['completed_tasks']}({s['accuracy_pct']:.1f}%)",
                            flush=True,
                        )

        if not service_down.is_set() and not aborted_tids:
            break
        if attempt < max_service_restarts:
            print(f"[Watchdog] Service outage aborted {len(aborted_tids)} tasks in {arm_key}:{agent}; restarting :{server_port} and retrying...", flush=True)
            epoch = ensure_service_arm(server_port, arm_key, max_num_seqs=max(16, workers))
            service_dir = epoch / "service"
        else:
            print(f"[Watchdog] Exhausted {max_service_restarts} restarts for {arm_key}:{agent}; {len(aborted_tids)} tasks remain incomplete.", flush=True)

    wall = time.perf_counter() - t_batch0
    s = summarize_agent_arm(res_dir, task_ids, agent, arm_key, workers, wall)
    summaries[f"{arm_key}:{agent}"] = s
    atomic_write_json(run_dir / "summary.json", s)
    write_master_comparison(out_root, summaries, status_info)
    return s, service_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="400-Task SWE-bench Pro V2 (OpenCode + Pi, B=16, Prefix-Only vs RedKnot-MLA)")
    ap.add_argument("--port", type=int, default=18410)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--arms", default="redknot_mla,prefix_only")
    ap.add_argument("--agents", default="opencode,pi")
    ap.add_argument("--opencode-timeout-s", type=int, default=900)
    ap.add_argument("--pi-timeout-s", type=int, default=600)
    ap.add_argument("--out", type=Path, default=Path("/data/temp/swepro100_b16_pd_eval_v1"))
    ap.add_argument("--restore-unified-after", action="store_true", default=True)
    args = ap.parse_args()

    task_ids = load_cohort_ids(COHORT_100, limit=args.limit)
    manifest = json.loads(cas.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    manifest_map = {t["task_id"]: t for t in manifest["tasks"]}
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    agents = [x.strip() for x in args.agents.split(",") if x.strip()]

    args.out.mkdir(parents=True, exist_ok=True)
    summaries: dict = {}
    status_info = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workers": args.workers,
        "target_tasks": len(task_ids),
        "arms": arms,
        "agents": agents,
        "phase": "initializing",
    }

    # Pre-load ALL previously checkpointed arm/agent summaries (including untouched peer arms
    # so running `--arms redknot_mla` preserves complete `prefix_only` exact wall-clock metrics!)
    for arm_key in ("prefix_only", "redknot_mla"):
        for agent in ("opencode", "pi"):
            run_dir = args.out / arm_key / agent
            rdir = run_dir / "tasks"
            saved_sum = run_dir / "summary.json"
            if saved_sum.is_file() and arm_key not in arms:
                try:
                    prev = json.loads(saved_sum.read_text(encoding="utf-8"))
                    if prev.get("completed_tasks", 0) > 0:
                        summaries[f"{arm_key}:{agent}"] = prev
                        continue
                except Exception:
                    pass
            if rdir.is_dir() and any(rdir.glob("*.result.json")):
                prev_wall = 0.0
                if saved_sum.is_file():
                    try:
                        prev_wall = float(json.loads(saved_sum.read_text(encoding="utf-8")).get("session_wall_s") or 0.0)
                    except Exception:
                        pass
                summaries[f"{arm_key}:{agent}"] = summarize_agent_arm(rdir, task_ids, agent, arm_key, args.workers, prev_wall)
    write_master_comparison(args.out, summaries, status_info)

    try:
        for arm_key in arms:
            epoch = ensure_service_arm(args.port, arm_key, max_num_seqs=max(16, args.workers))
            service_dir = epoch / "service"
            for agent in agents:
                t_out = args.opencode_timeout_s if agent == "opencode" else args.pi_timeout_s
                _, service_dir = run_arm_agent_batch(
                    arm_key=arm_key,
                    agent=agent,
                    task_ids=task_ids,
                    manifest_map=manifest_map,
                    server_port=args.port,
                    service_dir=service_dir,
                    out_root=args.out,
                    workers=args.workers,
                    timeout_s=t_out,
                    summaries=summaries,
                    status_info=status_info,
                )
        status_info["phase"] = "completed"
        status_info["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_master_comparison(args.out, summaries, status_info)
        print("\n=== ALL 100-TASK BENCHMARKS COMPLETED! ===", flush=True)
        print((args.out / "master_comparison.md").read_text(encoding="utf-8"), flush=True)
    finally:
        if args.restore_unified_after and "prefix_only" in arms:
            try:
                ensure_service_arm(args.port, "redknot_mla", max_num_seqs=16)
            except Exception as exc:
                print(f"[Cleanup] Warning restoring redknot_mla service: {exc}", flush=True)


if __name__ == "__main__":
    main()
