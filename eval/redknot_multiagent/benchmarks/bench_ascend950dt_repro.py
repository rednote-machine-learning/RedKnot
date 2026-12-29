#!/usr/bin/env python3
"""
RedKnot-MLA Reproducible Benchmark Entrypoint for 8x Huawei Ascend 950DT (96 GiB).

Runs strictly paired A/B evaluations (`Prefix Caching` vs `Prefix + RedKnot-MLA`) on
real 8x Ascend 950DT serving DeepSeek-V4.1-Flash atop DeepInfer (CANN 9.3, CP8/EP8,
MTP NextN=5) across real multi-agent corpora (GPT-Researcher / DeepResearchBench,
OpenCode / SWE-bench Pro V2, Pi Agent / SWE-bench Pro V2).

Presets:
  --preset 192k    Flagship long-context + high-concurrency A/B (192K, B=8, N=16 P-Only,
                   N=8 Coloc@192tok, 128K 5-Agent DAG; max_model_len=204800) [default]
  --preset 128k    Standard 128K long-context A/B (128K, B=4, N=4, 96K 5-Agent DAG;
                   max_model_len=131072)
  --preset 28k     Fast 28K smoke A/B (~6 min end-to-end; B=4, N=8, max_model_len=131072)
  --preset scaling Extended concurrency sweep at 128K (B=1,2,4,8,16; max_model_len=131072)
  --preset all     Run 128k + 192k sequentially and update reproducible_suite/results/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from deepinfer.redknot.runtime.hf_model import default_model_spec
BENCH_SCRIPT = REPO_ROOT / "eval/redknot_multiagent/benchmarks/bench_3agents_2x_qps_repro.py"
RESULTS_DIR = REPO_ROOT / "eval/redknot_multiagent/reproducible_suite/results"
TESTS_DIR = REPO_ROOT / "tests/redknot"

PRESETS: dict[str, dict] = {
    "28k": {
        "description": "Fast 28K smoke A/B (B=4, N=8 P-Only, N=4 Coloc, 28K DAG)",
        "target_tokens": 28000,
        "dag_target_tokens": 28000,
        "max_model_len": 131072,
        "batch_sizes": "4",
        "p_only_requests": 8,
        "coloc_requests": 4,
        "max_num_batched_tokens": 65536,
        "hbm_reserve_gib": 4.0,
        "coloc_max_tokens": 192,
        "dag_tasks": 2,
        "archive_prefix": "ascend950dt_live_28k_3agents_report",
    },
    "128k": {
        "description": "128K Long-Context A/B (B=4, N=4, 96K 5-Agent DAG; verified 2.02x QPS, 100% acc)",
        "target_tokens": 128000,
        "dag_target_tokens": 96000,
        "max_model_len": 131072,
        "batch_sizes": "4",
        "p_only_requests": 4,
        "coloc_requests": 4,
        "max_num_batched_tokens": 65536,
        "hbm_reserve_gib": 4.0,
        "coloc_max_tokens": 192,
        "dag_tasks": 2,
        "archive_prefix": "ascend950dt_live_128k_3agents_report",
    },
    "192k": {
        "description": "Flagship 192K High-Concurrency A/B (B=8, N=16 P-Only, N=8 Coloc, 128K DAG; verified 2.17x-2.21x P-Only / 2.00x-2.06x Coloc, 8/8 100% acc)",
        "target_tokens": 192000,
        "dag_target_tokens": 128000,
        "max_model_len": 204800,
        "batch_sizes": "8",
        "p_only_requests": 16,
        "coloc_requests": 8,
        "max_num_batched_tokens": 65536,
        "hbm_reserve_gib": 4.0,
        "coloc_max_tokens": 192,
        "dag_tasks": 2,
        "archive_prefix": "ascend950dt_live_192k_b8_n16_3agents_report",
    },
    "scaling": {
        "description": "Extended Concurrency Scaling Sweep at 128K (B=1,2,4,8,16)",
        "target_tokens": 128000,
        "dag_target_tokens": 96000,
        "max_model_len": 131072,
        "batch_sizes": "1,2,4,8,16",
        "p_only_requests": 16,
        "coloc_requests": 8,
        "max_num_batched_tokens": 65536,
        "hbm_reserve_gib": 4.0,
        "coloc_max_tokens": 192,
        "dag_tasks": 2,
        "archive_prefix": "ascend950dt_live_128k_scaling_report",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_pytest_gate(python_exe: str, env: dict[str, str]) -> None:
    print(f"[Gate] Running RedKnot-MLA unit & regression suite ({TESTS_DIR})...", flush=True)
    cmd = [python_exe, "-m", "pytest", str(TESTS_DIR), "-q"]
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    print("[Gate] All RedKnot-MLA unit tests PASSED!", flush=True)


def run_preset(
    preset_name: str,
    *,
    python_exe: str,
    port: int,
    model_path: str,
    out_root: Path,
    hbm_reserve_override: float | None,
    batch_sizes_override: str | None,
    p_only_requests_override: int | None,
    coloc_requests_override: int | None,
    dry_run: bool,
    archive: bool,
    env: dict[str, str],
) -> dict:
    cfg = dict(PRESETS[preset_name])
    if hbm_reserve_override is not None:
        cfg["hbm_reserve_gib"] = hbm_reserve_override
    if batch_sizes_override is not None:
        cfg["batch_sizes"] = batch_sizes_override
    if p_only_requests_override is not None:
        cfg["p_only_requests"] = p_only_requests_override
    if coloc_requests_override is not None:
        cfg["coloc_requests"] = coloc_requests_override

    out_dir = out_root / f"ascend950dt_{preset_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        python_exe,
        "-u",
        str(BENCH_SCRIPT),
        "--port", str(port),
        "--model-path", str(model_path),
        "--target-tokens", str(cfg["target_tokens"]),
        "--dag-target-tokens", str(cfg["dag_target_tokens"]),
        "--max-model-len", str(cfg["max_model_len"]),
        "--batch-sizes", str(cfg["batch_sizes"]),
        "--p-only-requests", str(cfg["p_only_requests"]),
        "--coloc-requests", str(cfg["coloc_requests"]),
        "--max-num-batched-tokens", str(cfg["max_num_batched_tokens"]),
        "--hbm-reserve-gib", str(cfg["hbm_reserve_gib"]),
        "--coloc-max-tokens", str(cfg["coloc_max_tokens"]),
        "--dag-tasks", str(cfg["dag_tasks"]),
        "--out", str(out_dir),
    ]
    if dry_run:
        cmd.append("--dry-run")

    print("\n=====================================================================", flush=True)
    print(f" RedKnot-MLA | 8x Huawei Ascend 950DT Benchmark Preset: {preset_name}", flush=True)
    print(f" Spec : {cfg['description']}", flush=True)
    print(f" Out  : {out_dir}", flush=True)
    print(f" Cmd  : {' '.join(cmd)}", flush=True)
    print("=====================================================================\n", flush=True)

    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    elapsed_s = round(time.perf_counter() - t0, 1)

    record = {
        "preset": preset_name,
        "config": cfg,
        "out_dir": str(out_dir),
        "elapsed_s": elapsed_s,
        "dry_run": dry_run,
        "archived": {},
    }

    if (not dry_run) and archive:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        for ext in ("json", "md"):
            src = out_dir / f"report.{ext}"
            if src.is_file():
                dst = RESULTS_DIR / f"{cfg['archive_prefix']}.{ext}"
                shutil.copy2(src, dst)
                record["archived"][ext] = {
                    "path": str(dst.relative_to(REPO_ROOT)),
                    "bytes": dst.stat().st_size,
                    "sha256": sha256_file(dst),
                }
                print(f"[Archive] Saved {dst}", flush=True)
    return record


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Reproducible 8x Huawei Ascend 950DT Benchmark Runner for RedKnot-MLA"
    )
    ap.add_argument(
        "--preset",
        choices=["28k", "128k", "192k", "scaling", "all"],
        default="192k",
        help="Benchmark preset (default: 192k flagship high-concurrency run)",
    )
    ap.add_argument("--port", type=int, default=18410, help="DeepInfer service port (default: 18410)")
    ap.add_argument("--model-path", type=str, default=default_model_spec(), help="HuggingFace repo ID (default: deepseek-ai/DeepSeek-V4.1-Flash) or local checkpoint directory")
    ap.add_argument(
        "--out-root",
        type=Path,
        default=Path("/data/redknot_ascend950dt_repro"),
        help="Output directory for raw run artifacts (default: /data/redknot_ascend950dt_repro)",
    )
    ap.add_argument("--hbm-reserve-gib", type=float, default=None, help="Override per-rank HBM reserve GiB")
    ap.add_argument("--batch-sizes", type=str, default=None, help="Override comma-separated batch sizes")
    ap.add_argument("--p-only-requests", type=int, default=None, help="Override P-Only requests per wave")
    ap.add_argument("--coloc-requests", type=int, default=None, help="Override Colocated requests per wave")
    ap.add_argument("--dry-run", action="store_true", help="Offline validation without touching NPUs")
    ap.add_argument("--skip-tests", action="store_true", help="Skip tests/redknot pytest regression gate")
    ap.add_argument("--no-archive", action="store_true", help="Do not copy reports into reproducible_suite/results/")
    args = ap.parse_args()

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env.setdefault("DEEPINFER_ACCELERATOR", "ascend")
    env.setdefault("DEEPINFER_USE_MULTIMODAL_POOL", "0")

    if not args.skip_tests:
        run_pytest_gate(sys.executable, env)

    presets_to_run = ["128k", "192k"] if args.preset == "all" else [args.preset]
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": "8x Huawei Ascend 950DT (96 GiB, CANN 9.3, CP8/EP8)",
        "model": "DeepSeek-V4.1-Flash",
        "runs": [],
    }
    for pname in presets_to_run:
        rec = run_preset(
            pname,
            python_exe=sys.executable,
            port=args.port,
            model_path=args.model_path,
            out_root=args.out_root,
            hbm_reserve_override=args.hbm_reserve_gib,
            batch_sizes_override=args.batch_sizes,
            p_only_requests_override=args.p_only_requests,
            coloc_requests_override=args.coloc_requests,
            dry_run=args.dry_run,
            archive=not args.no_archive,
            env=env,
        )
        summary["runs"].append(rec)

    if not args.dry_run and not args.no_archive:
        manifest_path = RESULTS_DIR / "ascend950dt_manifest.json"
        manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[DONE] Updated Ascend 950DT manifest: {manifest_path}", flush=True)
    else:
        print("[DONE] Ascend 950DT benchmark dry-run completed cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
