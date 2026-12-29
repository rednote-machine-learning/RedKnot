#!/usr/bin/env python3
"""Collects, checksums, and packages verified RedKnot-MLA A/B benchmark artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_if_exists(src: Path, dst: Path) -> dict | None:
    if not src.is_file():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return {
        "source": str(src),
        "archived_rel": dst.name,
        "bytes": dst.stat().st_size,
        "sha256": sha256_file(dst),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Package verified RedKnot-MLA reproducible benchmark receipts")
    ap.add_argument("--suite-dir", type=Path, required=True)
    ap.add_argument("--swepro-dir", type=Path, default=Path("/data/temp/swepro100_b16_pd_eval_v1"))
    ap.add_argument("--agents3-dir", type=Path, default=Path("/data/temp/bench_3agents_2x_qps_v1"))
    ap.add_argument(
        "--pd-json",
        type=Path,
        default=Path("/data/temp/redknot_pd_repro_b8_b16.json"),
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    res_dir = args.suite_dir / "results"
    if args.dry_run:
        print(f"[Dry-Run] collect_results.py OK (target results dir: {res_dir})")
        return 0

    res_dir.mkdir(parents=True, exist_ok=True)
    repo_root = args.suite_dir.resolve().parents[2]

    # Collect core scripts checksums for strict reproducibility provenance
    script_files = [
        repo_root / "eval/redknot_multiagent/benchmarks/bench_3agents_2x_qps_repro.py",
        repo_root / "eval/redknot_multiagent/benchmarks/run_swepro_100_b16_pd_master.py",
        repo_root / "eval/redknot_multiagent/benchmarks/reproduce_pd_disagg_benchmark.py",
        args.suite_dir / "run_repro_benchmark.sh",
        args.suite_dir / "collect_results.py",
    ]
    scripts_meta = {}
    for sf in script_files:
        if sf.is_file():
            scripts_meta[sf.name] = {"path": str(sf), "sha256": sha256_file(sf), "bytes": sf.stat().st_size}

    archived = {}
    candidates = [
        ("agents3_report_json", args.agents3_dir / "report.json", res_dir / "bench_3agents_2x_qps_report.json"),
        ("agents3_report_md", args.agents3_dir / "report.md", res_dir / "bench_3agents_2x_qps_report.md"),
        ("swepro200_json", args.swepro_dir / "master_comparison.json", res_dir / "swepro200_b16_master_comparison.json"),
        ("swepro200_md", args.swepro_dir / "master_comparison.md", res_dir / "swepro200_b16_master_comparison.md"),
        ("pd_curve_json", args.pd_json, res_dir / "pd_disagg_b8_b16_report.json"),
        ("pd_curve_md", args.pd_json.with_suffix(".md"), res_dir / "pd_disagg_b8_b16_report.md"),
    ]
    for key, src, dst in candidates:
        rec = copy_if_exists(src, dst)
        if rec:
            archived[key] = rec

    # Build unified human-readable FINAL_REPRODUCIBLE_SUMMARY.md
    sections = [
        "# RedKnot-MLA Reproducible Benchmark Final Summary",
        "",
        f"- **Packaged At**: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "- **Platform**: `8x NVIDIA L20Y (80GiB, TP8/CP8/EP8)` | `DeepSeek-V4.1-Flash` | `DeepInfer (MTP NextN=5)`",
        "- **Stack**: 4-Layer RedKnot-MLA (`TransparentMessageKVGateway` + `RedKnotAttention` + `RedKnotKVCacheManager` + SM90 Dual-Bank Triton + 5 pure-systems optimizations)",
        "- **Reproduce**: `bash eval/redknot_multiagent/reproducible_suite/run_repro_benchmark.sh --track 3agents_2x --restore-gpu-keeper`",
        "",
    ]

    a3_md = res_dir / "bench_3agents_2x_qps_report.md"
    if a3_md.is_file():
        sections.extend(["---", "", a3_md.read_text(encoding="utf-8").strip(), ""])

    swe_md = res_dir / "swepro200_b16_master_comparison.md"
    if swe_md.is_file():
        sections.extend(["---", "", swe_md.read_text(encoding="utf-8").strip(), ""])

    pd_md = res_dir / "pd_disagg_b8_b16_report.md"
    if pd_md.is_file():
        sections.extend(["---", "", pd_md.read_text(encoding="utf-8").strip(), ""])

    summary_path = res_dir / "FINAL_REPRODUCIBLE_SUMMARY.md"
    summary_path.write_text("\n".join(sections) + "\n", encoding="utf-8")

    manifest = {
        "packaged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scripts": scripts_meta,
        "archived_receipts": archived,
        "unified_summary": str(summary_path),
    }
    (res_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Packager] Packaged {len(archived)} verified receipts into {res_dir}/ (manifest.json + FINAL_REPRODUCIBLE_SUMMARY.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
