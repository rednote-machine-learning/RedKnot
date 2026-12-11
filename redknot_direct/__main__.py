"""One-command launcher for redknot_direct (`python3.12 -m redknot_direct --model-path ...`).

Prepares deterministic offline RULER cases (or packages --files custom inputs),
reuses existing matching inputs/banks under --output-dir, populates default
standalone rendezvous environment variables, and invokes redknot_direct.bench_repro
via the active interpreter's torch.distributed.run module.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from .bench_repro import parse_span_window
from .prepare_public_cases import main as prepare_cases_main, sha as sha256_bytes
from .selector import DEFAULT_KEEP_PCT, parse_keep_pct_list

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "benchmark-output" / "redknot-direct"


def default_max_model_len(length):
    headroom = 16384 if length > 262144 else 8192
    return ((length + headroom + 127) // 128) * 128


def default_stage_capacity(length, front_chunk=None):
    base = 106496 if length > 262144 else 65536
    if front_chunk is not None and front_chunk > base:
        return front_chunk
    return base


def _custom_cases_tag(args):
    parts = []
    for raw in args.files:
        path = raw.expanduser().resolve()
        stat = path.stat()
        parts.append(dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    payload = json.dumps(
        dict(files=parts, question=args.question, length=args.length, ep_size=args.ep_size),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"cases-custom-{hashlib.sha256(payload).hexdigest()[:12]}"


def resolve_cases_dir(args, output_dir):
    if args.files:
        return output_dir / _custom_cases_tag(args)
    per_task = args.per_task if args.per_task is not None else args.ep_size
    return output_dir / f"cases-ruler-{args.haystack}-{args.length}-n{per_task}-ep{args.ep_size}-s{args.seed}"


def resolve_results_dir(args, output_dir, cases_dir, span_window):
    base = "results"
    if args.cases is None and cases_dir.name.startswith("cases-"):
        base = "results-" + cases_dir.name[len("cases-") :]
    tags = []
    if span_window is not None:
        tags.append(f"w{span_window[0]}x{span_window[1]}")
    if args.online_head is not None:
        tags.append(f"h{args.online_head}")
    if args.left_overlap is not None:
        tags.append(f"o{args.left_overlap}")
    if args.swa_precision is not None and args.swa_precision != "int4":
        tags.append(args.swa_precision)
    if args.offload is not None:
        tags.append("offload" if args.offload else "resident")
    if not tags:
        return output_dir / base
    return output_dir / (base + "-" + "-".join(tags))


def build_plan(args, *, python_executable=None, base_env=None):
    if args.length < 1:
        raise ValueError("--length must be positive.")
    if args.per_task is not None and args.per_task < 1:
        raise ValueError("--per-task must be positive.")
    if args.cases is not None and args.files:
        raise ValueError("Pass either --cases or --files, not both.")
    specs = parse_keep_pct_list(args.keep_pct, allow_empty=not args.skip_full)
    if args.skip_full and not specs:
        raise ValueError("Provide at least one --keep-pct entry or omit --skip-full.")
    keep_pct_arg = ",".join(spec.normalized for spec in specs)
    span_window = parse_span_window(args.span_window)
    if args.online_head is not None and args.online_head < 0:
        raise ValueError("--online-head must be >= 0.")

    model_dir = Path(args.model_path).expanduser().resolve()
    tokenizer_path = model_dir / "tokenizer.json"
    if not (model_dir / "config.json").is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError(f"Model directory must contain config.json and tokenizer.json: {model_dir}")

    output_dir = args.output_dir.expanduser().resolve()
    bank_dir = args.bank.expanduser().resolve() if args.bank is not None else output_dir / "bank"

    prepare_argv = None
    if args.cases is not None:
        cases_path = args.cases.expanduser().resolve()
        if not cases_path.is_file():
            raise FileNotFoundError(f"Cases manifest not found: {cases_path}")
        cases_dir = cases_path.parent
    else:
        for file_path in args.files:
            if not file_path.expanduser().is_file():
                raise FileNotFoundError(f"Input file not found: {file_path}")
        cases_dir = resolve_cases_dir(args, output_dir)
        cases_path = cases_dir / "cases.json"
        manifest_path = cases_dir / "manifest.json"
        tok_sha = sha256_bytes(tokenizer_path.read_bytes())
        reusable = False
        if cases_path.is_file() and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_bytes())
            reusable = manifest.get("tokenizer_sha256") == tok_sha and manifest.get("ep_size") == args.ep_size
            if not reusable:
                raise ValueError(
                    f"Existing cases directory {cases_dir} was built for a different tokenizer or EP size; "
                    "remove it or choose another --output-dir."
                )
        if not reusable:
            mode = "custom" if args.files else "ruler"
            prepare_argv = [
                "--model",
                str(model_dir),
                "--output",
                str(cases_dir),
                "--mode",
                mode,
                "--length",
                str(args.length),
                "--ep-size",
                str(args.ep_size),
                "--keep-pct",
                keep_pct_arg,
            ]
            if args.skip_full:
                prepare_argv.append("--skip-full")
            if mode == "ruler":
                per_task = args.per_task if args.per_task is not None else args.ep_size
                prepare_argv.extend(["--per-task", str(per_task), "--seed", str(args.seed), "--haystack", args.haystack])
                if args.essay_archive is not None:
                    prepare_argv.extend(["--essay-archive", str(args.essay_archive.expanduser().resolve())])
            else:
                prepare_argv.extend(["--question", args.question, "--files", *(str(p.expanduser().resolve()) for p in args.files)])

    results_dir = resolve_results_dir(args, output_dir, cases_dir, span_window)
    max_model_len = args.max_model_len if args.max_model_len is not None else default_max_model_len(args.length)
    stage_capacity = (
        args.stage_capacity if args.stage_capacity is not None else default_stage_capacity(args.length, args.front_chunk)
    )
    if args.front_chunk is not None and (args.front_chunk < 128 or args.front_chunk > 65536 or args.front_chunk % 128):
        raise ValueError("--front-chunk must be a multiple of 128 between 128 and 65536.")
    if stage_capacity < 128 or stage_capacity % 128:
        raise ValueError("--stage-capacity must be a positive multiple of 128.")
    if args.front_chunk is not None and stage_capacity < args.front_chunk:
        raise ValueError("--stage-capacity must be >= --front-chunk.")

    env = dict(os.environ if base_env is None else base_env)
    env.setdefault("DEEPINFER_OWN_RENDEZVOUS", "1")
    py = python_executable or sys.executable
    # torch.distributed.run --standalone forces TORCHELASTIC_USE_AGENT_STORE=True in child envs,
    # overriding parent env vars; wrap the worker with `env` when DeepInfer owns rendezvous.
    worker_prefix = (
        ["--no-python", "env", "TORCHELASTIC_USE_AGENT_STORE=False", py]
        if env["DEEPINFER_OWN_RENDEZVOUS"] == "1"
        else []
    )
    launch_cmd = [
        py,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={args.ep_size}",
        *worker_prefix,
        "-m",
        "redknot_direct.bench_repro",
        "--model",
        str(model_dir),
        "--cases",
        str(cases_path),
        "--bank",
        str(bank_dir),
        "--output",
        str(results_dir),
        "--keep-pct",
        keep_pct_arg,
        "--stage-capacity",
        str(stage_capacity),
        "--memory-fraction",
        str(args.memory_fraction),
        "--max-model-len",
        str(max_model_len),
    ]
    if args.skip_full:
        launch_cmd.append("--skip-full")
    if span_window is not None:
        launch_cmd.extend(["--span-window", f"{span_window[0]},{span_window[1]}"])
    if args.online_head is not None:
        launch_cmd.extend(["--online-head", str(args.online_head)])
    if args.left_overlap is not None:
        launch_cmd.extend(["--left-overlap", str(args.left_overlap)])
    if args.swa_precision is not None:
        launch_cmd.extend(["--swa-precision", args.swa_precision])
    if args.front_chunk is not None:
        launch_cmd.extend(["--front-chunk", str(args.front_chunk)])
    if args.offload is True:
        launch_cmd.append("--offload")
    elif args.offload is False:
        launch_cmd.append("--no-offload")
    if not args.complete_consumer:
        launch_cmd.append("--no-complete-consumer")
    if not args.release_layer_temporaries:
        launch_cmd.append("--no-release-layer-temporaries")
    if not args.release_after_final_selection:
        launch_cmd.append("--no-release-after-final-selection")
    if args.bank_per_group:
        launch_cmd.append("--bank-per-group")
    for group in args.group or ():
        launch_cmd.extend(["--group", group])
    if args.evaluator_cache is not None:
        launch_cmd.extend(["--evaluator-cache", str(args.evaluator_cache.expanduser().resolve())])

    return dict(prepare_argv=prepare_argv, launch_cmd=launch_cmd, env=env, cases_path=cases_path, results_dir=results_dir)


def build_parser():
    p = argparse.ArgumentParser(prog="python3 -m redknot_direct", description=__doc__)
    p.add_argument("--model-path", "--model", dest="model_path", required=True, help="Local DeepSeek-V4.1 checkpoint directory.")
    p.add_argument(
        "--keep-pct",
        default=DEFAULT_KEEP_PCT,
        help="Comma-separated incremental keep percentages (default: '9+3'; e.g. '9+3,12+4+4', '20+0').",
    )
    p.add_argument("--skip-full", action="store_true", help="Skip the dense full-prefill baseline.")
    p.add_argument("--ep-size", type=int, choices=(4, 8), default=8, help="Expert-parallel GPU count on this host (default: 8).")
    p.add_argument("--length", type=int, default=131072, help="Target prompt length in tokens (default: 131072).")
    p.add_argument("--per-task", type=int, help="RULER cases per task (default: equal to --ep-size, i.e. 1 wave per task).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--haystack",
        choices=("noise", "essay"),
        default="noise",
        help="RULER haystack background (default: 'noise' for fully offline execution).",
    )
    p.add_argument("--essay-archive", type=Path, help="Local cached Paul Graham essays ZIP when --haystack essay.")
    p.add_argument("--files", type=Path, nargs="*", default=[], help="Optional local text/JSONL file(s) instead of RULER.")
    p.add_argument("--question", default="Summarize the document briefly.")
    p.add_argument("--cases", type=Path, help="Optional existing cases.json manifest (skips case generation).")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help=f"Working output directory (default: {DEFAULT_OUTPUT}).")
    p.add_argument("--bank", type=Path, help="Offline KV bank directory (default: <output-dir>/bank; prefer tmpfs or NVMe).")
    p.add_argument("--span-window", help="Override C2 smoothing window as 'LEFT,RIGHT' (e.g. '2,6' for code, '0,0' off).")
    p.add_argument("--online-head", type=int, help="Override per-document online head refresh width.")
    p.add_argument("--left-overlap", type=int, choices=(0, 256, 512))
    p.add_argument("--swa-precision", choices=("int4", "bf16"))
    p.add_argument("--front-chunk", type=int)
    p.add_argument("--stage-capacity", type=int)
    p.add_argument("--offload", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--memory-fraction", type=float, default=0.60)
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--complete-consumer", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--release-layer-temporaries", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--release-after-final-selection", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bank-per-group", action="store_true")
    p.add_argument("--group", action="append")
    p.add_argument("--evaluator-cache", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Print resolved prepare/launch commands without running.")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        if plan["prepare_argv"] is not None:
            print("prepare:", " ".join([sys.executable, "-m", "redknot_direct.prepare_public_cases", *plan["prepare_argv"]]))
        else:
            print("prepare: reuse", plan["cases_path"])
        print("launch:", " ".join(plan["launch_cmd"]))
        return
    if plan["prepare_argv"] is not None:
        prepare_cases_main(plan["prepare_argv"])
    subprocess.run(plan["launch_cmd"], cwd=str(REPO_ROOT), env=plan["env"], check=True)


if __name__ == "__main__":
    main()
