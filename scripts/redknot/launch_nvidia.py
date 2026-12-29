#!/usr/bin/env python3
"""Relocate verified DeepInfer/RedKnot runtime assets and launch the high-reuse multi-agent service."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE_ROOT = ROOT.parent
SERVICE_PORT = ROOT / "deepinfer/redknot/runtime/service/service_port.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from deepinfer.redknot.runtime.hf_model import default_model_spec, resolve_model_path
PARETO_REL = BASE_ROOT / "env"
SOURCE_ASSETS = BASE_ROOT / "env" / "assets.json"


def read_json(path: Path):
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def relocate_assets(epoch: Path, model_path_spec: str | None = None):
    deps = read_json(PARETO_REL / "dependencies.json")
    assets = read_json(SOURCE_ASSETS)
    for k in ("lifecycle", "asset_config"):
        if digest(Path(assets[k])) != assets[k + "_sha256"]:
            raise RuntimeError(f"Immutable asset changed: {k}")
    life = read_json(Path(assets["lifecycle"]))
    prev = life["environment"]
    venv = str(Path(deps["python"]).parent.parent)
    remap = {
        prev["VIRTUAL_ENV"]: venv,
        prev["CUDA_HOME"]: deps["cuda"],
        "/tmp/s2_cuda132_runtime_20261111.z6c286rd/compat/usr/local/cuda-13.2/compat": deps["compat"],
        "/tmp/redknot-scaffold-runtime-oob7nq_a/docker-root": "",
        "/tmp/s2_retry_runtime_20261111.75qwustu": deps["jit"],
    }

    def mapped(val: str) -> str:
        for left, right in remap.items():
            val = val.replace(left, right)
        return val

    keep = {
        "CC", "CXX", "CUDAHOSTCXX", "VIRTUAL_ENV", "PATH", "LD_LIBRARY_PATH",
        "CPATH", "CPLUS_INCLUDE_PATH", "PYTHONPATH", "OMP_NUM_THREADS",
        "TILELANG_CACHE_DIR", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
        "EP_JIT_CACHE_DIR", "CUTE_DSL_CACHE_DIR",
    }
    allowed = {
        k: mapped(v)
        for k, v in prev.items()
        if k in keep or k.startswith(("CUDA_", "NCCL_", "GLOO_", "DEEPINFER_", "TORCH_CUDA_"))
    }
    for var in ("TILELANG_CACHE_DIR", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "EP_JIT_CACHE_DIR", "CUTE_DSL_CACHE_DIR"):
        allowed[var] = str(Path(deps["jit"]) / var.lower())
        Path(allowed[var]).mkdir(parents=True, exist_ok=True)
    # Ensure CUDA 13.2 forward-compat libraries always precede host /usr/lib
    compat_lib = deps["compat"]
    nested_compat = Path(compat_lib) / "usr/local/cuda-13.2/compat"
    if nested_compat.is_dir():
        compat_lib = str(nested_compat)
    allowed["LD_LIBRARY_PATH"] = ":".join([
        compat_lib,
        deps["cuda"] + "/lib64",
        deps["cuda"] + "/targets/x86_64-linux/lib",
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
    ])

    local_life = epoch / "relocated-environment.json"
    save_json(local_life, {"source_sha256": assets["lifecycle_sha256"], "environment": allowed})
    if model_path_spec:
        resolved_mp = resolve_model_path(model_path_spec)
        acfg = read_json(Path(assets["asset_config"]))
        acfg["model_path"] = str(resolved_mp)
        acfg["tokenizer_path"] = str(resolved_mp / "tokenizer.json")
        local_acfg = epoch / "relocated-service-assets.json"
        save_json(local_acfg, acfg)
        assets["asset_config"] = str(local_acfg)
        assets["asset_config_sha256"] = digest(local_acfg)
    assets.update(python=deps["python"], lifecycle=str(local_life), lifecycle_sha256=digest(local_life))
    local_assets = epoch / "relocated-assets.json"
    save_json(local_assets, assets)
    return deps, local_assets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "serve"))
    p.add_argument("--epoch", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18410)
    p.add_argument("--arm", choices=("native_prefix_plus_unified", "native_prefix_only", "tp_prefix"), default="native_prefix_plus_unified")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.60)
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--max-num-seqs", type=int, default=4)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--prefix-budget-gib", type=float, default=4.0)
    p.add_argument("--head-cache-gib", type=float, default=6.0)
    p.add_argument("--head-cache-mode", choices=("auto_hbm", "fixed"), default="auto_hbm",
                   help="auto_hbm probes remaining HBM after warmup so each task maximizes HBM residency")
    p.add_argument("--hbm-reserve-gib", type=float, default=4.0,
                   help="Workspace HBM headroom per GPU kept free under --head-cache-mode=auto_hbm")
    p.add_argument("--task-idle-ttl-s", type=float, default=600.0,
                   help="Auto-release idle task KV cache after N seconds (0 disables)")
    p.add_argument("--engram-on-cpu", action="store_true")
    p.add_argument("--disable-auto-reuse", action="store_true")
    p.add_argument("--enable-cross-run", action="store_true")
    p.add_argument("--reasoning-effort", type=int, default=75,
                   help="Thinking intensity (50=low, 75=high, 100=max)")
    p.add_argument("--thinking-mode", choices=("thinking", "chat"), default="thinking",
                   help="thinking = reasoning trace before answer; chat = answer directly")
    p.add_argument("--min-compaction-skip-rows", type=int, default=256)
    p.add_argument("--min-compaction-skip-ratio", type=float, default=0.20)
    p.add_argument("--full-pic-page-rows", type=int, default=4096)
    p.add_argument("--min-capture-tokens", type=int, default=256)
    p.add_argument("--auto-min-publish-tokens", type=int, default=256)
    p.add_argument("--retained-head-tokens", type=int, default=128)
    p.add_argument("--retained-tail-tokens", type=int, default=128)
    p.add_argument("--selective-recompute-ratio", type=float, default=0.06)
    p.add_argument("--selective-block-size", type=int, default=256)
    p.add_argument("--boundary-sketch-dim", type=int, default=64)
    p.add_argument("--span-divergence-threshold", type=float, default=0.0)
    p.add_argument("--block-divergence-threshold", type=float, default=0.0)
    p.add_argument("--force-split-attention", action="store_true")
    p.add_argument("--disable-sharded-capture", action="store_true")
    p.add_argument("--disable-async-receipts", action="store_true")
    p.add_argument("--model-path", default=default_model_spec(), help="HuggingFace repo ID (default: deepseek-ai/DeepSeek-V4.1-Flash) or local checkpoint directory")
    args = p.parse_args()

    epoch = args.epoch.resolve()
    epoch.mkdir(parents=True, exist_ok=False)
    deps, local_assets = relocate_assets(epoch, args.model_path)

    cmd = [
        deps["python"], "-Bu", str(SERVICE_PORT),
        args.action,
        "--arm", args.arm,
        "--assets", str(local_assets),
        "--epoch", str(epoch / "service"),
        "--host", args.host,
        "--port", str(args.port),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
        "--max-num-batched-tokens", str(args.max_num_batched_tokens),
        "--prefix-budget-gib", str(args.prefix_budget_gib),
        "--head-cache-gib", str(args.head_cache_gib),
        "--head-cache-mode", args.head_cache_mode,
        "--hbm-reserve-gib", str(args.hbm_reserve_gib),
        "--task-idle-ttl-s", str(args.task_idle_ttl_s),
    ]
    if args.engram_on_cpu:
        cmd.append("--engram-on-cpu")
    if args.disable_auto_reuse:
        cmd.append("--disable-auto-reuse")
    if args.enable_cross_run:
        cmd.append("--enable-cross-run")
    cmd.extend(["--reasoning-effort", str(args.reasoning_effort)])
    cmd.extend(["--thinking-mode", args.thinking_mode])
    cmd.extend(["--min-compaction-skip-rows", str(args.min_compaction_skip_rows)])
    cmd.extend(["--min-compaction-skip-ratio", str(args.min_compaction_skip_ratio)])
    cmd.extend(["--full-pic-page-rows", str(args.full_pic_page_rows)])
    cmd.extend(["--min-capture-tokens", str(args.min_capture_tokens)])
    cmd.extend(["--auto-min-publish-tokens", str(args.auto_min_publish_tokens)])
    cmd.extend(["--retained-head-tokens", str(args.retained_head_tokens)])
    cmd.extend(["--retained-tail-tokens", str(args.retained_tail_tokens)])
    cmd.extend(["--selective-recompute-ratio", str(args.selective_recompute_ratio)])
    cmd.extend(["--selective-block-size", str(args.selective_block_size)])
    cmd.extend(["--boundary-sketch-dim", str(args.boundary_sketch_dim)])
    cmd.extend(["--span-divergence-threshold", str(args.span_divergence_threshold)])
    cmd.extend(["--block-divergence-threshold", str(args.block_divergence_threshold)])
    if args.force_split_attention:
        cmd.append("--force-split-attention")
    if args.disable_sharded_capture:
        cmd.append("--disable-sharded-capture")
    if args.disable_async_receipts:
        cmd.append("--disable-async-receipts")

    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "" if args.action == "prepare" else "0,1,2,3,4,5,6,7",
        "CUDA_HOME": deps["cuda"],
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "0"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if args.action == "serve":
        os.execvpe(cmd[0], cmd, env)
    run = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(run.stdout)
    if run.stderr:
        print(run.stderr, file=sys.stderr)
    sys.exit(run.returncode)


if __name__ == "__main__":
    main()
