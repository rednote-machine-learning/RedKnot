#!/usr/bin/env python3
"""Ascend 950DT launcher for RedKnot + DeepSeek-V4.1-Flash + DeepInfer multi-agent service.

Generates clean, self-contained per-epoch Ascend 950DT asset/lifecycle manifests
and delegates to capsule/service_port.py with identical CP8/EP8/DP1 hyperparameters
as the NVIDIA L20Y reference benchmark.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SERVICE_PORT = ROOT / "deepinfer/redknot/runtime/service/service_port.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from deepinfer.redknot.runtime.hf_model import default_model_spec, resolve_model_path


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def build_ascend_assets(epoch: Path, args: argparse.Namespace) -> Path:
    bridge_so = Path(args.bridge_so).resolve()
    if not bridge_so.is_file():
        raise FileNotFoundError(f"Compiled aarch64 C++ bridge not found: {bridge_so}")
    model_path = resolve_model_path(args.model_path)
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Model config.json not found: {model_path / 'config.json'}")
    encoder_path = Path(args.encoder_path).resolve()
    if not encoder_path.is_file():
        raise FileNotFoundError(f"Checkpoint encoder not found: {encoder_path}")
    tokenizer_path = model_path / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Model tokenizer.json not found: {tokenizer_path}")

    # Collect current Ascend/CANN environment (caller must have sourced CANN set_env.sh).
    env_map = {}
    keep_exact = {
        "CC", "CXX", "PATH", "LD_LIBRARY_PATH", "CPATH", "CPLUS_INCLUDE_PATH",
        "PYTHONPATH", "OMP_NUM_THREADS", "VIRTUAL_ENV", "CMAKE_PREFIX_PATH",
    }
    keep_prefixes = (
        "ASCEND_", "HCCL_", "SHMEM_", "ATB_", "PYTORCH_NPU_", "TILELANG_",
        "DEEPINFER_", "GLOO_", "TASK_QUEUE_", "REDKNOT_", "DJ_JIT_", "HF_", "HUGGINGFACE_",
    )
    for k, v in os.environ.items():
        if k in keep_exact or k.startswith(keep_prefixes):
            env_map[k] = v

    # Ensure critical Ascend 950DT DeepInfer runtime defaults are always locked.
    env_map["DEEPINFER_ACCELERATOR"] = "ascend"
    env_map.setdefault("ASCEND_NPU_ARCH", "dav-3510")
    env_map.setdefault("OMP_NUM_THREADS", "1")
    env_map.setdefault("DEEPINFER_ENABLE_MTP_VARLEN", "1")
    env_map.setdefault("DEEPINFER_BATCH_INVARIANT", "1")
    env_map.setdefault("DEEPINFER_ZERO_OVERHEAD_SCHEDULING", "1")
    env_map.setdefault("DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL", "0")
    env_map.setdefault("DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE", "0")
    env_map.setdefault("DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS", "0")
    env_map.setdefault("DEEPINFER_MAX_BACKTRACKING_TOKENS", "6")
    env_map.setdefault("DEEPINFER_PREFILL_ATTEMPT_INTERVAL", "1")
    env_map.setdefault("DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL", "1")
    env_map.setdefault("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS", "140")
    env_map["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "off"
    env_map.setdefault("TILELANG_DEFAULT_TARGET", "ascend")
    env_map.setdefault("GLOO_SOCKET_IFNAME", "eth0")

    driver_libs = [
        "/usr/local/Ascend/driver/lib64",
        "/usr/local/Ascend/driver/lib64/common",
        "/usr/local/Ascend/driver/lib64/driver",
    ]
    cur_ld = env_map.get("LD_LIBRARY_PATH", "")
    parts = [p for p in cur_ld.split(":") if p]
    for dl in reversed(driver_libs):
        if os.path.isdir(dl) and dl not in parts:
            parts.insert(0, dl)
    env_map["LD_LIBRARY_PATH"] = ":".join(parts)

    py_parts = [str(Path(args.deepinfer_repo).resolve()), str(ROOT / "runtime")]
    for p in env_map.get("PYTHONPATH", "").split(":"):
        if p and p not in py_parts:
            py_parts.append(p)
    env_map["PYTHONPATH"] = ":".join(py_parts)

    jit_root = Path(args.jit_cache_dir).resolve()
    jit_root.mkdir(parents=True, exist_ok=True)
    env_map.setdefault("TILELANG_CACHE_DIR", str(jit_root / "tilelang"))
    env_map.setdefault("TORCH_EXTENSIONS_DIR", str(jit_root / "torch_extensions"))
    Path(env_map["TILELANG_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(env_map["TORCH_EXTENSIONS_DIR"]).mkdir(parents=True, exist_ok=True)

    lifecycle_path = epoch / "ascend950-lifecycle.json"
    save_json(lifecycle_path, {"schema": "ascend950-service-lifecycle-v1", "environment": env_map})

    asset_cfg_path = epoch / "ascend950-service-assets.json"
    save_json(asset_cfg_path, {
        "schema": "ascend950-service-assets-v1",
        "native_repo": str(Path(args.deepinfer_repo).resolve()),
        "gated_repo": str(ROOT / "runtime"),
        "model_path": str(model_path),
        "encoder_path": str(encoder_path),
        "tokenizer_path": str(tokenizer_path),
        "thinking_mode": args.thinking_mode,
        "reasoning_effort": args.reasoning_effort,
        "model_name": args.model_name,
        "prefix_host_bridge": {
            "module_name": bridge_so.stem,
            "library_path": str(bridge_so),
            "library_sha256": digest(bridge_so),
            "host_ownership_only": True,
            "descriptor_contract": "native-fork-cow-prefix-v1",
        },
    })

    resolved_py = shutil.which(args.python) if os.sep not in str(args.python) else args.python
    resolved_py = os.path.abspath(resolved_py or args.python)
    assets_path = epoch / "ascend950-assets.json"
    save_json(assets_path, {
        "python": resolved_py,
        "lifecycle": str(lifecycle_path),
        "lifecycle_sha256": digest(lifecycle_path),
        "asset_config": str(asset_cfg_path),
        "asset_config_sha256": digest(asset_cfg_path),
    })
    return assets_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "serve"))
    p.add_argument("--epoch", type=Path, required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=18410)
    p.add_argument("--arm", choices=("native_prefix_plus_unified", "native_prefix_only", "tp_prefix"), default="native_prefix_plus_unified")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--max-num-seqs", type=int, default=4)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--prefix-budget-gib", type=float, default=3.0)
    p.add_argument("--head-cache-gib", type=float, default=6.0)
    p.add_argument("--head-cache-mode", choices=("auto_hbm", "fixed"), default="auto_hbm")
    p.add_argument("--hbm-reserve-gib", type=float, default=4.0)
    p.add_argument("--task-idle-ttl-s", type=float, default=600.0)
    p.add_argument("--engram-on-cpu", action="store_true")
    p.add_argument("--disable-auto-reuse", action="store_true")
    p.add_argument("--enable-cross-run", action="store_true")
    p.add_argument("--reasoning-effort", type=int, default=75)
    p.add_argument("--thinking-mode", choices=("thinking", "chat"), default="thinking")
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
    p.add_argument("--python", default=(os.environ.get("REDKNOT_PYTHON") or ("/opt/deepinfer-venv/bin/python3" if Path("/opt/deepinfer-venv/bin/python3").is_file() else sys.executable)))
    p.add_argument("--deepinfer-repo", default=str(ROOT))
    p.add_argument("--model-path", default=default_model_spec(), help="HuggingFace repo ID (default: deepseek-ai/DeepSeek-V4.1-Flash) or local checkpoint directory")
    p.add_argument("--model-name", default="deepseek-v4.1-flash")
    p.add_argument("--encoder-path", default=str(ROOT / "runtime/checkpoint-encoding/encoding.py"))
    p.add_argument("--bridge-so", default=str(ROOT / "runtime/prefix_host_bridge/s2_native_fork_ascend950.so"))
    p.add_argument("--jit-cache-dir", default="/tmp/rk950-jit-cache")
    args = p.parse_args()

    epoch = args.epoch.resolve()
    epoch.mkdir(parents=True, exist_ok=False)
    assets_path = build_ascend_assets(epoch, args)

    cmd = [
        args.python, "-Bu", str(SERVICE_PORT),
        args.action,
        "--arm", args.arm,
        "--assets", str(assets_path),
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
        "--reasoning-effort", str(args.reasoning_effort),
        "--thinking-mode", args.thinking_mode,
        "--min-compaction-skip-rows", str(args.min_compaction_skip_rows),
        "--min-compaction-skip-ratio", str(args.min_compaction_skip_ratio),
        "--full-pic-page-rows", str(args.full_pic_page_rows),
        "--min-capture-tokens", str(args.min_capture_tokens),
        "--auto-min-publish-tokens", str(args.auto_min_publish_tokens),
        "--retained-head-tokens", str(args.retained_head_tokens),
        "--retained-tail-tokens", str(args.retained_tail_tokens),
        "--selective-recompute-ratio", str(args.selective_recompute_ratio),
        "--selective-block-size", str(args.selective_block_size),
        "--boundary-sketch-dim", str(args.boundary_sketch_dim),
        "--span-divergence-threshold", str(args.span_divergence_threshold),
        "--block-divergence-threshold", str(args.block_divergence_threshold),
    ]
    if args.force_split_attention:
        cmd.append("--force-split-attention")
    if args.disable_sharded_capture:
        cmd.append("--disable-sharded-capture")
    if args.disable_async_receipts:
        cmd.append("--disable-async-receipts")
    if args.engram_on_cpu:
        cmd.append("--engram-on-cpu")
    if args.disable_auto_reuse:
        cmd.append("--disable-auto-reuse")
    if args.enable_cross_run:
        cmd.append("--enable-cross-run")

    visible = "" if args.action == "prepare" else "0,1,2,3,4,5,6,7"
    env = {
        **os.environ,
        "DEEPINFER_ACCELERATOR": "ascend",
        "DEEPINFER_USE_MULTIMODAL_POOL": os.environ.get("DEEPINFER_USE_MULTIMODAL_POOL", "0"),
        "CUDA_VISIBLE_DEVICES": visible,
        "ASCEND_RT_VISIBLE_DEVICES": visible,
        "HCCL_SOCKET_IFNAME": os.environ.get("HCCL_SOCKET_IFNAME", "eth0"),
        "GLOO_SOCKET_IFNAME": os.environ.get("GLOO_SOCKET_IFNAME", "eth0"),
        "HF_HUB_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop("ASCEND_VISIBLE_DEVICES", None)
    if "HCCL_IF_IP" not in env:
        try:
            import fcntl, socket, struct
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            ip = socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", b"eth0"))[20:24])
            env["HCCL_IF_IP"] = ip
        except Exception:
            pass
    if args.action == "serve":
        os.execvpe(cmd[0], cmd, env)
    run = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(run.stdout)
    if run.stderr:
        print(run.stderr, file=sys.stderr)
    sys.exit(run.returncode)


if __name__ == "__main__":
    main()
