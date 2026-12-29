"""Start the relocated OpenCode/DeepInfer service as one foreground owner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
SOURCE = REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from deepinfer.redknot.runtime.service.build_config import build


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, record):
    with path.open("x") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
        f.write("\n")


def environment(assets, cpu, *, engram_gpu=None):
    life = read(assets["lifecycle"])
    if digest(assets["lifecycle"]) != assets["lifecycle_sha256"]:
        raise RuntimeError("Native deployment lifecycle changed")
    env = dict(os.environ)
    # Retain only model/driver/runtime variables from the known working service.
    launch_keys = {"CC","CXX","CUDAHOSTCXX","VIRTUAL_ENV","PATH","LD_LIBRARY_PATH","CPATH",
                   "CPLUS_INCLUDE_PATH","PYTHONPATH","OMP_NUM_THREADS","TILELANG_CACHE_DIR",
                   "TRITON_CACHE_DIR","TORCH_EXTENSIONS_DIR","EP_JIT_CACHE_DIR","CUTE_DSL_CACHE_DIR"}
    env.update({k:v for k,v in life["environment"].items() if k in launch_keys or
                k.startswith(("CUDA_", "NCCL_", "GLOO_", "DEEPINFER_", "TORCH_CUDA_",
                              "ASCEND_", "HCCL_", "SHMEM_", "ATB_", "PYTORCH_NPU_",
                              "TILELANG_", "TASK_QUEUE_", "REDKNOT_", "RDMAV_", "IBV_"))})
    visible = "" if cpu else "0,1,2,3,4,5,6,7"
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               REDKNOT_CAPTURE_MODEL_SETTINGS="1",
               CUDA_VISIBLE_DEVICES=visible,
               DEEPINFER_USE_NEXTN_DECODE="5", DEEPINFER_ENFORCE_EAGER="0",
               DEEPINFER_DFLASH_ENFORCE_EAGER="0", DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off")
    if env.get("DEEPINFER_ACCELERATOR") == "ascend" or os.path.exists("/dev/davinci0"):
        env["ASCEND_RT_VISIBLE_DEVICES"] = visible
        env["DEEPINFER_ACCELERATOR"] = "ascend"
    if engram_gpu is not None:
        env["DEEPINFER_ENGRAM_FORCE_GPU_STORAGE"] = "1" if engram_gpu else "0"
    asset_cfg = read(assets["asset_config"])
    native_repo = str(asset_cfg.get("native_repo", "") or "")
    has_local_ext = any((REPO_ROOT / "deepinfer" / "_so").rglob("_C*.so")) if (REPO_ROOT / "deepinfer" / "_so").is_dir() else False
    if native_repo and Path(native_repo).is_dir() and not has_local_ext:
        env["REDKNOT_OVERLAY_ROOT"] = str(REPO_ROOT)
        env["REDKNOT_SM90_BASE_REPO"] = native_repo
        env["PYTHONPATH"] = os.pathsep.join(
            [p for p in (str(REPO_ROOT / "scripts/redknot/_sm90_compat"), "/tmp/dg_fp32_patch" if Path("/tmp/dg_fp32_patch").is_dir() else "", native_repo, str(REPO_ROOT), env.get("PYTHONPATH", "")) if p]
        )
    else:
        env["PYTHONPATH"] = os.pathsep.join([p for p in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if p])
    return env


def configure(args, assets):
    root = args.epoch.resolve()
    root.mkdir(exist_ok=True, parents=True)
    config = root/"config.json"
    if config.exists():
        raise RuntimeError("Use a new service epoch directory")
    cross_run=bool(args.enable_cross_run and not args.disable_cross_run)
    build(assets["asset_config"], config, strategy=args.arm, port=args.port,
          host=args.host,
          output_dir=root/"execution", package_root=SOURCE, receipt_dir=root/"operators",
          gpu_memory_utilization=args.gpu_memory_utilization,
          max_model_len=args.max_model_len,
          max_num_seqs=args.max_num_seqs,
          max_num_batched_tokens=args.max_num_batched_tokens,
          native_prefix_budget_bytes=int(args.prefix_budget_gib * (1<<30)),
          head_cache_bytes=int(args.head_cache_gib * (1<<30)),
          head_cache_mode=args.head_cache_mode,
          hbm_reserve_bytes=int(args.hbm_reserve_gib * (1<<30)),
          task_idle_ttl_s=args.task_idle_ttl_s,
          auto_reuse_enabled=not args.disable_auto_reuse,
          cross_run_reuse=cross_run,
          min_compaction_skip_rows=args.min_compaction_skip_rows,
          min_compaction_skip_ratio=args.min_compaction_skip_ratio,
          full_pic_page_rows=args.full_pic_page_rows,
          min_capture_tokens=args.min_capture_tokens,
          auto_min_publish_tokens=args.auto_min_publish_tokens,
          full_pic_retained_head_tokens=args.retained_head_tokens,
          full_pic_retained_tail_tokens=args.retained_tail_tokens,
          full_pic_selective_recompute_ratio=args.selective_recompute_ratio,
          full_pic_selective_block_size=args.selective_block_size,
          full_pic_boundary_sketch_dim=args.boundary_sketch_dim,
          full_pic_span_divergence_threshold=args.span_divergence_threshold,
          full_pic_block_divergence_threshold=args.block_divergence_threshold,
          use_native_sparse_attention=not args.force_split_attention,
          sharded_capture=not args.disable_sharded_capture,
          async_receipts=not args.disable_async_receipts)
    # Both fresh arms retain the code-agent's original high-effort thinking mode.
    cfg=read(config)
    cfg["thinking_mode"]=args.thinking_mode
    cfg["reasoning_effort"]=args.reasoning_effort
    config.write_text(json.dumps(cfg,indent=2)+"\n")
    return config


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action", choices=("serve","prepare"))
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--epoch", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--arm", choices=("native_prefix_only","native_prefix_plus_unified","tp_prefix"), required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.60)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--prefix-budget-gib", type=float, default=4.0)
    parser.add_argument("--head-cache-gib", type=float, default=6.0)
    parser.add_argument("--head-cache-mode", choices=("auto_hbm","fixed"), default="auto_hbm",
                        help="auto_hbm probes remaining HBM after warmup to maximize per-task KV residency")
    parser.add_argument("--hbm-reserve-gib", type=float, default=4.0,
                        help="Safety workspace headroom per GPU kept free when --head-cache-mode=auto_hbm")
    parser.add_argument("--task-idle-ttl-s", type=float, default=600.0,
                        help="Auto-release idle task KV cache after this many seconds (0 disables)")
    parser.add_argument("--engram-on-cpu", action="store_true", help="Store 189GiB Engram tables in Host DRAM via RDMA")
    parser.add_argument("--disable-auto-reuse", action="store_true")
    parser.add_argument("--enable-cross-run", action="store_true", help="Allow KV reuse across different task/run_id namespaces")
    parser.add_argument("--disable-cross-run", action="store_true", help="Force strict task-scoped KV isolation (default)")
    parser.add_argument("--reasoning-effort", type=int, default=75,
                        help="Thinking intensity written into the chat template (50=low, 75=high, 100=max)")
    parser.add_argument("--thinking-mode", choices=("thinking", "chat"), default="thinking",
                        help="thinking = emit a reasoning trace before the answer; chat = answer directly")
    parser.add_argument("--min-compaction-skip-rows", type=int, default=256,
                        help="Minimum skipped rows required to trigger deep compaction")
    parser.add_argument("--min-compaction-skip-ratio", type=float, default=0.20,
                        help="Minimum skip ratio required to trigger deep compaction")
    parser.add_argument("--full-pic-page-rows", type=int, default=4096,
                        help="Rows per deep-state physical page (multiple of 128; larger cuts control-plane overhead)")
    parser.add_argument("--min-capture-tokens", type=int, default=256,
                        help="Minimum document token length eligible for 37-layer donor capture")
    parser.add_argument("--auto-min-publish-tokens", type=int, default=256,
                        help="Minimum document token length registered in AutoSpanMatcher")
    parser.add_argument("--retained-head-tokens", type=int, default=128,
                        help="Leading tokens retained per cross-prefix matched span (SWA boundary guard)")
    parser.add_argument("--retained-tail-tokens", type=int, default=128,
                        help="Trailing tokens retained per matched span (SWA/DFlash tail guard)")
    parser.add_argument("--selective-recompute-ratio", type=float, default=0.06,
                        help="Fraction of interior blocks retained via L2-boundary divergence sketch")
    parser.add_argument("--selective-block-size", type=int, default=256,
                        help="Block size (aligned to 8) for divergence-guided interior retention")
    parser.add_argument("--boundary-sketch-dim", type=int, default=64,
                        help="Rademacher-JL sketch dimension captured at compaction boundary")
    parser.add_argument("--span-divergence-threshold", type=float, default=0.0,
                        help="Reject skipping a span if median L2 divergence exceeds threshold (0 disables)")
    parser.add_argument("--block-divergence-threshold", type=float, default=0.0,
                        help="Always retain interior blocks whose mean L2 divergence exceeds threshold (0 disables)")
    parser.add_argument("--force-split-attention", action="store_true",
                        help="Force legacy PyTorch split_attention TP backend instead of native sparse MLA")
    parser.add_argument("--disable-sharded-capture", action="store_true",
                        help="Disable CP-sharded SWA/global_raw capture (fallback to replicated full all-gather)")
    parser.add_argument("--disable-async-receipts", action="store_true",
                        help="Write CP0 operator JSON receipts synchronously inside prefill critical path")
    a=parser.parse_args()
    assets=read(a.assets)
    if digest(assets["asset_config"])!=assets["asset_config_sha256"]:
        raise RuntimeError("Native model/codec asset reference changed")
    if not 1024<=a.port<=65535:
        raise ValueError("Invalid unprivileged loopback port")
    cfg=configure(a,assets)
    engram_gpu = False if a.engram_on_cpu else None
    env=environment(assets, a.action=="prepare", engram_gpu=engram_gpu)
    python=assets["python"]
    command=[python, "-Bu", "-m", "deepinfer.redknot.runtime.service.serve", "--config", str(cfg)]
    plan_path=a.epoch/"service-plan.json"
    plan=dict(schema="pure-native-unified-head-service-plan-v1", command=command, strategy=a.arm,
              service_config=str(cfg), service_config_sha256=digest(cfg),
              native_environment_ref={"path":assets["lifecycle"],"sha256":assets["lifecycle_sha256"]},
              service_output_dir=str(cfg.parent/"execution"), 
              native_environment_key_names=sorted(k for k in env if k.startswith("DEEPINFER_")),
              environment_values_printed=False, CP=8, EP=8, DP=1,max_num_seqs=a.max_num_seqs, 
              actual_cuda_graph_receipts_required=True,
              native_prefix_bytes=int(a.prefix_budget_gib*(1<<30)),
              head_page_budget_bytes=int(a.head_cache_gib*(1<<30)),
              head_cache_mode=a.head_cache_mode,
              hbm_reserve_bytes=int(a.hbm_reserve_gib*(1<<30)),
              task_idle_ttl_s=a.task_idle_ttl_s,
              cross_run_reuse=bool(a.enable_cross_run and not a.disable_cross_run),
              engram_force_gpu_storage=env.get("DEEPINFER_ENGRAM_FORCE_GPU_STORAGE"),
              auto_reuse_enabled=not a.disable_auto_reuse,
              standalone_prebuilds=False,numerical_reference_model_passes=0,
              configured_pic_compute_mode=read(cfg)["pic_compute_mode"], cold_start=True)
    write(plan_path,plan)
    env["REDKNOT_SERVICE_PLAN_SHA256"]=digest(plan_path)
    if a.action=="serve":
        os.execve(python,command,env)
    print(json.dumps(plan))


if __name__=="__main__":
    main()
