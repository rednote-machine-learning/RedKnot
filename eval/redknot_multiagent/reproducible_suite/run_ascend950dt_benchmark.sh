#!/usr/bin/env bash
# ==============================================================================
# RedKnot-MLA Reproducible Benchmark Entrypoint — 8x Huawei Ascend 950DT (96 GiB)
#
# Reproduces paired A/B (`Prefix Caching` vs `Prefix + RedKnot-MLA`) on real
# 8x Huawei Ascend 950DT serving DeepSeek-V4.1-Flash atop DeepInfer (CANN 9.3,
# CP8/EP8, MTP NextN=5) across GPT-Researcher, OpenCode, and Pi Agent.
#
# Presets:
#   --preset 192k     [Default] 192K Long-Context + High-Concurrency (B=8, N=16 P-Only,
#                     N=8 Coloc@192tok, 128K 5-Agent DAG; max_model_len=204800)
#   --preset 128k     128K Long-Context A/B (B=4, N=4, 96K 5-Agent DAG; max_model_len=131072)
#   --preset 28k      Fast 28K Smoke A/B (~6 min; B=4, N=8 P-Only, N=4 Coloc)
#   --preset scaling  Extended Concurrency Sweep at 128K (B=1,2,4,8,16)
#   --preset all      Run 128k + 192k sequentially and archive all receipts
#
# Options:
#   --port PORT             DeepInfer serving port (default: 18410)
#   --model-path SPEC       HuggingFace repo ID (default: deepseek-ai/DeepSeek-V4.1-Flash) or local dir
#   --out-root DIR          Raw artifact output root (default: /data/redknot_ascend950dt_repro)
#   --hbm-reserve-gib GIB   Override per-rank HBM reserve GiB (default: 4.0)
#   --batch-sizes LIST      Override comma-separated batch sizes (e.g. 4,8)
#   --p-only-requests N     Override P-Only requests per wave
#   --coloc-requests N      Override Colocated requests per wave
#   --dry-run               Run pytest gate + offline corpus/gateway validation only
#   --skip-tests            Skip tests/redknot pytest regression gate
#   --plot                  Regenerate the 3-panel hero figure after benchmarking
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

PRESET="192k"
PORT="18410"
MODEL_PATH="${REDKNOT_MODEL_PATH:-deepseek-ai/DeepSeek-V4.1-Flash}"
OUT_ROOT="/data/redknot_ascend950dt_repro"
HBM_RESERVE=""
BATCH_SIZES=""
P_ONLY_REQS=""
COLOC_REQS=""
DRY_RUN="0"
SKIP_TESTS="0"
DO_PLOT="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --hbm-reserve-gib) HBM_RESERVE="$2"; shift 2 ;;
    --batch-sizes) BATCH_SIZES="$2"; shift 2 ;;
    --p-only-requests) P_ONLY_REQS="$2"; shift 2 ;;
    --coloc-requests) COLOC_REQS="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    --skip-tests) SKIP_TESTS="1"; shift ;;
    --plot) DO_PLOT="1"; shift ;;
    -h|--help)
      sed -n "2,27p" "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# 1. CANN 9.3 & DeepInfer Ascend 950DT environment setup
export DEEPINFER_CANN_VERSION="${DEEPINFER_CANN_VERSION:-9.3.0.P256}"
if [[ -f /opt/deepinfer-build/native-env.sh ]]; then
  # shellcheck disable=SC1091
  source /opt/deepinfer-build/native-env.sh
fi
if [[ -f "${REPO_ROOT}/scripts/redknot/env_ascend950.sh" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/scripts/redknot/env_ascend950.sh"
fi

export DEEPINFER_ACCELERATOR="ascend"
export DEEPINFER_USE_MULTIMODAL_POOL="${DEEPINFER_USE_MULTIMODAL_POOL:-0}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
if [[ -z "${HCCL_IF_IP:-}" ]] && command -v ip >/dev/null 2>&1; then
  _detected_ip="$(ip -4 addr show "${HCCL_SOCKET_IFNAME}" 2>/dev/null | awk "/inet / {sub(/\/.*/, \"\", \$2); print \$2; exit}")"
  if [[ -n "${_detected_ip}" ]]; then
    export HCCL_IF_IP="${_detected_ip}"
  fi
fi
if [[ -d /host-lib64/libhrn5 ]]; then
  export RDMAV_DRIVERS="${RDMAV_DRIVERS:-/host-lib64/libhrn5}"
  export IBV_DRIVERS="${IBV_DRIVERS:-/host-lib64/libhrn5}"
fi
unset ASCEND_VISIBLE_DEVICES || true
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# 2. Resolve Python interpreter (Ascend container venv -> override -> PATH)
PY="${REDKNOT_PYTHON:-}"
if [[ -z "${PY}" ]]; then
  for _cand in \
    /opt/deepinfer-venv/bin/python3 \
    "$(command -v python3)"; do
    if [[ -n "${_cand}" && -x "${_cand}" ]]; then
      PY="${_cand}"
      break
    fi
  done
fi

echo "====================================================================="
echo " RedKnot-MLA | 8x Huawei Ascend 950DT Reproducible Benchmark Suite"
echo " Repo   : ${REPO_ROOT}"
echo " Python : ${PY}"
echo " Preset : ${PRESET} | Model: ${MODEL_PATH} | Port: ${PORT} | DryRun: ${DRY_RUN}"
echo " CANN   : ${DEEPINFER_CANN_VERSION} | HCCL_IF_IP: ${HCCL_IF_IP:-auto}"
echo "====================================================================="

# 3. Clean stale DeepInfer server on :PORT before/after live NPU runs
cleanup_ascend_service() {
  if [[ "${DRY_RUN}" == "0" ]]; then
    "${PY}" - << "PYCLEAN" || true
import os, signal, time
me = {os.getpid(), os.getppid()}
pids = []
for pid in os.listdir("/proc"):
    if not pid.isdigit(): continue
    p = int(pid)
    if p in me: continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\x00", b" ").decode(errors="ignore")
        if "deepinfer.redknot.runtime.service.serve" in cmd or "launch_ascend950.py" in cmd:
            pids.append(p)
    except Exception:
        pass
for p in pids:
    try: os.kill(p, signal.SIGTERM)
    except Exception: pass
if pids:
    time.sleep(3)
    for p in pids:
        try: os.kill(p, signal.SIGKILL)
        except Exception: pass
PYCLEAN
  fi
}
trap cleanup_ascend_service EXIT
cleanup_ascend_service

# 4. Dispatch Python benchmark orchestrator
ARGS=(
  "--preset" "${PRESET}"
  "--port" "${PORT}"
  "--model-path" "${MODEL_PATH}"
  "--out-root" "${OUT_ROOT}"
)
[[ -n "${HBM_RESERVE}" ]] && ARGS+=("--hbm-reserve-gib" "${HBM_RESERVE}")
[[ -n "${BATCH_SIZES}" ]] && ARGS+=("--batch-sizes" "${BATCH_SIZES}")
[[ -n "${P_ONLY_REQS}" ]] && ARGS+=("--p-only-requests" "${P_ONLY_REQS}")
[[ -n "${COLOC_REQS}" ]] && ARGS+=("--coloc-requests" "${COLOC_REQS}")
[[ "${DRY_RUN}" == "1" ]] && ARGS+=("--dry-run")
[[ "${SKIP_TESTS}" == "1" ]] && ARGS+=("--skip-tests")

cd "${REPO_ROOT}"
"${PY}" -u eval/redknot_multiagent/benchmarks/bench_ascend950dt_repro.py "${ARGS[@]}"

if [[ "${DO_PLOT}" == "1" && -f "${SCRIPT_DIR}/plot_redknot_hero_figures.py" ]]; then
  echo "[Plot] Regenerating 3-panel hero figure..."
  "${PY}" -u "${SCRIPT_DIR}/plot_redknot_hero_figures.py"
fi

echo "[DONE] Ascend 950DT reproducible benchmark suite finished cleanly."
