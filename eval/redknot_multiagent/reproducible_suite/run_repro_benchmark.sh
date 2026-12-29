#!/usr/bin/env bash
# ==============================================================================
# RedKnot-MLA Reproducible Benchmark Suite Entrypoint (8x NVIDIA L20Y / DeepInfer)
#
# Reproduces all verified A/B (`Prefix-Only` vs 4-Layer `RedKnot-MLA`) tracks:
#   --track 3agents_2x : GPT-Researcher + OpenCode + Pi (28K real corpora, B=8/16,
#                        P-Only + Colocated + 5-Agent GPTR DAG + PD curves, ~22 min)
#   --track swepro200  : Full SWE-bench Pro V2 (100 OpenCode + 100 Pi x 2 Arms, B=16)
#   --track pd_curve   : Isolated P/D curves & optimal PD ratio selector (4P4D..1P7D)
#   --track all        : Runs 3agents_2x + pd_curve + swepro200 sequentially
#
# Options:
#   --port PORT             Service port (default: 18410)
#   --hbm-reserve-gib GIB   Per-rank HBM headroom reserve (default: 9.0)
#   --out-root DIR          Root output directory (default: /data/temp)
#   --dry-run               Validate real corpora, scripts, and Layer-1 gateway offline
#   --restore-gpu-keeper    Stop :PORT and start 8-GPU occupancy keeper (70-90%) on exit
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PY="${REDKNOT_PYTHON:-$(command -v python3)}"
if [[ ! -x "${PY}" ]]; then
  PY="$(command -v python3)"
fi

TRACK="3agents_2x"
PORT="18410"
HBM_RESERVE="9.0"
OUT_ROOT="/data/temp"
DRY_RUN="0"
RESTORE_KEEPER="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --track) TRACK="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --hbm-reserve-gib) HBM_RESERVE="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    --restore-gpu-keeper) RESTORE_KEEPER="1"; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

cleanup_and_keep_gpus() {
  if [[ "${RESTORE_KEEPER}" == "1" && "${DRY_RUN}" == "0" ]]; then
    echo "[$(date '+%F %T')] Stopping :${PORT} service and starting 8-GPU keeper (70-90%)..."
    pkill -f "[d]eepinfer[.]redknot[.]runtime[.]service[.]serve" || true
    sleep 5
    pkill -9 -f "[d]eepinfer[.]redknot[.]runtime[.]service[.]serve" || true
    sleep 3
    if [[ -f /tmp/start_gpu_keeper.sh ]]; then
      bash /tmp/start_gpu_keeper.sh || true
      sleep 5
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
    fi
  fi
}
trap cleanup_and_keep_gpus EXIT

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}"

echo "==================================================================="
echo " RedKnot-MLA Reproducible Benchmark Suite"
echo " Repo   : ${REPO_ROOT}"
echo " Python : ${PY}"
echo " Track  : ${TRACK} | Port: ${PORT} | HBM Reserve: ${HBM_RESERVE} GiB | DryRun: ${DRY_RUN}"
echo "==================================================================="

if [[ "${DRY_RUN}" == "1" ]]; then
  "${PY}" -Bu eval/redknot_multiagent/benchmarks/bench_3agents_2x_qps_repro.py \
    --dry-run --target-tokens 28000 --batch-sizes 8,16 --out "${OUT_ROOT}/bench_3agents_2x_qps_v1"
  "${PY}" -Bu "${SCRIPT_DIR}/collect_results.py" --dry-run --suite-dir "${SCRIPT_DIR}"
  echo "[Dry-Run] Reproducible benchmark suite verified cleanly!"
  exit 0
fi

# Stop GPU keeper before launching inference benchmarks
pkill -f "[g]pu_keeper_70_90.py" 2>/dev/null || true
sleep 2

run_3agents_2x() {
  echo "[$(date '+%F %T')] >>> Track: 3agents_2x (GPT-Researcher + OpenCode + Pi, 28K, B=8/16)"
  "${PY}" -Bu eval/redknot_multiagent/benchmarks/bench_3agents_2x_qps_repro.py \
    --port "${PORT}" \
    --target-tokens 28000 \
    --batch-sizes 8,16 \
    --dag-tasks 4 \
    --dag-max-tokens 256 \
    --hbm-reserve-gib "${HBM_RESERVE}" \
    --out "${OUT_ROOT}/bench_3agents_2x_qps_v1"
}

run_pd_curve() {
  echo "[$(date '+%F %T')] >>> Track: pd_curve (4P4D / 3P5D / 2P6D / 1P7D @ B=8,16)"
  "${PY}" -Bu eval/redknot_multiagent/benchmarks/reproduce_pd_disagg_benchmark.py \
    --port "${PORT}" \
    --batch-sizes 8,16 \
    --pd-ratios 4P4D,3P5D,2P6D,1P7D \
    --out "${OUT_ROOT}/redknot_pd_repro_b8_b16.json"
}

run_swepro200() {
  echo "[$(date '+%F %T')] >>> Track: swepro200 (100 OpenCode + 100 Pi x 2 Arms, B=16)"
  "${PY}" -Bu eval/redknot_multiagent/benchmarks/run_swepro_100_b16_pd_master.py \
    --port "${PORT}" \
    --workers 16 \
    --limit 100 \
    --arms prefix_only,redknot_mla \
    --agents opencode,pi \
    --opencode-timeout-s 900 \
    --pi-timeout-s 600 \
    --out "${OUT_ROOT}/swepro100_b16_pd_eval_v1"
}

case "${TRACK}" in
  3agents_2x) run_3agents_2x ;;
  pd_curve)   run_pd_curve ;;
  swepro200)  run_swepro200 ;;
  all)
    run_3agents_2x
    run_pd_curve
    run_swepro200
    ;;
  *)
    echo "[ERROR] Unknown --track '${TRACK}' (choose: 3agents_2x | pd_curve | swepro200 | all)" >&2
    exit 2
    ;;
esac

echo "[$(date '+%F %T')] >>> Collecting & packaging verified results into ${SCRIPT_DIR}/results/"
"${PY}" -Bu "${SCRIPT_DIR}/collect_results.py" \
  --suite-dir "${SCRIPT_DIR}" \
  --swepro-dir "${OUT_ROOT}/swepro100_b16_pd_eval_v1" \
  --agents3-dir "${OUT_ROOT}/bench_3agents_2x_qps_v1" \
  --pd-json "${REPO_ROOT}/eval/redknot_multiagent/benchmarks/redknot_pd_repro_b8_b16.json"

echo "[$(date '+%F %T')] === ALL REQUESTED BENCHMARK TRACKS COMPLETED & PACKAGED ==="
