#!/usr/bin/env bash
# ==============================================================================
# RedKnot-MLA + DeepInfer Environment Setup (NVIDIA SM80/SM89/SM90 — L20Y / H200)
# Usage: source scripts/redknot/env_nvidia.sh
# ==============================================================================

_RK_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DEEPINFER_ROOT="$(cd "${_RK_SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${DEEPINFER_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

export DEEPINFER_ACCELERATOR="nvidia"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"

# Optional local cluster paths (override via environment if different)
if [[ -n "${CUDA_HOME:-}" && -d "${CUDA_HOME}/lib64" ]]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi

# RedKnot-MLA production defaults (Technical Report Section 3.7)
export REDKNOT_FULL_PIC_PAGE_ROWS="${REDKNOT_FULL_PIC_PAGE_ROWS:-4096}"
export REDKNOT_MIN_COMPACTION_SKIP_ROWS="${REDKNOT_MIN_COMPACTION_SKIP_ROWS:-256}"
export REDKNOT_MIN_COMPACTION_SKIP_RATIO="${REDKNOT_MIN_COMPACTION_SKIP_RATIO:-0.20}"
export REDKNOT_AUTO_MIN_PUBLISH_TOKENS="${REDKNOT_AUTO_MIN_PUBLISH_TOKENS:-1024}"
export REDKNOT_HEAD_CACHE_MODE="${REDKNOT_HEAD_CACHE_MODE:-auto_hbm}"
export REDKNOT_HBM_RESERVE_GIB="${REDKNOT_HBM_RESERVE_GIB:-9.0}"
export REDKNOT_KERNEL_BACKEND="${REDKNOT_KERNEL_BACKEND:-triton_sm90}"

echo "[RedKnot-MLA/NVIDIA] DEEPINFER_ROOT=${DEEPINFER_ROOT} | backend=${REDKNOT_KERNEL_BACKEND} | reserve=${REDKNOT_HBM_RESERVE_GIB}GiB"
