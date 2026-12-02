#!/bin/bash
# One Slurm array task = one subject x token of the paper's simulations: 50 CFs (NUMCFS),
# 30,000 fibers, three conditions (or the ideal listener with IDEAL=1).
# Submit through o2/submit_wu.sh, which sets the variables below.
#
#SBATCH --job-name=bez_wu
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --output=o2/logs/%x_%A_%a.out

set -euo pipefail
: "${OUT_ROOT:?set OUT_ROOT}"
OFFSET="${OFFSET:-0}"
NUMCFS="${NUMCFS:-50}"
IDEAL_FLAG=""
[ "${IDEAL:-0}" = "1" ] && IDEAL_FLAG="--ideal"
VENV="${VENV:-$HOME/bez2018a_venv}"
REPO="${SLURM_SUBMIT_DIR}"
TASK=$(( SLURM_ARRAY_TASK_ID + OFFSET ))

if [ -n "${PYTHON_MODULE:-}" ]; then
  module load ${PYTHON_MODULE}
fi
if [ -n "${BEZ_PYTHON:-}" ]; then
  PY="${BEZ_PYTHON}"
elif [ -f "${VENV}/bin/activate" ]; then
  source "${VENV}/bin/activate"
  PY=python
else
  echo "Set BEZ_PYTHON (o2/setup_conda.sh) or create ${VENV} (o2/setup_o2.sh)" >&2
  exit 1
fi
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "${NUMBA_CACHE_DIR}"' EXIT

echo "host $(hostname)  task ${TASK}  ideal ${IDEAL:-0}  numcfs ${NUMCFS}"
"${PY}" "${REPO}/o2/run_task_wu.py" --task "${TASK}" --out-root "${OUT_ROOT}" --numcfs "${NUMCFS}" ${IDEAL_FLAG}
