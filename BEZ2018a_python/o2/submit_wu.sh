#!/bin/bash
# Submit the paper's neurogram simulations: 94 subjects x 20 tokens, 50 CFs, one frozen-noise
# run each, three conditions per task (see o2/run_task_wu.py).
#
# Usage (from the repo root on O2):
#   OUT_ROOT=/n/scratch/users/<x>/<user>/neurograms_wu50 BEZ_PYTHON=... bash o2/submit_wu.sh
#   TASKS=1-20 bash o2/submit_wu.sh      # pilot: the first subject
#   IDEAL=1 bash o2/submit_wu.sh         # ideal listener: 20 tasks, NO_CND only
#
# Optional settings (environment variables):
#   TASKS        task range, default all (1-1880, or 1-20 with IDEAL=1)
#   NUMCFS       CF channels, 50 (default, the paper); 128 or 3000 after make_wu_inputs.py --numcfs N
#   TIME         wall-time limit per task, default 00:45:00 (01:30:00 for 3,000 CFs)
#   MEM          memory per task, default 3G (8G for 3,000 CFs)
#   MAX_RUNNING  max concurrent tasks per array, default 500
#   CHUNK        tasks per array, default 940
#   PYTHON_MODULE, VENV, BEZ_PYTHON   as in o2/setup_o2.sh / o2/setup_conda.sh
#   DRY_RUN=1    print the sbatch commands without submitting

set -euo pipefail
cd "$(dirname "$0")/.."
: "${OUT_ROOT:?Set OUT_ROOT to an output folder (e.g. on /n/scratch)}"
IDEAL="${IDEAL:-0}"
NUMCFS="${NUMCFS:-50}"
if [ "${NUMCFS}" = "128" ] || [ "${NUMCFS}" = "50" ]; then TIME="${TIME:-00:45:00}"; MEM="${MEM:-3G}"
else TIME="${TIME:-01:30:00}"; MEM="${MEM:-8G}"; fi
[ -f "o2/data/wu/ANpopulation_wu${NUMCFS}.mat" ] || {
  echo "Missing o2/data/wu/ANpopulation_wu${NUMCFS}.mat: run o2/make_wu_inputs.py --numcfs ${NUMCFS}" >&2; exit 1; }
MAX_RUNNING="${MAX_RUNNING:-500}"
CHUNK="${CHUNK:-940}"
DRY_RUN="${DRY_RUN:-0}"
if [ "${IDEAL}" = "1" ]; then N_TASKS=20; NAME=bez_wu_ideal; else N_TASKS=1880; NAME=bez_wu; fi
[ "${NUMCFS}" = "50" ] || NAME="${NAME}${NUMCFS}"
TASKS="${TASKS:-1-${N_TASKS}}"
FIRST="${TASKS%-*}"; LAST="${TASKS#*-}"
[ "${LAST}" -le "${N_TASKS}" ] || { echo "TASKS goes beyond ${N_TASKS}" >&2; exit 1; }

[ "${DRY_RUN}" = "1" ] || mkdir -p o2/logs "${OUT_ROOT}"
start=${FIRST}
while [ "${start}" -le "${LAST}" ]; do
  end=$(( start + CHUNK - 1 )); [ "${end}" -gt "${LAST}" ] && end=${LAST}
  OFFSET=$(( start - 1 ))
  CMD=(sbatch --job-name="${NAME}" --time="${TIME}" --mem="${MEM}"
       --array="1-$(( end - OFFSET ))%${MAX_RUNNING}"
       --export="ALL,OFFSET=${OFFSET},OUT_ROOT=${OUT_ROOT},IDEAL=${IDEAL},NUMCFS=${NUMCFS}"
       o2/wu_array.sbatch)
  echo "${CMD[*]}"
  [ "${DRY_RUN}" = "1" ] || "${CMD[@]}"
  start=$(( end + 1 ))
done
echo "Tasks ${TASKS} of ${N_TASKS}."
