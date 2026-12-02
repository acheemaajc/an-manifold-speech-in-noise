#!/bin/bash
# Check (and optionally complete) an existing conda environment for the O2 jobs.
# The package itself is not installed: jobs load it from this repo (PYTHONPATH=src).
#
# Run inside an interactive job, from the repo root:
#   srun --pty -p interactive -t 0-0:30 --mem 4G bash
#   CONDA_ENV=tts_conda bash o2/setup_conda.sh             # check only
#   CONDA_ENV=tts_conda INSTALL=1 bash o2/setup_conda.sh   # also pip-install missing packages
#
# At the end it prints the BEZ_PYTHON line to export before submitting jobs.

set -euo pipefail
cd "$(dirname "$0")/.."
CONDA_ENV="${CONDA_ENV:-tts_conda}"
INSTALL="${INSTALL:-0}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
PY="$(command -v python)"
echo "Using ${PY}"

# import name -> pip name
missing=$("${PY}" - <<'PYEOF'
import sys
assert sys.version_info >= (3, 9), "Python >= 3.9 needed"
print("Python", sys.version.split()[0], file=sys.stderr)
# What the O2 jobs need (pandas/openpyxl only read the Excel sheet, done locally)
need = {"numpy": "numpy", "scipy": "scipy", "numba": "numba", "soundfile": "soundfile",
        "pytest": "pytest"}
miss = []
for mod, pkg in need.items():
    try:
        m = __import__(mod)
        print(f"  {mod:10s} {getattr(m, '__version__', 'ok')}", file=sys.stderr)
    except Exception:
        print(f"  {mod:10s} MISSING", file=sys.stderr)
        miss.append(pkg)
print(" ".join(miss))
PYEOF
)

if [ -n "${missing}" ]; then
  if [ "${INSTALL}" = "1" ]; then
    echo "Installing into ${CONDA_ENV}: ${missing}"
    "${PY}" -m pip install ${missing}
  else
    echo "Missing in ${CONDA_ENV}: ${missing}"
    echo "Rerun with INSTALL=1 to pip-install them into ${CONDA_ENV}."
    exit 1
  fi
fi

# Compiles the model (numba) and compares it with the MATLAB reference (~1 min)
PYTHONPATH="${PWD}/src" "${PY}" -m pytest -q
echo
echo "Environment ready. Before submitting jobs, run:"
echo "  export BEZ_PYTHON=${PY}"
