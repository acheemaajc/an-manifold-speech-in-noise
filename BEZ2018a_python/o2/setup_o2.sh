#!/bin/bash
# One-time setup on O2: create a Python virtual environment with the package
# and check it against the MATLAB reference tests.
#
# Run inside an interactive job, from the repo root:
#   srun --pty -p interactive -t 0-0:30 --mem 4G bash
#   PYTHON_MODULE=python/3.10.11 bash o2/setup_o2.sh      # pick a module from `module spider python`
#
# Settings: PYTHON_MODULE (module to load; leave unset to use the default python3),
#           VENV (default ~/bez2018a_venv). Use the same values when submitting jobs.

set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${VENV:-$HOME/bez2018a_venv}"

if [ -n "${PYTHON_MODULE:-}" ]; then
  module load ${PYTHON_MODULE}
fi
python3 -c 'import sys; assert sys.version_info >= (3, 9), "Python >= 3.9 needed"; print("Python", sys.version.split()[0])'

python3 -m venv "${VENV}"
source "${VENV}/bin/activate"
pip install --upgrade pip
pip install -e ".[project,test]"

# Compiles the model (numba) and compares it with the MATLAB reference (~1 min)
python -m pytest -q
echo "Environment ready: ${VENV}"
