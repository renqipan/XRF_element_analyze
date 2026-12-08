#!/usr/bin/env bash
# Analyze top-level MCA/CSV spectra; save element plots and five-line TXT blocks (last line blank).
# Tube target defaults to Ag in batch configuration; override with --tube-target Cu.
# Pass --pearson_residual_flag True to include Pearson residuals in spectrum_fit.png (default: False).
set -euo pipefail
XRF_PROJECT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

venv_python="$XRF_PROJECT_DIR/.venv/bin/python"
windows_bash=false
if [[ "${OS:-}" == Windows_NT || "${OSTYPE:-}" == msys* || "${OSTYPE:-}" == cygwin* ]]; then
  windows_bash=true
  venv_python="$XRF_PROJECT_DIR/.venv/Scripts/python.exe"
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
  python_command=("$PYTHON_BIN")
  if [[ "$windows_bash" == true && "$PYTHON_BIN" == *\\* ]]; then
    python_command=("$(cygpath -u "$PYTHON_BIN")")
  fi
elif [[ -x "$venv_python" || ( "$windows_bash" == true && -f "$venv_python" ) ]]; then
  python_command=("$venv_python")
elif [[ "$windows_bash" == true ]] && command -v py >/dev/null 2>&1; then
  python_command=(py -3)
elif [[ "$windows_bash" == true ]] && command -v python >/dev/null 2>&1; then
  python_command=(python)
elif command -v python3 >/dev/null 2>&1; then
  python_command=(python3)
elif command -v python >/dev/null 2>&1; then
  python_command=(python)
else
  printf '%s\n' 'Python 3 not found. Install Python or set PYTHON_BIN to a Python executable.' >&2
  exit 127
fi
export OPENBLAS_NUM_THREADS="${XRF_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${XRF_BLAS_THREADS:-1}"
exec "${python_command[@]}" -X utf8 -m xrf_analyzer.batch \
  --input-dir "${XRF_INPUT_DIR:-$XRF_PROJECT_DIR/XRF_SDD}" \
  --output-dir "${XRF_OUTPUT_DIR:-$XRF_PROJECT_DIR/XRF_Analyze_results}" \
  --calibration "${CALIBRATION_FILE:-$XRF_PROJECT_DIR/data/calibration.csv}" \
  --sensitivity "${SENSITIVITY_FILE:-$XRF_PROJECT_DIR/data/xrf_relative_sensitivity.csv}" \
  --config "${XRF_CONFIG:-$XRF_PROJECT_DIR/configs/default.json}" \
  "$@"
