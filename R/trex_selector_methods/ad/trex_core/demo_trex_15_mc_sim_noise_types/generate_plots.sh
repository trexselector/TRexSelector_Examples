#!/usr/bin/env bash
#
# Regenerate this demo's figure via the plotting module:
#   ../trex_plt_utils.R  (ggplot2)
# The plotter detects the 'noise' column and draws the comparison grid: FDR
# (top) and TPR (bottom) against the SNR, one column per solver (TLARS / TOMP /
# TAFS) and one line per noise type (Gaussian, Student t(3), AR(1)). The figure
# is written to simulation_results/plots/.
#
# Usage:
#   ./generate_plots.sh                          # this demo's CSV (the full table)
#   ./generate_plots.sh <other.csv>              # explicit CSV, e.g. a TREX_SOLVERS table
#   ./generate_plots.sh --formats png            # extra args pass through to
#   ./generate_plots.sh --tfdr 0.05              # trex_plt_utils.R
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

rscript="${RSCRIPT:-$(command -v Rscript || true)}"
if [[ -z "$rscript" ]]; then
  echo "error: no Rscript found on PATH (set RSCRIPT=/path/to/Rscript)" >&2
  exit 1
fi

# First non-flag argument overrides the default CSV: the shortest
# <demo>*.csv in simulation_results/data/ (a TREX_SOLVERS run adds a suffix).
csv=""
if [[ $# -gt 0 && "$1" != -* ]]; then
  csv="$1"
  shift
else
  for f in "$here/simulation_results/data/$(basename "$here")"*.csv; do
    if [[ -f "$f" && ( -z "$csv" || ${#f} -lt ${#csv} ) ]]; then
      csv="$f"
    fi
  done
fi
if [[ ! -f "$csv" ]]; then
  echo "error: no result CSV found in $here/simulation_results/data; run the demo first." >&2
  exit 1
fi

exec "$rscript" "$here/../trex_plt_utils.R" "$csv" \
  --title 'T-Rex under three noise types (n = 300, p = 1,000, AR(1) coefficient 0.5)' \
  --legend-title 'Noise' \
  "$@"
