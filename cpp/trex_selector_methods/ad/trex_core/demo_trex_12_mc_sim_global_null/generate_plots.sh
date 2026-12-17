#!/usr/bin/env bash
#
# Regenerate this demo's figure via the suite plotter's 'sweep' mode
#   ../trex_plt_utils.py sweep <csv> --lines solver ...
# using the repo's local .venv: FDR (left, with the diagonal FDR = tFDR) and
# NSEL (right) against the target FDR, one line per solver (TLARS / TOMP /
# TAFS). With no true variable the FDR is the share of trials that select
# anything. The figure is written to simulation_results/plots/.
#
# Usage:
#   ./generate_plots.sh                    # this demo's CSV (the full table)
#   ./generate_plots.sh <other.csv>        # explicit CSV, e.g. a TREX_SOLVERS table
#   ./generate_plots.sh --formats png      # extra args pass through to the plotter
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Find the repo-root .venv by walking up the directory tree.
dir="$here"
venv_python=""
while [[ "$dir" != "/" ]]; do
  if [[ -x "$dir/.venv/bin/python" ]]; then
    venv_python="$dir/.venv/bin/python"
    break
  fi
  dir="$(dirname "$dir")"
done

if [[ -z "$venv_python" ]]; then
  echo "error: no .venv/bin/python found above $here" >&2
  echo "       create it and 'pip install matplotlib pandas', then re-run." >&2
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

exec "$venv_python" "$here/../trex_plt_utils.py" sweep "$csv" \
  --x tfdr --lines solver --diagonal \
  --title 'T-Rex under the global null ($y$ independent of $X$, $n = 300$, $p = 1{,}000$): FDR and NSEL vs. tFDR' \
  --stem "$(basename "$csv" .csv)" \
  --outdir "$here/simulation_results/plots" \
  "$@"
