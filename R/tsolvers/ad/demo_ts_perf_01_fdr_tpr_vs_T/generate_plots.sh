#!/usr/bin/env bash
#
# Regenerate this demo's FDR/TPR figures via the plotting module:
#   ../ts_plt_utils.R  (ggplot2)
# Figures are written to simulation_results/plots/.
#
# Usage:
#   ./generate_plots.sh                          # newest fdr_tpr_vs_T_mc*.csv in data/
#   ./generate_plots.sh <other.csv>              # explicit CSV, e.g. a smoke run
#   ./generate_plots.sh --formats png            # extra args pass through to
#                                                # ts_plt_utils.R
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

rscript="${RSCRIPT:-$(command -v Rscript || true)}"
if [[ -z "$rscript" ]]; then
  echo "error: no Rscript found on PATH (set RSCRIPT=/path/to/Rscript)" >&2
  exit 1
fi

# First non-flag argument is the CSV, else the newest fdr_tpr_vs_T_mc*.csv.
data="$here/simulation_results/data"
csv=""
if [[ $# -gt 0 && "$1" != -* ]]; then
  csv="$1"
  shift
else
  for f in "$data"/fdr_tpr_vs_T_mc*.csv; do
    [[ -f "$f" ]] || continue
    if [[ -z "$csv" || "$f" -nt "$csv" ]]; then csv="$f"; fi
  done
fi
if [[ -z "$csv" || ! -f "$csv" ]]; then
  echo "error: no fdr_tpr_vs_T_mc*.csv in $data, run the demo first" >&2
  exit 1
fi

# Run count for the title, taken from the file name (<stem>_mc<N>.csv).
runs="$(basename "$csv" .csv | sed -n 's/.*_mc\([0-9][0-9]*\)$/\1/p')"
runs_label="${runs:+, $runs runs}"

exec "$rscript" "$here/../../ts_plt_utils.R" fdr-tpr "$csv" \
  --title "T-solvers (\$n = 100\$, \$L = p = 300\$, 10 coefficients of 3${runs_label})" \
  --rank 99 --p 300 --L 300 --s 10 \
  "$@"
