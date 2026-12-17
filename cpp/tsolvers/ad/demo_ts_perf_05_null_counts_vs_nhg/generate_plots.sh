#!/usr/bin/env bash
#
# Regenerate this demo's figures via the plotting module:
#   ../ts_plt_utils.py nhg
# using the repo's local .venv: the histogram and the Q-Q plot of the included
# null variables against the negative hypergeometric distribution, and the
# ECDFs of the selected null variables. Figures are written to
# simulation_results/plots/.
#
# Usage:
#   ./generate_plots.sh                          # the newest result file in data/
#   ./generate_plots.sh 4                        # the file of a 4-run test
#   ./generate_plots.sh <file.csv>               # an explicit result file
#   ./generate_plots.sh --formats png            # extra args pass through to
#                                                # ts_plt_utils.py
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

# First non-flag argument is the run count N or a CSV, else the newest
# null_counts_vs_nhg_mc*.csv in data/.
data="$here/simulation_results/data"
csv=""
if [[ $# -gt 0 && "$1" != -* ]]; then
  if [[ "$1" =~ ^[0-9]+$ ]]; then csv="$data/null_counts_vs_nhg_mc$1.csv"; else csv="$1"; fi
  shift
else
  for f in "$data"/null_counts_vs_nhg_mc*.csv; do
    [[ -f "$f" ]] || continue
    if [[ -z "$csv" || "$f" -nt "$csv" ]]; then csv="$f"; fi
  done
fi
if [[ -z "$csv" || ! -f "$csv" ]]; then
  echo "error: no result file ${csv:-null_counts_vs_nhg_mc*.csv in $data}" >&2
  exit 1
fi

# Run count for the title, taken from the file name (<stem>_mc<N>.csv).
mc="$(basename "$csv" .csv | sed -n 's/.*_mc\([0-9][0-9]*\)$/\1/p')"

exec "$venv_python" "$here/../../ts_plt_utils.py" nhg "$csv" \
  --title "T-solvers (\$L = p\$${mc:+, $mc runs})" \
  "$@"
