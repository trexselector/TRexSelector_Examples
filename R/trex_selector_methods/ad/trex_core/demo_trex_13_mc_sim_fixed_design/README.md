# Demo 13: Monte Carlo Simulation on One Fixed Design (R)

## Purpose

The Terminating-Random Experiments (T-Rex) selector aims to control the false discovery rate (FDR), the expected share
of false selections among all selections. [Demo 02](../demo_trex_02_mc_sim_fixed_support/README.md) draws a new design
matrix $\boldsymbol{X}$ in every Monte Carlo (MC) trial, so its FDR and true positive rate (TPR) average over designs
and noise. This demo draws $\boldsymbol{X}$ once and keeps it, and only the noise and the dummies of the selector
change from trial to trial. The FDR and TPR are then those of one design, and the comparison with demo 02 at the same
signal-to-noise ratio (SNR) shows how far a single design moves them away from the average over designs. R port of
[the C++ demo](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_13_mc_sim_fixed_design/README.md),
using the `TRexSelector` package.

---

## Data Generation Parameters

- $n = 300$ observations and $p = 1{,}000$ predictors with independent standard normal entries. Every trial draws
  $\boldsymbol{X}$ with `set.seed(700024)` and `rnorm()`, so all trials see the same matrix.
- The true support of demo 02, $s = 10$ indices from `make_support_random(s, p, seed = 24)`, with unit coefficients
  $\beta_j = 1$.
- The response is $\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$ with Normal noise of
  variance $\sigma^2 = \mathrm{var}(\boldsymbol{X}\boldsymbol{\beta}) / \mathrm{SNR}$, the calibration of
  `dgp_gauss_snr()`. Because $\boldsymbol{X}$ and $\boldsymbol{\beta}$ are fixed, the noise level of an SNR is the
  same in every trial, and the console prints it.
- $\mathrm{SNR} \in \lbrace0.1, 0.5, 1, 2, 5\rbrace$ and a target FDR of $0.1$, as in demo 02.

The three languages draw their data with their own generators, so each of them studies a design of its own.

---

## Selector

The selector runs with the control of demo 02.

```text
K                        = 20L        # random experiments
max_dummy_multiplier     = 10L        # cap on L
dummy_distribution       = trex_dummy_distribution("NORMAL")
lloop_strategy           = "STANDARD" # fresh dummies in every L-loop iteration
use_max_T_stop           = TRUE
tloop_stagnation_stop    = TRUE       # stop after 7 unchanged T-loop iterations
tloop_max_stagnant_steps = 7L
opt_thresh               = 0.75
tFDR                     = 0.1
```

The base solvers are terminating least-angle regression (TLARS), terminating orthogonal matching pursuit (TOMP) and
terminating adaptive forward stepwise (TAFS) with $\rho = 0.3$. They carry the row names of demo 02, `TLARS`,
`TOMP` and `TAFS_rho_0.3`.

---

## Monte Carlo Design

Trial $m = 1, \ldots, 200$ at SNR index $i = 1, \ldots, 5$ draws its noise after `set.seed()` with the data seed
$24 + 1{,}000\,(i - 1) + m - 1$, the seeds of demo 02, and the selector is seeded with the same number, so every cell
is reproducible. Every finished cell is cached in `simulation_results/cache/`, and a stopped run resumes at the first
missing cell. A completed run removes the cache.

### Why This Size

The size of demo 02 keeps the two demos comparable cell by cell. With 200 trials per (solver, SNR) cell the standard
error of a mean is the standard deviation over the trials divided by $\sqrt{200} \approx 14$. The full run has 15
cells and 3,000 selector runs.

---

## Output Files

Written to `simulation_results/data/`:

- `demo_trex_13_mc_sim_fixed_design_trex_results_n300_p1000_stagnation_window_7.txt` with the console table, an FDR
  and a TPR row per solver and one column per SNR.
- `demo_trex_13_mc_sim_fixed_design_trex_results_n300_p1000_stagnation_window_7.csv`, a tidy long table with the
  columns `solver,metric,snr,value` and the metrics `FDR` and `TPR`, the layout of demo 02.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_core/demo_trex_13_mc_sim_fixed_design/demo_trex_13_mc_sim_fixed_design.R
Rscript "$demo"                          # full run, 200 trials per cell
TREX_NUM_MC=2 Rscript "$demo"            # smoke run, 2 trials per cell
TREX_SOLVERS=TLARS,TOMP Rscript "$demo"  # a subset of the solvers
```

The trials of a cell run in parallel on `TREX_NUM_WORKERS` worker processes (default 8, the first command-line
argument overrides it), each running the selector single-threaded. A `TREX_SOLVERS` selection writes its tables to
files with the suffix of the selected names, for example `_tlars`. The script sources `../../../mc_runtime.R`,
`../../../support_generators.R`, `../../../simulation_utils.R` and `../trex_sim_utils.R`.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit a4c623c8
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 2 min 23 s on
8 workers.

![FDR and TPR against the SNR on one fixed design](simulation_results/plots/demo_trex_13_mc_sim_fixed_design_trex_results_n300_p1000_stagnation_window_7_fdr_tpr_vs_snr.png)

- All three solvers keep the FDR at or below the target at every SNR. The highest FDR is 0.068 (TLARS at SNR 1).
- At SNR 0.1 the solvers select almost nothing (TPR 0.004, FDR 0.04). The TPR is 0.20 to 0.22 at SNR 0.5, 0.70 to
  0.89 at SNR 1 and 1.00 at SNR 2 and 5.
- Design 1 of [demo 14](../demo_trex_14_mc_sim_fixed_designs/README.md) is this design and repeats these trials, so the
  ten designs there show where this one stands. Its TPR lies inside the range of the ten designs at every SNR, at
  SNR 1 with 0.70 against a mean of 0.72 for TLARS, 0.89 against 0.86 for TOMP and 0.86 against 0.88 for TAFS. Its
  TLARS FDR at SNR 1 and 2 is the highest of the ten designs (0.068 and 0.053, while the means over the designs stay
  below 0.04).

`./generate_plots.sh` also writes a grouped view with one column per solver next to this figure.

### Agreement with C++

Each language draws its own fixed design, so the gaps contain the difference between two designs as well as the
Monte Carlo noise. The FDR differs from the
[C++ run](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_13_mc_sim_fixed_design/README.md) by at
most 0.047 (TOMP at SNR 0.5). The TPR differs by up to 0.17 at SNR 0.5, where the C++ design gives the highest TPR
of its ten designs in demo 14 (TLARS, 0.20 against 0.37), and by up to 0.10 at SNR 1 (TLARS, 0.70 against 0.80).
