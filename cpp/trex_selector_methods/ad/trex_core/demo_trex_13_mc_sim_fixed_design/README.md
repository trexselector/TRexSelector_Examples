# Demo 13: Monte Carlo Simulation on One Fixed Design

## Purpose

The Terminating-Random Experiments (T-Rex) selector aims to control the false discovery rate (FDR), the expected share
of false selections among all selections. [Demo 02](../demo_trex_02_mc_sim_fixed_support/README.md) draws a new design
matrix $\boldsymbol{X}$ in every Monte Carlo (MC) trial, so its FDR and true positive rate (TPR) average over designs
and noise. This demo draws $\boldsymbol{X}$ once and keeps it, and only the noise and the dummies of the selector
change from trial to trial. The FDR and TPR are then those of one design, and the comparison with demo 02 at the same
signal-to-noise ratio (SNR) shows how far a single design moves them away from the average over designs.

---

## Data Generation Parameters

- $n = 300$ observations and $p = 1{,}000$ predictors with independent standard normal entries. `SyntheticData` draws
  $\boldsymbol{X}$ from the fixed seed `X_seed = 700024` in every trial, so all trials see the same matrix.
- The true support of demo 02, $s = 10$ indices drawn once with `std::mt19937(24)`, with unit coefficients
  $\beta_j = 1$.
- The response is $\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$ with Normal noise of
  variance $\sigma^2 = \mathrm{var}(\boldsymbol{X}\boldsymbol{\beta}) / \mathrm{SNR}$. Because $\boldsymbol{X}$ and
  $\boldsymbol{\beta}$ are fixed, the noise level of an SNR is the same in every trial, and the console prints it.
- $\mathrm{SNR} \in \lbrace0.1, 0.5, 1, 2, 5\rbrace$ and a target FDR of $0.1$, as in demo 02.

The three languages draw their data with their own generators, so each of them studies a design of its own.

---

## Selector

The selector runs with the control of demo 02.

```text
K                        = 20         # random experiments
max_dummy_multiplier     = 10         # cap on L
dummy_distribution       = normal()
lloop_strategy           = STANDARD   # fresh dummies in every L-loop iteration
use_max_T_stop           = true
tloop_stagnation_stop    = true       # stop after 7 unchanged T-loop iterations
tloop_max_stagnant_steps = 7
opt_thresh               = 0.75
tFDR                     = 0.1
```

The base solvers are terminating least-angle regression (TLARS), terminating orthogonal matching pursuit (TOMP) and
terminating adaptive forward stepwise (TAFS) with $\rho = 0.3$. They carry the row names of demo 02, `TLARS`,
`TOMP` and `TAFS_rho_0.3`.

---

## Monte Carlo Design

Trial $m = 0, \ldots, 199$ at SNR index $i = 0, \ldots, 4$ draws its noise with the data seed $24 + 1{,}000\,i + m$,
the seeds of demo 02, and the selector is seeded with the same number, so every cell is reproducible. Every finished
cell is cached in `simulation_results/cache/`, and a stopped run resumes at the first missing cell. A completed run
removes the cache.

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
cd TRexSelector_Examples/cpp
cmake --build build/release --target demo_trex_13_mc_sim_fixed_design

dir=build/release/bin/trex_selector_methods/ad/trex_core/demo_trex_13_mc_sim_fixed_design
bin=$dir/demo_trex_13_mc_sim_fixed_design
"$bin"                         # full run, 200 trials per cell
TREX_NUM_MC=2 "$bin"           # smoke run, 2 trials per cell
TREX_SOLVERS=TLARS,TOMP "$bin" # a subset of the solvers
```

The trials of a cell run in parallel on `TREX_NUM_WORKERS` Open Multi-Processing (OpenMP) threads (default 8). A
`TREX_SOLVERS` selection writes its tables to files with the suffix of the selected names, for example `_tlars`.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit a4c623c8
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 2 min 23 s on
8 threads.

![FDR and TPR against the SNR on one fixed design](simulation_results/plots/demo_trex_13_mc_sim_fixed_design_trex_results_n300_p1000_stagnation_window_7_fdr_tpr_vs_snr.png)

- All three solvers keep the FDR at or below the target at every SNR. The highest FDR is 0.055 (TLARS at SNR 1).
- No solver selects anything at SNR 0.1. The TPR is 0.29 to 0.37 at SNR 0.5, 0.80 to 0.86 at SNR 1, 0.99 to 1.00 at
  SNR 2 and 1.00 at SNR 5.
- Design 1 of [demo 14](../demo_trex_14_mc_sim_fixed_designs/README.md) is this design and repeats these trials, so the
  ten designs there show where this one stands. At SNR 0.5 it gives the highest TPR of the ten designs for all three
  solvers (0.29 to 0.37 against a mean of 0.21 to 0.26 over the designs). At SNR 1 it lies inside their range, with
  0.80 against a mean of 0.71 for TLARS, 0.84 against 0.86 for TOMP and 0.86 against 0.87 for TAFS.

`./generate_plots.sh` also writes a grouped view with one column per solver next to this figure.
