# Demo 14: Monte Carlo Simulation on Ten Fixed Designs (R)

## Purpose

The Terminating-Random Experiments (T-Rex) selector aims to control the false discovery rate (FDR), the expected share
of false selections among all selections. [Demo 02](../demo_trex_02_mc_sim_fixed_support/README.md) draws a new design
matrix $\boldsymbol{X}$ in every Monte Carlo (MC) trial, so its FDR averages over designs and noise.
[Demo 13](../demo_trex_13_mc_sim_fixed_design/README.md) keeps one design. This demo keeps ten designs
$d = 1, \ldots, 10$ and runs many noise draws on each of them, so every design gets its own FDR and true positive rate
(TPR). R port of
[the C++ demo](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_14_mc_sim_fixed_designs/README.md),
using the `TRexSelector` package.

The ten designs are independent draws of the random design of demo 02, so their mean FDR estimates the random-design
FDR of demo 02. The minimum and maximum over the designs show whether every single design keeps the FDR at the
target, which an average over designs cannot show.

---

## Data Generation Parameters

- $n = 300$ observations and $p = 1{,}000$ predictors with independent standard normal entries. Every trial draws
  $\boldsymbol{X}$ of design $d$ with `rnorm()` after `set.seed()` with the seed $700{,}023 + d$, so all trials of a
  design see the same matrix. Design 1 uses the seed `700024` and is the design of demo 13.
- The true support of demo 02, $s = 10$ indices from `make_support_random(s, p, seed = 24)`, with unit coefficients
  $\beta_j = 1$, the same for all designs.
- The response is $\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$ with Normal noise. For
  a signal-to-noise ratio (SNR) its variance is
  $\sigma^2 = \mathrm{var}(\boldsymbol{X}\boldsymbol{\beta}) / \mathrm{SNR}$, the calibration of `dgp_gauss_snr()`.
  Because $\boldsymbol{X}$ and $\boldsymbol{\beta}$ are fixed, the noise level of an SNR is the same in every draw of a
  design. The console prints the noise standard deviation at SNR 1 per design, and at SNR $r$ it is that value divided
  by $\sqrt{r}$.
- $\mathrm{SNR} \in \lbrace0.1, 0.5, 1, 2, 5\rbrace$ and a target FDR of $0.1$, as in demo 02.

The three languages draw their data with their own generators, so each of them studies ten designs of its own.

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
terminating adaptive forward stepwise (TAFS) with $\rho = 0.3$. They carry the row names of demo 02, `TLARS`, `TOMP`
and `TAFS_rho_0.3`.

---

## Monte Carlo Design

Draw $m = 1, \ldots, M$ of design $d$ at SNR index $i = 1, \ldots, 5$ draws its noise after `set.seed()` with the data
seed $24 + 10{,}000\,(d - 1) + 1{,}000\,(i - 1) + m - 1$, and the selector is seeded with the same number, so every
cell is reproducible. Design 1 therefore uses the seeds of demo 13 and repeats its first $M$ trials. The seeds of the
designs lie above all data seeds, so no noise vector repeats a stretch of a design. Every finished cell (one solver,
SNR and design) is cached in `simulation_results/cache/`, and a stopped run resumes at the first missing cell. A
completed run removes the cache.

### Why This Size

`TREX_NUM_MC` sets the number $M$ of noise draws per design, 100 by default, and the ten designs always run. One cell
(solver, SNR, design) holds $M$ trials, and a smoke run with `TREX_NUM_MC=2` still writes all ten designs. The full
run has 150 cells and 15,000 selector runs, five times demo 13.

In the C++ and Python runs of [demo 09](../demo_trex_09_mc_sim_target_fdr/README.md) at a target FDR of $0.1$ the
standard deviation of the false discovery proportion (FDP) over the trials lies between $0.03$ and $0.11$ for these
solvers. The FDR of one design, the mean FDP over its $M = 100$ draws, then carries a standard error of $0.003$ to
$0.011$. Ten designs with the same FDR would still spread over about three such standard errors, the expected range
of ten normal draws, so a min-max band of that width is MC noise and not a difference between the designs. The mean
over the designs rests on 1,000 trials per solver and SNR.

---

## Output Files

Written to `simulation_results/data/`:

- `demo_trex_14_mc_sim_fixed_designs_trex_results_n300_p1000_stagnation_window_7.txt` with the console table. Per
  solver it holds the mean, the minimum and the maximum over the designs of the FDR and of the TPR, one column per SNR.
- `demo_trex_14_mc_sim_fixed_designs_trex_results_n300_p1000_stagnation_window_7.csv`, a tidy long table with the
  columns `solver,design,metric,snr,value`, the designs 1 to 10 and the metrics `FDR` and `TPR` per design. The mean
  and the min-max band follow from these rows.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_core/demo_trex_14_mc_sim_fixed_designs/demo_trex_14_mc_sim_fixed_designs.R
Rscript "$demo"                          # full run, 100 noise draws per design
TREX_NUM_MC=2 Rscript "$demo"            # smoke run, 2 noise draws on each of the ten designs
TREX_SOLVERS=TLARS,TOMP Rscript "$demo"  # a subset of the solvers
```

The draws of a cell run in parallel on `TREX_NUM_WORKERS` worker processes (default 8, the first command-line argument
overrides it), each running the selector single-threaded. A `TREX_SOLVERS` selection writes its tables to files with
the suffix of the selected names, for example `_tlars`. The script sources `../../../mc_runtime.R`,
`../../../support_generators.R`, `../../../simulation_utils.R` and `../trex_sim_utils.R`.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 noise draws on each of the ten designs on library commit
a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 100 draws per design. The reduced
run took 20 min 58 s on 8 workers.

![FDR and TPR against the SNR on ten fixed designs, mean and min-max band per solver](simulation_results/plots/demo_trex_14_mc_sim_fixed_designs_trex_results_n300_p1000_stagnation_window_7_fdr_tpr_vs_snr_grouped.png)

- All three solvers keep the FDR at or below the target on every design at every SNR, in all 150 design cells. The
  highest FDR of a single design is 0.068 (TLARS on design 1 at SNR 1).
- The mean FDR over the designs is 0.010 to 0.039 for TLARS, 0.008 to 0.024 for TOMP and 0.008 to 0.029 for TAFS. The
  mean TPR is 0.20 to 0.24 at SNR 0.5, 0.72 to 0.88 at SNR 1 and 0.99 to 1.00 at SNR 2, and every design reaches 1.00
  at SNR 5.
- The widest FDR band is 0.000 to 0.065 (TAFS at SNR 0.5). With 25 draws per design the standard error of one
  design's FDR is twice the value for 100 draws given above, about 0.006 to 0.022, so ten designs with the same FDR
  would already spread over up to about 0.07.
- Between the designs the TPR spans 0.14 to 0.37 (TLARS), 0.15 to 0.28 (TOMP) and 0.17 to 0.34 (TAFS) at SNR 0.5, and
  0.66 to 0.79, 0.73 to 0.91 and 0.78 to 0.95 at SNR 1.
- Design 1 repeats the trials of [demo 13](../demo_trex_13_mc_sim_fixed_design/README.md) and gives its numbers. Its
  TLARS FDR at SNR 1 and 2 is the highest of the ten designs.

`./generate_plots.sh` also writes an overview with the three solvers in one FDR and one TPR panel.

### Agreement with C++

Each language draws its own ten designs. The means over the designs differ from the
[C++ run](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_14_mc_sim_fixed_designs/README.md) by at
most 0.009 in the FDR (TLARS at SNR 2) and 0.025 in the TPR (TLARS at SNR 0.5), and both runs keep the FDR at or
below the target on every design.
