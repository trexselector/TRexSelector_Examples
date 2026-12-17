# Demo 09: Achieved FDR and TPR vs. Target FDR

## Purpose

The Terminating-Random Experiments (T-Rex) selector aims to control the false discovery rate (FDR) at a target FDR
(tFDR) that the user chooses. This demo sweeps $\mathrm{tFDR}$ and records the achieved FDR, the mean false
discovery proportion over the trials, and the true positive rate (TPR) for three base solvers and four
signal-to-noise ratios (SNR). FDR control shows as an FDR curve on or below the diagonal $\mathrm{FDR} = \mathrm{tFDR}$,
and the TPR curve shows how much power each level of control costs.

The demo mirrors the
[C++ demo 09](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/README.md).

---

## Data Generation Parameters

The data follow [Demo 03](../demo_trex_03_mc_sim_variable_support/README.md).

- $n = 300$ observations and $p = 1{,}000$ predictors, Normal predictors and Normal noise.
- A true support of $s = 10$ variables, redrawn in every trial with `set.seed(seed + 500000L)` and
  `sample.int()`, with unit coefficients $\beta_j = 1$.
- $\mathrm{SNR} \in \lbrace0.5, 1, 2, 5\rbrace$, calibrated as in all demos of this suite.

---

## Selector

The selector follows [Demo 05](../demo_trex_05_mc_sim_dummy_distributions/README.md) with Normal dummies.

```text
K                    = 20         # random experiments
max_dummy_multiplier = 10         # cap on L
dummy_distribution   = "NORMAL"
lloop_strategy       = STANDARD   # fresh dummies in every L-loop iteration
use_max_T_stop       = TRUE
stagnation stop      = AUTO       # off for TLARS, on for TOMP and TAFS
rho_afs              = 0.3        # TAFS only
```

- **Base solvers**: TLARS, TOMP and TAFS ($\rho = 0.3$).
- **Target FDR grid**: $\mathrm{tFDR} \in \lbrace0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5\rbrace$.

---

## Monte Carlo Design

- 200 Monte Carlo (MC) trials per (solver, SNR, tFDR) cell, 132 cells and 26,400 selector runs in total.
- Trial $m$ of an SNR uses the data seed $24 + 1000 \cdot i_{\mathrm{SNR}} + m$ for every tFDR and every solver, so
  the curves along tFDR compare the same data sets and differ only through the target level.
- The selector is seeded with the trial seed (`seeded_selector = TRUE` in `.run_mc_trex()`), so every cell is
  reproducible.
- Every finished cell is cached in `simulation_results/cache/`, and a stopped run resumes at the first missing cell.
  A completed run removes the cache.

The R and C++ random number generators differ, so the two languages draw different data sets from the same
seeds and agree statistically, not bit for bit.

---

## Output Files

Written to `simulation_results/data/`:

- `demo_trex_09_mc_sim_target_fdr.txt` — one table per solver, with an FDR and a TPR row per SNR and one column per
  tFDR.
- `demo_trex_09_mc_sim_target_fdr.csv` — tidy long table with the columns `solver,snr,tfdr,metric,mean,sd`. The
  metrics are `FDR`, `TPR`, `AvgL` (mean calibrated dummy multiplier) and `AvgT` (mean stopping time), and `sd` is
  filled for FDR and TPR.

`./generate_plots.sh` renders `simulation_results/plots/demo_trex_09_mc_sim_target_fdr.{png,pdf}` with the `sweep`
mode of [`../trex_plt_utils.R`](../trex_plt_utils.R). The top row shows the achieved FDR against tFDR with the
diagonal, and the bottom row shows the TPR, one column per solver and one line per SNR.

---

## Running the Demo

```bash
Rscript R/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/demo_trex_09_mc_sim_target_fdr.R
Rscript R/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/demo_trex_09_mc_sim_target_fdr.R 8 2
R/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/generate_plots.sh
```

The optional arguments are the number of worker processes and the number of trials per cell. Without them the demo
runs 200 trials per cell on `TREX_NUM_WORKERS` spawned parallel socket (PSOCK) workers (default 8), and `8 2` is a
smoke run with 2 trials. The script sources `../../../mc_runtime.R`, `../../../support_generators.R`,
`../../../simulation_utils.R` and `../trex_sim_utils.R`.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit f4424a5f
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 34 min on
8 workers.

```text
==============================================================================
=== T-Rex achieved FDR / TPR vs. target FDR (mean over 25 trials) ===
    n = 300, p = 1000, s = 10, K = 20, STANDARD L-loop, Normal dummies
==============================================================================

TLARS
  tFDR             0.010   0.025   0.050   0.075   0.100   0.150   0.200   0.250   0.300   0.400   0.500
  FDR SNR 0.5      0.000   0.000   0.018   0.027   0.035   0.037   0.088   0.144   0.178   0.288   0.391
  TPR SNR 0.5      0.000   0.000   0.116   0.192   0.264   0.348   0.436   0.496   0.552   0.652   0.700
  FDR SNR 1        0.000   0.000   0.018   0.047   0.057   0.085   0.105   0.170   0.225   0.349   0.450
  TPR SNR 1        0.000   0.344   0.644   0.740   0.756   0.820   0.872   0.928   0.952   0.960   0.972
  FDR SNR 2        0.004   0.004   0.011   0.022   0.032   0.076   0.147   0.211   0.287   0.391   0.479
  TPR SNR 2        0.032   0.856   0.944   0.980   0.984   0.992   1.000   1.000   1.000   1.000   1.000
  FDR SNR 5        0.000   0.000   0.007   0.011   0.018   0.060   0.110   0.160   0.217   0.329   0.437
  TPR SNR 5        0.620   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000

TOMP
  tFDR             0.010   0.025   0.050   0.075   0.100   0.150   0.200   0.250   0.300   0.400   0.500
  FDR SNR 0.5      0.000   0.000   0.000   0.013   0.029   0.044   0.056   0.065   0.098   0.172   0.195
  TPR SNR 0.5      0.000   0.012   0.100   0.148   0.220   0.296   0.364   0.468   0.520   0.616   0.644
  FDR SNR 1        0.000   0.004   0.014   0.008   0.021   0.039   0.068   0.103   0.116   0.154   0.201
  TPR SNR 1        0.000   0.632   0.796   0.860   0.876   0.900   0.936   0.956   0.964   0.980   0.980
  FDR SNR 2        0.000   0.004   0.007   0.018   0.021   0.069   0.089   0.126   0.145   0.196   0.213
  TPR SNR 2        0.920   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
  FDR SNR 5        0.004   0.011   0.015   0.025   0.025   0.078   0.102   0.132   0.143   0.182   0.209
  TPR SNR 5        1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000

TAFS
  tFDR             0.010   0.025   0.050   0.075   0.100   0.150   0.200   0.250   0.300   0.400   0.500
  FDR SNR 0.5      0.000   0.000   0.020   0.035   0.029   0.038   0.072   0.075   0.135   0.220   0.256
  TPR SNR 0.5      0.000   0.012   0.160   0.212   0.272   0.348   0.420   0.492   0.556   0.632   0.676
  FDR SNR 1        0.000   0.004   0.014   0.013   0.019   0.047   0.097   0.130   0.165   0.220   0.242
  TPR SNR 1        0.000   0.592   0.796   0.872   0.920   0.960   0.956   0.972   0.976   0.976   0.980
  FDR SNR 2        0.000   0.007   0.007   0.022   0.018   0.066   0.111   0.149   0.182   0.224   0.255
  TPR SNR 2        0.696   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
  FDR SNR 5        0.000   0.004   0.004   0.018   0.022   0.073   0.135   0.160   0.201   0.243   0.264
  TPR SNR 5        1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
```

![Achieved FDR and TPR vs. target FDR](simulation_results/plots/demo_trex_09_mc_sim_target_fdr.png)

### FDR control

The achieved FDR stays below the target in all 132 cells. It comes closest with TLARS at SNR 2 (0.391 at tFDR 0.4 and
0.479 at 0.5, 0.98 and 0.96 times the target). TLARS follows the diagonal most closely, because its T-loop runs
without a stagnation stop (mean stopping time 22 to 26 at tFDR 0.5 for SNR $\ge 1$), and it reaches an FDR of 0.44 to
0.48 at tFDR 0.5 for SNR $\ge 1$. TOMP and TAFS leave the diagonal from tFDR 0.15 on and level off at an FDR of about
0.20 to 0.21 and 0.24 to 0.26, because their stagnation stop ends the T-loop after 7 to 9 steps.

### Power

A target of 0.01 calibrates $L$ to the cap of 10 or close to it, and the selector then finds the true variables only
at SNR 5 (TPR 0.62 to 1.00) and, for TOMP and TAFS, at SNR 2 (0.92 and 0.70). At SNR 1 the TPR rises from 0.34 to 0.63
at tFDR 0.025 to 0.76 to 0.92 at 0.1 and 0.87 to 0.96 at 0.2, and TOMP and TAFS lead TLARS at every target. At SNR 0.5
the power grows almost linearly, from 0.10 to 0.16 at tFDR 0.05 to 0.64 to 0.70 at 0.5.

### Agreement with C++

The [C++ results](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/README.md) come
from the same library and the same reduced run size. Of the 264 FDR and TPR cells, 187 have a nonzero standard
deviation, and 17 of them differ by more than two standard errors and two by more than three (the TAFS TPR at SNR 0.5
and tFDR 0.05, 0.160 against 0.044, and at SNR 1 and tFDR 0.15, 0.960 against 0.868). That is more than the about 9
expected by chance for independent cells, because every tFDR of an SNR reuses the same 25 data sets and a single draw
moves a whole row. The R run finds more power for TOMP and TAFS at SNR 1 and tFDR 0.025 to 0.15 (7 cells) and a
higher TLARS FDR at SNR 2 and tFDR 0.2 to 0.5 (5 cells). The two languages draw different data sets from the same
seeds.
