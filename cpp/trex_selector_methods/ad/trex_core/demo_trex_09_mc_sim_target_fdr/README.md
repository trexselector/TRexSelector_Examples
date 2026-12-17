# Demo 09: Achieved FDR and TPR vs. Target FDR

## Purpose

The Terminating-Random Experiments (T-Rex) selector aims to control the false discovery rate (FDR) at a target FDR
(tFDR) that the user chooses. This demo sweeps $\mathrm{tFDR}$ and records the achieved FDR, the mean false
discovery proportion over the trials, and the true positive rate (TPR) for three base solvers and four
signal-to-noise ratios (SNR). FDR control shows as an FDR curve on or below the diagonal $\mathrm{FDR} = \mathrm{tFDR}$,
and the TPR curve shows how much power each level of control costs.

---

## Data Generation Parameters

The data follow [Demo 03](../demo_trex_03_mc_sim_variable_support/README.md).

- $n = 300$ observations and $p = 1{,}000$ predictors, Normal predictors and Normal noise.
- A true support of $s = 10$ variables, redrawn in every trial by shuffling $\lbrace0, \ldots, p-1\rbrace$ with
  `std::mt19937(seed + 500000)`, with unit coefficients $\beta_j = 1$.
- $\mathrm{SNR} \in \lbrace0.5, 1, 2, 5\rbrace$, calibrated as in all demos of this suite.

---

## Selector

The selector follows [Demo 05](../demo_trex_05_mc_sim_dummy_distributions/README.md) with Normal dummies.

```text
K                    = 20         # random experiments
max_dummy_multiplier = 10         # cap on L
dummy_distribution   = normal()
lloop_strategy       = STANDARD   # fresh dummies in every L-loop iteration
use_max_T_stop       = true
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
- The selector is seeded with the trial seed, so every cell is reproducible.
- Every finished cell is cached in `simulation_results/cache/`, and a stopped run resumes at the first missing cell.
  A completed run removes the cache.

---

## Output Files

Written to `simulation_results/data/`:

- `demo_trex_09_mc_sim_target_fdr.txt` — one table per solver, with an FDR and a TPR row per SNR and one column per
  tFDR.
- `demo_trex_09_mc_sim_target_fdr.csv` — tidy long table with the columns `solver,snr,tfdr,metric,mean,sd`. The
  metrics are `FDR`, `TPR`, `AvgL` (mean calibrated dummy multiplier) and `AvgT` (mean stopping time), and `sd` is
  filled for FDR and TPR.

`./generate_plots.sh` renders `simulation_results/plots/demo_trex_09_mc_sim_target_fdr.{png,pdf}` with the `sweep`
mode of [`../trex_plt_utils.py`](../trex_plt_utils.py). The top row shows the achieved FDR against tFDR with the
diagonal, and the bottom row shows the TPR, one column per solver and one line per SNR.

---

## Running the Demo

```bash
cd TRexSelector_Examples/cpp
cmake --build build/release --target demo_trex_09_mc_sim_target_fdr

bin=build/release/bin/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/demo_trex_09_mc_sim_target_fdr
"$bin"        # full run, 200 trials per cell
"$bin" 2      # smoke run, 2 trials per cell
trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/generate_plots.sh
```

The trials of a cell run in parallel on `TREX_NUM_WORKERS` Open Multi-Processing (OpenMP) threads (default 8). The
reduced run with 25 trials per cell took 25 min on 8 threads.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit f4424a5f
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

```text
==============================================================================
=== T-Rex achieved FDR / TPR vs. target FDR (mean over 25 trials) ===
    n = 300, p = 1000, s = 10, K = 20, STANDARD L-loop, Normal dummies
==============================================================================

TLARS
  tFDR             0.010   0.025   0.050   0.075   0.100   0.150   0.200   0.250   0.300   0.400   0.500
  FDR SNR 0.5      0.000   0.000   0.016   0.053   0.043   0.077   0.107   0.125   0.144   0.248   0.325
  TPR SNR 0.5      0.000   0.000   0.052   0.176   0.212   0.320   0.440   0.512   0.568   0.672   0.732
  FDR SNR 1        0.000   0.015   0.031   0.032   0.045   0.055   0.099   0.147   0.185   0.284   0.398
  TPR SNR 1        0.000   0.224   0.508   0.632   0.672   0.756   0.796   0.828   0.892   0.944   0.964
  FDR SNR 2        0.000   0.000   0.007   0.019   0.033   0.039   0.083   0.137   0.204   0.299   0.394
  TPR SNR 2        0.044   0.832   0.916   0.944   0.964   0.972   1.000   1.000   1.000   1.000   1.000
  FDR SNR 5        0.000   0.000   0.004   0.022   0.041   0.102   0.162   0.213   0.259   0.363   0.454
  TPR SNR 5        0.776   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000

TOMP
  tFDR             0.010   0.025   0.050   0.075   0.100   0.150   0.200   0.250   0.300   0.400   0.500
  FDR SNR 0.5      0.000   0.000   0.013   0.013   0.018   0.018   0.023   0.066   0.066   0.123   0.166
  TPR SNR 0.5      0.000   0.000   0.048   0.140   0.172   0.256   0.336   0.388   0.452   0.544   0.592
  FDR SNR 1        0.000   0.000   0.010   0.012   0.015   0.040   0.074   0.118   0.147   0.183   0.207
  TPR SNR 1        0.000   0.444   0.624   0.716   0.796   0.876   0.896   0.916   0.952   0.964   0.968
  FDR SNR 2        0.000   0.007   0.007   0.018   0.022   0.072   0.102   0.119   0.139   0.171   0.188
  TPR SNR 2        0.840   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
  FDR SNR 5        0.000   0.000   0.004   0.022   0.018   0.084   0.116   0.148   0.177   0.214   0.228
  TPR SNR 5        1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000

TAFS
  tFDR             0.010   0.025   0.050   0.075   0.100   0.150   0.200   0.250   0.300   0.400   0.500
  FDR SNR 0.5      0.000   0.000   0.010   0.010   0.010   0.023   0.055   0.056   0.088   0.140   0.196
  TPR SNR 0.5      0.000   0.000   0.044   0.164   0.200   0.284   0.408   0.460   0.520   0.612   0.668
  FDR SNR 1        0.000   0.008   0.007   0.011   0.035   0.045   0.093   0.137   0.168   0.213   0.261
  TPR SNR 1        0.000   0.496   0.640   0.736   0.824   0.868   0.944   0.948   0.952   0.968   0.968
  FDR SNR 2        0.004   0.004   0.004   0.015   0.025   0.066   0.111   0.140   0.174   0.211   0.242
  TPR SNR 2        0.800   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
  FDR SNR 5        0.000   0.000   0.011   0.022   0.025   0.078   0.135   0.186   0.212   0.260   0.286
  TPR SNR 5        1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
```

![Achieved FDR and TPR vs. target FDR](simulation_results/plots/demo_trex_09_mc_sim_target_fdr.png)

### FDR control

The achieved FDR stays below the target in all 132 cells, at most 0.91 times the target (TLARS at SNR 5 and
tFDR 0.5). TLARS follows the diagonal most closely, because its T-loop runs without a stagnation stop and ends only
when the estimated false discovery proportion would exceed the target (mean stopping time 18 to 25 at tFDR 0.5 for
SNR $\ge 1$). It reaches an FDR of 0.39 to 0.45 at tFDR 0.5 for SNR $\ge 1$. TOMP and TAFS leave the diagonal from
tFDR 0.15 on and level off at an FDR of about 0.17 to 0.23 and 0.20 to 0.29 at tFDR 0.5. Their stagnation stop ends
the T-loop once the selected set has not changed for five steps (mean stopping time 7 to 9 at tFDR 0.5), which
protects these greedy solvers from the noise trap and leaves part of a large budget unused.

### Power

The TPR shows what each level of control costs. A target of 0.01 calibrates $L$ to the cap of 10 or close to it, and
the selector then finds the true variables only at SNR 5 (TPR 0.78 to 1.00) and, for TOMP and TAFS, at SNR 2 (0.84
and 0.80). From tFDR 0.025 on, the power at SNR 5 is complete, and at SNR 2 TOMP and TAFS reach 1.00 while TLARS
reaches 0.96 at tFDR 0.1 and 1.00 at 0.2. At SNR 1 the TPR rises from 0.22 to 0.50 at tFDR 0.025 to 0.67 to 0.82 at
0.1 and 0.80 to 0.94 at 0.2, and TOMP and TAFS lead TLARS at every target, mostly at a lower FDR. At SNR 0.5 the
power grows slowly and almost linearly, from about 0.05 at tFDR 0.05 to 0.59 to 0.73 at 0.5.

### Consistency with demo 05

At tFDR 0.1 the cells repeat the Normal-dummy row of
[demo 05](../demo_trex_05_mc_sim_dummy_distributions/README.md), which draws different data sets and runs the
selector unseeded, so the two demos can be checked against each other.
