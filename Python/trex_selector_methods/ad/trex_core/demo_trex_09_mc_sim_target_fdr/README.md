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
- A true support of $s = 10$ variables, redrawn in every trial with `np.random.default_rng(seed + 500000)`, with unit
  coefficients $\beta_j = 1$.
- $\mathrm{SNR} \in \lbrace0.5, 1, 2, 5\rbrace$, calibrated as in all demos of this suite.

---

## Selector

The selector follows [Demo 05](../demo_trex_05_mc_sim_dummy_distributions/README.md) with Normal dummies.

```text
K                    = 20         # random experiments
max_dummy_multiplier = 10         # cap on L
dummy_distribution   = normal()
lloop_strategy       = STANDARD   # fresh dummies in every L-loop iteration
use_max_T_stop       = True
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
- The selector is seeded with the trial seed (`seeded_selector=True` in `run_mc_trex()`), so every cell is
  reproducible.
- Every finished cell is cached in `simulation_results/cache/`, and a stopped run resumes at the first missing cell.
  A completed run removes the cache.

The Python and C++ random number generators differ, so the two languages draw different data sets from the same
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
mode of [`../trex_plt_utils.py`](../trex_plt_utils.py). The top row shows the achieved FDR against tFDR with the
diagonal, and the bottom row shows the TPR, one column per solver and one line per SNR.

---

## Running the Demo

```bash
python Python/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/demo_trex_09_mc_sim_target_fdr.py
python Python/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/demo_trex_09_mc_sim_target_fdr.py 2
Python/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/generate_plots.sh
```

The first command runs 200 trials per cell, and the optional argument sets the number of trials, for example 2 for a
smoke run. The MC loop is parallelized with `ProcessPoolExecutor`, with `TREX_NUM_WORKERS` worker processes (default
8, see `resolve_workers()` in [`../trex_sim_common.py`](../trex_sim_common.py)).

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit f4424a5f
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 25 min on
8 workers.

```text
==============================================================================
=== T-Rex achieved FDR / TPR vs. target FDR (mean over 25 trials) ===
    n = 300, p = 1000, s = 10, K = 20, STANDARD L-loop, Normal dummies
==============================================================================

TLARS
  tFDR             0.010   0.025   0.050   0.075   0.100   0.150   0.200   0.250   0.300   0.400   0.500
  FDR SNR 0.5      0.000   0.000   0.000   0.020   0.019   0.057   0.113   0.115   0.174   0.302   0.407
  TPR SNR 0.5      0.000   0.020   0.156   0.204   0.260   0.356   0.432   0.540   0.608   0.676   0.744
  FDR SNR 1        0.000   0.000   0.012   0.013   0.045   0.060   0.096   0.165   0.235   0.357   0.451
  TPR SNR 1        0.000   0.320   0.636   0.708   0.780   0.856   0.888   0.936   0.960   0.972   0.984
  FDR SNR 2        0.000   0.016   0.029   0.036   0.039   0.062   0.100   0.149   0.198   0.300   0.392
  TPR SNR 2        0.028   0.824   0.940   0.944   0.976   0.976   0.996   0.996   0.996   1.000   1.000
  FDR SNR 5        0.000   0.000   0.004   0.015   0.032   0.096   0.148   0.200   0.260   0.367   0.458
  TPR SNR 5        0.660   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000

TOMP
  tFDR             0.010   0.025   0.050   0.075   0.100   0.150   0.200   0.250   0.300   0.400   0.500
  FDR SNR 0.5      0.000   0.000   0.000   0.017   0.021   0.026   0.038   0.049   0.085   0.144   0.157
  TPR SNR 0.5      0.000   0.016   0.144   0.172   0.200   0.288   0.328   0.412   0.480   0.532   0.632
  FDR SNR 1        0.000   0.000   0.000   0.004   0.012   0.033   0.046   0.077   0.102   0.153   0.189
  TPR SNR 1        0.000   0.520   0.712   0.820   0.852   0.908   0.952   0.972   0.984   0.984   0.988
  FDR SNR 2        0.000   0.000   0.007   0.015   0.022   0.035   0.050   0.093   0.111   0.135   0.153
  TPR SNR 2        0.756   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
  FDR SNR 5        0.000   0.004   0.004   0.021   0.032   0.075   0.093   0.113   0.134   0.169   0.183
  TPR SNR 5        1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000

TAFS
  tFDR             0.010   0.025   0.050   0.075   0.100   0.150   0.200   0.250   0.300   0.400   0.500
  FDR SNR 0.5      0.000   0.000   0.010   0.007   0.013   0.041   0.071   0.080   0.102   0.152   0.218
  TPR SNR 0.5      0.000   0.020   0.116   0.208   0.252   0.344   0.428   0.512   0.564   0.656   0.712
  FDR SNR 1        0.000   0.000   0.005   0.012   0.023   0.048   0.071   0.119   0.149   0.205   0.237
  TPR SNR 1        0.000   0.560   0.716   0.812   0.872   0.900   0.968   0.980   0.992   0.996   0.996
  FDR SNR 2        0.004   0.004   0.015   0.015   0.018   0.042   0.065   0.114   0.132   0.172   0.203
  TPR SNR 2        0.576   0.996   0.996   0.996   0.996   1.000   1.000   1.000   1.000   1.000   1.000
  FDR SNR 5        0.000   0.000   0.000   0.011   0.014   0.037   0.097   0.131   0.169   0.213   0.246
  TPR SNR 5        0.960   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
```

![Achieved FDR and TPR vs. target FDR](simulation_results/plots/demo_trex_09_mc_sim_target_fdr.png)

### FDR control

The achieved FDR stays below the target in all 132 cells, at most 0.92 times the target (TLARS at SNR 5 and
tFDR 0.4). TLARS follows the diagonal most closely, because its T-loop runs without a stagnation stop (mean stopping
time 20 to 22 at tFDR 0.5 for SNR $\ge 1$), and it reaches an FDR of 0.39 to 0.46 at tFDR 0.5 for SNR $\ge 1$. TOMP
and TAFS leave the diagonal from tFDR 0.15 on and level off at an FDR of about 0.15 to 0.19 and 0.20 to 0.25, because
their stagnation stop ends the T-loop after 7 to 9 steps.

### Power

A target of 0.01 calibrates $L$ to the cap of 10 or close to it, and the selector then finds the true variables only
at SNR 5 (TPR 0.66 to 1.00) and, for TOMP and TAFS, at SNR 2 (0.76 and 0.58). At SNR 1 the TPR rises from 0.32 to 0.56
at tFDR 0.025 to 0.78 to 0.87 at 0.1 and 0.89 to 0.97 at 0.2, and TOMP and TAFS lead TLARS at every target. At SNR 0.5
the power grows almost linearly, from 0.12 to 0.16 at tFDR 0.05 to 0.63 to 0.74 at 0.5.

### Agreement with C++

The [C++ results](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_09_mc_sim_target_fdr/README.md) come
from the same library and the same reduced run size. Of the 264 FDR and TPR cells, 192 have a nonzero standard
deviation, and 15 of them differ by more than two standard errors and none by more than three. That is a little more
than the about 9 expected by chance for independent cells, because every tFDR of an SNR reuses the same 25 data
sets and a single draw moves a whole row (7 of the 15 are the TLARS TPR at SNR 1 for tFDR 0.05 to 0.3). The two
languages draw different data sets from the same seeds.
