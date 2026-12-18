# Demo 15: Monte Carlo Simulation with Three Noise Types

## Purpose

The Monte Carlo (MC) demos of this suite draw independent Gaussian noise. This demo keeps the scenario of
[demo 02](../demo_trex_02_mc_sim_fixed_support/README.md) and changes only the noise, to test the false discovery rate
(FDR) control of the Terminating-Random Experiments (T-Rex) selector beyond that case. It runs the signal-to-noise ratio
(SNR) sweep with Gaussian noise, with heavy-tailed Student t noise of 3 degrees of freedom and with first-order
autoregressive noise, AR(1), that correlates neighbouring observations. It records the FDR and the true positive rate
(TPR) of three base solvers for every noise type. Demo 02 is the Gaussian reference.

---

## Data Generation Parameters

- $n = 300$ observations and $p = 1{,}000$ predictors with independent standard normal entries, drawn anew in every
  trial.
- The fixed support of demo 02, 10 distinct indices drawn once with `std::mt19937(24)`, with unit coefficients
  $\beta_j = 1$.
- $\mathrm{SNR} \in \lbrace0.1, 0.5, 1, 2, 5\rbrace$ and target FDR $\mathrm{tFDR} = 0.1$.

The response is $\mathbf{y} = \mathbf{X}\boldsymbol\beta + \boldsymbol\varepsilon$ with
$\mathrm{SNR} = \mathrm{var}(\mathbf{X}\boldsymbol\beta) / \sigma^2$, where $\sigma^2$ is the marginal variance of the
noise. The three noise types have the same marginal variance, so they share the noise level of a data set and differ
only in shape and dependence. Let $z_i$ be independent and identically distributed (i.i.d.) standard normal and $t_i$
i.i.d. Student t with 3 degrees of freedom. The noise policies of `datagen::SyntheticData` then draw

```math
\begin{aligned}
\text{gaussian:}\quad & \varepsilon_i = \sigma z_i, \\
\text{t3:}\quad & \varepsilon_i = \sigma \sqrt{1/3}\, t_i, \\
\text{ar1:}\quad & \varepsilon_1 = \sigma z_1, \qquad
  \varepsilon_i = 0.5\, \varepsilon_{i-1} + \sigma \sqrt{0.75}\, z_i \quad (i \ge 2).
\end{aligned}
```

The t draws have variance 3, so the factor $\sqrt{1/3}$ scales them to unit variance (`noise_policy::StudentT(3.0)`).
The AR(1) process with coefficient 0.5 starts in its stationary distribution, and the innovations are scaled so that
every $\varepsilon_i$ has variance $\sigma^2$ (`noise_policy::AR1(0.5)`). The library estimates
$\mathrm{var}(\mathbf{X}\boldsymbol\beta)$ with the denominator $n$ and sets $\sigma$ before the noise is drawn.

---

## Selector

The selector follows demo 02.

```text
K                        = 20         # random experiments
max_dummy_multiplier     = 10         # cap on L
dummy_distribution       = normal()
lloop_strategy           = STANDARD   # fresh dummies in every L-loop iteration
use_max_T_stop           = true
tloop_stagnation_stop    = true
tloop_max_stagnant_steps = 7
opt_thresh               = 0.75
tFDR                     = 0.1
```

The base solvers are terminating least-angle regression (TLARS), terminating orthogonal matching pursuit (TOMP) and
terminating adaptive forward stepwise with $\rho = 0.3$ (TAFS_rho_0.3), taken by name from the suite's list
`make_default_solvers_to_test()`.

---

## Monte Carlo Design

Trial $m = 0, \ldots, 199$ at the SNR with index $i$ uses the data seed $24 + 1{,}000\,i + m$ for every noise
type and every solver. The library draws X from this seed independently of the noise policy, so the three noise types
see the same designs and the same signal in a trial, and the Gaussian cells use exactly the data sets of demo 02. The
selector is seeded with the trial seed as well, so every cell is reproducible. Every finished cell is cached in
`simulation_results/cache/`, and a stopped run resumes at the first missing cell. A completed run removes the
cache.

### Why This Size

The scenario is the one of demo 02, so the Gaussian rows repeat a known result and a change in the t3 or ar1 rows is
caused by the noise alone. The grid has 3 solvers, 3 noise types and 5 SNR values, 45 cells. With 200 MC trials per
cell the run makes 9,000 selections. At $\mathrm{tFDR} = 0.1$ the standard deviation of the false discovery proportion
lies between 0.04 and 0.11 in [demo 09](../demo_trex_09_mc_sim_target_fdr/README.md), a close scenario with a support
redrawn per trial. The standard error of a mean FDR is then at most about 0.008, small against the target of 0.1.

---

## Output Files

Written to `simulation_results/data/`:

- `demo_trex_15_mc_sim_noise_types.txt` holds one block per solver with an FDR and a TPR row per noise type and one
  column per SNR.
- `demo_trex_15_mc_sim_noise_types.csv` is the tidy long table with the columns `solver,noise,metric,snr,value`. The
  noise is `gaussian`, `t3` or `ar1` and the metric `FDR` or `TPR`, both means over the trials of a cell.

```text
solver,noise,metric,snr,value
TLARS,gaussian,FDR,0.100000,...
TLARS,gaussian,TPR,0.100000,...
...
TLARS,t3,FDR,0.100000,...
```

`./generate_plots.sh` renders the figure into `simulation_results/plots/` with one line per noise type.

---

## Running the Demo

```bash
cd TRexSelector_Examples/cpp
cmake --build build/release --target demo_trex_15_mc_sim_noise_types

bin=build/release/bin/trex_selector_methods/ad/trex_core/demo_trex_15_mc_sim_noise_types/demo_trex_15_mc_sim_noise_types
"$bin"                                    # full run, 200 trials per cell
TREX_NUM_MC=2 "$bin"                      # smoke run, 2 trials per cell
TREX_SOLVERS=TOMP,TAFS_rho_0.3 "$bin"     # only these solvers, tables with a suffix
```

The trials of a cell run in parallel on `TREX_NUM_WORKERS` Open Multi-Processing (OpenMP) threads (default 8).

A run with `TREX_SOLVERS` writes its tables with a suffix (for example `_tlars`), and [`../merge_result_files.py`](../merge_result_files.py) puts them into the full tables.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit a4c623c8
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 6 min 47 s on
8 threads.

![FDR and TPR against the SNR under Gaussian, Student t(3) and AR(1) noise](simulation_results/plots/demo_trex_15_mc_sim_noise_types_fdr_tpr_vs_snr.png)

- All three solvers keep the FDR at or below the target under all three noise types at every SNR, in all 45 cells.
  The highest FDR is 0.089 (TLARS under AR(1) noise at SNR 0.5). Over the 15 cells of a noise type the mean FDR is
  0.025 for Gaussian, 0.021 for t3 and 0.030 for AR(1) noise.
- At SNR 0.5 the t3 noise gives a higher TPR than the Gaussian noise for all three solvers (0.27 to 0.33 against
  0.14 to 0.21), while the AR(1) noise stays close to the Gaussian (0.16 to 0.24).
- From SNR 1 on the noise type moves the TPR of a solver by at most 0.06 (0.69 to 0.87 at SNR 1), and from SNR 2 on
  the TPR is at least 0.97 under every noise type.
