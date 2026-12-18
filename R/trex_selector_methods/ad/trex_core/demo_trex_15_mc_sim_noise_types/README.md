# Demo 15: Monte Carlo Simulation with Three Noise Types (R)

## Purpose

The Monte Carlo (MC) demos of this suite draw independent Gaussian noise. This demo keeps the scenario of
[demo 02](../demo_trex_02_mc_sim_fixed_support/README.md) and changes only the noise, to test the false discovery rate
(FDR) control of the Terminating-Random Experiments (T-Rex) selector beyond that case. It runs the signal-to-noise ratio
(SNR) sweep with Gaussian noise, with heavy-tailed Student t noise of 3 degrees of freedom and with first-order
autoregressive noise, AR(1), that correlates neighbouring observations. It records the FDR and the true positive rate
(TPR) of three base solvers for every noise type. Demo 02 is the Gaussian reference. R port of the
[C++ demo 15][cpp-demo], using the `TRexSelector` package.

[cpp-demo]: ../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_15_mc_sim_noise_types/README.md

---

## Data Generation Parameters

- $n = 300$ observations and $p = 1{,}000$ predictors with independent standard normal entries, drawn anew in every
  trial.
- The fixed support of demo 02, `make_support_random(10, 1000, seed = 24)` (1-based), with unit coefficients
  $\beta_j = 1$.
- $\mathrm{SNR} \in \lbrace0.1, 0.5, 1, 2, 5\rbrace$ and target FDR $\mathrm{tFDR} = 0.1$.

The response is $\mathbf{y} = \mathbf{X}\boldsymbol\beta + \boldsymbol\varepsilon$ with
$\mathrm{SNR} = \mathrm{var}(\mathbf{X}\boldsymbol\beta) / \sigma^2$, where $\sigma^2$ is the marginal variance of the
noise. The three noise types have the same marginal variance, so they share the noise level of a data set and differ
only in shape and dependence. Let $z_i$ be independent and identically distributed (i.i.d.) standard normal and $t_i$
i.i.d. Student t with 3 degrees of freedom. The demo's `draw_noise()` then draws

```math
\begin{aligned}
\text{gaussian:}\quad & \varepsilon_i = \sigma z_i, \\
\text{t3:}\quad & \varepsilon_i = \sigma \sqrt{1/3}\, t_i, \\
\text{ar1:}\quad & \varepsilon_1 = \sigma z_1, \qquad
  \varepsilon_i = 0.5\, \varepsilon_{i-1} + \sigma \sqrt{0.75}\, z_i \quad (i \ge 2).
\end{aligned}
```

The t draws come from `stats::rt(n, df = 3)` and have variance 3, so the factor $\sqrt{1/3}$ scales them to unit
variance. The AR(1) recursion runs through `stats::filter(method = "recursive")`. It starts in its stationary
distribution, and the innovations are scaled so that every $\varepsilon_i$ has variance $\sigma^2$. This is the
construction of the C++ noise policies `StudentT(3.0)` and `AR1(0.5)`. The demo's `make_noise_data()` estimates
$\mathrm{var}(\mathbf{X}\boldsymbol\beta)$ with `stats::var()` (denominator $n - 1$), as `dgp_gauss_snr()` does. The
data differ from the C++ data because each language uses its own generator.

---

## Selector

The selector follows demo 02, with `K = 20`, `max_dummy_multiplier = 10`, Normal dummies,
`lloop_strategy = "STANDARD"`, `use_max_T_stop = TRUE`, `tloop_stagnation_stop = TRUE`,
`tloop_max_stagnant_steps = 7` and `opt_thresh = 0.75`. The base solvers are terminating least-angle regression
(TLARS), terminating orthogonal matching pursuit (TOMP) and terminating adaptive forward stepwise with $\rho = 0.3$
(TAFS_rho_0.3), taken by name from `SOLVERS_DEFAULT` in [`../trex_sim_utils.R`](../trex_sim_utils.R).

---

## Monte Carlo Design

Trial $m = 1, \ldots, 200$ at the SNR with index $i = 1, \ldots, 5$ uses the data seed
$24 + 1{,}000\,(i - 1) + m - 1$ for every noise type and every solver. `make_noise_data()` draws X first after
`set.seed(seed)` and the noise afterwards from the same stream, so the three noise types see the same designs and the
same signal in a trial. The Gaussian cells repeat the draws of `dgp_gauss_snr()` and use exactly the data sets of the
R demo 02. The selector is seeded with the trial seed as well, so every cell is reproducible. Every finished cell is
cached in `simulation_results/cache/`, and a stopped run resumes at the first missing cell. A completed run removes the
cache.

### Why This Size

The scenario is the one of demo 02, so the Gaussian rows repeat a known result and a change in the t3 or ar1 rows is
caused by the noise alone. The grid has 3 solvers, 3 noise types and 5 SNR values, 45 cells. With 200 MC trials per
cell the run makes 9,000 selections. At $\mathrm{tFDR} = 0.1$ the standard deviation of the false discovery proportion
lies between 0.04 and 0.11 in the C++ demo 09, a close scenario with a support redrawn per trial. The standard error of
a mean FDR is then at most about 0.008, small against the target of 0.1.

---

## Output Files

Written to `simulation_results/data/`:

- `demo_trex_15_mc_sim_noise_types.txt` holds one block per solver with an FDR and a TPR row per noise type and one
  column per SNR.
- `demo_trex_15_mc_sim_noise_types.csv` is the tidy long table with the columns `solver,noise,metric,snr,value`. The
  noise is `gaussian`, `t3` or `ar1` and the metric `FDR` or `TPR`, both means over the trials of a cell.

`./generate_plots.sh` renders the figure through the shared ggplot2 plotter
[`../trex_plt_utils.R`](../trex_plt_utils.R) into `simulation_results/plots/` with one line per noise type.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_core/demo_trex_15_mc_sim_noise_types/demo_trex_15_mc_sim_noise_types.R
Rscript "$demo"                                  # full run, 200 trials per cell
TREX_NUM_MC=2 Rscript "$demo"                    # smoke run, 2 trials per cell
TREX_SOLVERS=TOMP,TAFS_rho_0.3 Rscript "$demo"   # only these solvers, tables with a suffix
```

The trials of a cell run on `num_cores` spawned parallel socket (PSOCK) workers (first command-line argument, else
`TREX_NUM_WORKERS`, else 8). The script sources `../../../mc_runtime.R`, `../../../support_generators.R`,
`../../../simulation_utils.R` and `../trex_sim_utils.R`.

A run with `TREX_SOLVERS` writes its tables with a suffix (for example `_tlars`), and `merge_result_files.py` of the C++
suite puts them into the full tables.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit a4c623c8
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 6 min 36 s on
8 workers.

![FDR and TPR against the SNR under Gaussian, Student t(3) and AR(1) noise](simulation_results/plots/demo_trex_15_mc_sim_noise_types_fdr_tpr_vs_snr.png)

- All three solvers keep the FDR at or below the target under all three noise types at every SNR, in all 45 cells.
  The highest FDR is 0.060 (TLARS under Gaussian noise at SNR 1). Over the 15 cells of a noise type the mean FDR is
  0.027 for Gaussian, 0.030 for t3 and 0.026 for AR(1) noise.
- At SNR 0.5 the t3 noise gives a higher TPR than the Gaussian noise for all three solvers (0.24 to 0.29 against
  0.19 to 0.20), while the AR(1) noise stays close to the Gaussian (0.21 to 0.22).
- At SNR 1 the noise type moves the TPR of a solver by at most 0.06, with the t3 noise highest for all three solvers
  (0.76 to 0.89 against 0.71 to 0.84 for the Gaussian noise). From SNR 2 on the TPR is at least 0.96 under every noise
  type.

### Agreement with C++

The [C++ run](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_15_mc_sim_noise_types/README.md) gives
the same picture at SNR 0.5, where the t3 noise leads in TPR for all three solvers in both languages. Over the 45
cells the FDR differs by 0.017 on average and by at most 0.069 (TLARS under AR(1) noise at SNR 0.5, 0.020 against
0.089), and the TPR by 0.012 on average and at most 0.064 (TAFS under t3 noise at SNR 0.5). The two languages draw
different data sets from the same seeds.
