# Demo 15: Monte Carlo Simulation with Three Noise Types (Python)

## Purpose

The Monte Carlo (MC) demos of this suite draw independent Gaussian noise. This demo keeps the scenario of
[demo 02](../demo_trex_02_mc_sim_fixed_support/README.md) and changes only the noise, to test the false discovery rate
(FDR) control of the Terminating-Random Experiments (T-Rex) selector beyond that case. It runs the signal-to-noise ratio
(SNR) sweep with Gaussian noise, with heavy-tailed Student t noise of 3 degrees of freedom and with first-order
autoregressive noise, AR(1), that correlates neighbouring observations. It records the FDR and the true positive rate
(TPR) of three base solvers for every noise type. Demo 02 is the Gaussian reference. Python port of the
[C++ demo 15][cpp-demo], using `trexselector`.

[cpp-demo]: ../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_15_mc_sim_noise_types/README.md

---

## Data Generation Parameters

- $n = 300$ observations and $p = 1{,}000$ predictors with independent standard normal entries, drawn anew in every
  trial.
- The fixed support of demo 02, `make_support_random(10, 1000, seed=24)`, with unit coefficients $\beta_j = 1$.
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

The t draws have variance 3, so the factor $\sqrt{1/3}$ scales them to unit variance. The AR(1) process with
coefficient 0.5 starts in its stationary distribution, and the innovations are scaled so that every $\varepsilon_i$
has variance $\sigma^2$. This is the construction of the C++ noise policies `StudentT(3.0)` and `AR1(0.5)`. The demo's
`make_data()` estimates $\mathrm{var}(\mathbf{X}\boldsymbol\beta)$ with the denominator $n - 1$, as
`dgp_gauss_snr()` does. The data differ from the C++ data because each language uses its own generator.

---

## Selector

The selector follows demo 02.

```text
K                        = 20         # random experiments
max_dummy_multiplier     = 10         # cap on L
dummy_distribution       = NORMAL
lloop_strategy           = STANDARD   # fresh dummies in every L-loop iteration
use_max_T_stop           = True
tloop_stagnation_stop    = True
tloop_max_stagnant_steps = 7
opt_thresh               = 0.75
tFDR                     = 0.1
```

The base solvers are terminating least-angle regression (TLARS), terminating orthogonal matching pursuit (TOMP) and
terminating adaptive forward stepwise with $\rho = 0.3$ (TAFS_rho_0.3), taken by name from `SOLVERS_DEFAULT` in
[`../trex_sim_common.py`](../trex_sim_common.py).

---

## Monte Carlo Design

Trial $m = 0, \ldots, 199$ at the SNR with index $i$ uses the data seed $24 + 1{,}000\,i + m$ for every noise
type and every solver. `make_data()` draws X first from `np.random.default_rng(seed)` and the noise afterwards from
the same generator, so the three noise types see the same designs and the same signal in a trial. The Gaussian cells
repeat the draws of `dgp_gauss_snr()` and use exactly the data sets of the Python demo 02. The selector is seeded with
the trial seed as well, so every cell is reproducible. Every finished cell is cached in
`simulation_results/cache/`, and a stopped run resumes at the first missing cell. A completed run removes the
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

`./generate_plots.sh` renders the figure into `simulation_results/plots/` with one line per noise type.

---

## Running the Demo

```bash
demo=Python/trex_selector_methods/ad/trex_core/demo_trex_15_mc_sim_noise_types/demo_trex_15_mc_sim_noise_types.py
python "$demo"                                  # full run, 200 trials per cell
TREX_NUM_MC=2 python "$demo"                    # smoke run, 2 trials per cell
TREX_SOLVERS=TOMP,TAFS_rho_0.3 python "$demo"   # only these solvers, tables with a suffix
```

The trials of a cell run on `TREX_NUM_WORKERS` spawned worker processes (default 8, see `resolve_workers()` in
[`../trex_sim_common.py`](../trex_sim_common.py)).

A run with `TREX_SOLVERS` writes its tables with a suffix (for example `_tlars`), and `merge_result_files.py` of the C++
suite puts them into the full tables.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit a4c623c8
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 6 min 37 s on
8 workers.

![FDR and TPR against the SNR under Gaussian, Student t(3) and AR(1) noise](simulation_results/plots/demo_trex_15_mc_sim_noise_types_fdr_tpr_vs_snr.png)

- All three solvers keep the FDR at or below the target under all three noise types at every SNR, in all 45 cells.
  The highest FDR is 0.067 (TOMP under AR(1) noise at SNR 0.5). Over the 15 cells of a noise type the mean FDR is
  0.022 for Gaussian, 0.028 for t3 and 0.026 for AR(1) noise.
- At SNR 0.5 the t3 noise gives a higher TPR than the Gaussian noise for all three solvers (0.32 to 0.34 against
  0.19 to 0.28), while the AR(1) noise stays close to the Gaussian (0.19 to 0.24).
- At SNR 1 the TPR lies between 0.75 and 0.92 under every noise type. At SNR 2 the t3 noise gives 0.94 to 0.96, while
  the Gaussian and AR(1) noise give 0.99 to 1.00, and at SNR 5 every cell reaches 1.00.

### Agreement with C++

The [C++ run](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_15_mc_sim_noise_types/README.md) gives
the same picture at SNR 0.5, where the t3 noise leads in TPR for all three solvers in both languages. Over the 45
cells the FDR differs by 0.017 on average and by at most 0.062 (TLARS under Gaussian noise at SNR 0.5, 0.062 against
0), and the TPR by 0.019 on average and at most 0.068 (the same cell). The t3 TPR at SNR 2 is 0.94 to 0.96 here and
0.99 to 1.00 in C++. The two languages draw different data sets from the same seeds.
