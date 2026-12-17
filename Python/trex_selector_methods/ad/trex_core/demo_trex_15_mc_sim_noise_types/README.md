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
A smoke run on a busy machine took 2.4 s per TLARS trial on one worker. TOMP and TAFS_rho_0.3 took 27 % and 8 %
longer than TLARS in the C++ smoke run, so the full run of 9,000 selections should take about 50 minutes on 8
workers.

A run with `TREX_SOLVERS` writes its tables with a suffix (for example `_tlars`), and `merge_result_files.py` of the C++
suite puts them into the full tables.

---

## Simulation Results

The numbers follow from the full run with 200 trials per cell, which is still to come. The demo then answers two
questions. Does the FDR stay below $\mathrm{tFDR} = 0.1$ under heavy-tailed and serially correlated noise? And how
much power does each noise type cost against the Gaussian reference at the same SNR?
