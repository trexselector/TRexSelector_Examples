# Demo 01: Screen-TRex on an i.i.d. Gaussian Design

## Purpose

The demo establishes the **baseline behaviour of Screen-TRex** [[1]](#references) on the easiest possible design,
independent and identically distributed (i.i.d.) Gaussian predictors with no correlation structure at all.
Two thresholding rules are compared over a signal-to-noise ratio (SNR) sweep. The **Ordinary** rule is a majority vote
($\Phi_j > 0.5$), and the **Bootstrap-CI** rule picks its threshold from a bootstrap confidence interval (CI) band.
Everything the later demos add (correlation, dependency-aware corrections, biobank routing, solver backends) is
measured against the numbers established here.
Screening returns a *candidate set*, and the false discovery rate (FDR) and the true positive rate (TPR) are evaluated
on the individual selected variables (see
[What is actually
measured](../../../../../cpp/trex_selector_methods/ad/trex_screening/README.md#what-is-actually-measured-in-these-demos)
in the C++ suite README).

This is the R port of the C++ demo
[demo_trex_scr_01_mc_sim_screen_trex](../../../../../cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_01_mc_sim_screen_trex/README.md),
using the `TRexScreeningSelector` class of the TRexSelector package. It keeps the data-generating process (DGP), the
control parameters, the sweep grid, the console tables and the result-file naming of the C++ demo. Indices are 1-based
(R convention). This is the in-memory variant, and Demo 02 is the memory-mapped counterpart.

---

## Data Generation Parameters (`dgp_iid_snr`)

We consider the linear model:

```math
\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, \sigma_{\varepsilon}^2 \boldsymbol{I}_n)
```

- $\boldsymbol{y} \in \mathbb{R}^n$ is the response vector.
- $\boldsymbol{X} \in \mathbb{R}^{n \times p}$ is the design matrix.
- $\boldsymbol{\beta} \in \mathbb{R}^p$ is the coefficient vector, with $s$ nonzero entries.
- $\boldsymbol{\epsilon}$ is the noise vector, i.i.d. normal.
- $\sigma_{\varepsilon}^2$ is the noise variance, calibrated to achieve a target linear SNR.
- $n = 300$, $p = 1{,}000$, $s = 10$ (high-dimensional, $p > n$).

The design matrix has **no correlation structure**:

```math
X_{ij} \sim \mathcal{N}(0,1) \quad \text{i.i.d.}
```

- The active support is drawn uniformly at random *per Monte Carlo (MC) trial*, so the results are not tied to one
  support pattern. The support draw uses its own random number generator (RNG) seed, the trial seed plus `500000`, so it
  stays independent of the design and noise draws.
- All active coefficients are $\beta_j = 1$.
- Noise calibration
  $\sigma_{\varepsilon} = \sqrt{\lVert \boldsymbol{X}\boldsymbol{\beta} \rVert^2 / (n \cdot \mathrm{SNR})}$, and the
  response is centred to mean zero.

![Design-matrix correlation — i.i.d. Gaussian design (no correlation structure)](../dgp_corr_plots/scr_iid.png)

Empirical Pearson correlation of an exemplary design drawn from `dgp_iid_snr` ($n=300$, $p=1{,}000$, seed 2026), in
**natural variable order without hierarchical clustering**. Only the unit diagonal stands out, and the off-diagonal
noise is the $O(1/\sqrt{n})$ sampling fluctuation expected of independent columns. One figure per DGP lives in
[`../dgp_corr_plots/`](../dgp_corr_plots/). Regenerate the whole suite with
[`../generate_corr_plots.sh`](../generate_corr_plots.sh), which drives the shared ggplot2 plotter
[`../../../corr_plt_utils.R`](../../../corr_plt_utils.R).

---

## Control Parameters

```text
K = 20                        # Random experiments per T-loop iteration
max_dummy_multiplier = 10     # Passed on, screening pins the dummy count to p
use_max_T_stop = TRUE         # Passed on, screening runs a single T-loop step
lloop_strategy = "STANDARD"   # L-loop strategy
R_boot = 1000                 # Bootstrap replicates (Bootstrap-CI rule only)
ci_grid_step = 0.001          # Bootstrap-CI threshold grid granularity
solver_type = "TLARS"         # T-Rex solver backend
use_memory_mapping = FALSE    # In-memory variant (Demo 02 flips this)
NUM_MC = 200                  # Monte Carlo repetitions per grid point
```

Screen-TRex has **no target-FDR parameter**. Unlike the classical Terminating-Random Experiments (T-Rex) selector,
screening thresholds the voting statistic instead of calibrating to a user-specified level.

---

## Methods Compared

Two Screen-TRex thresholding rules [[1]](#references), both with `screening_method = "TREX"`:

- **Screen-TRex Ordinary: TLARS** selects $\lbrace j : \Phi_j > 0.5 \rbrace$, a simple majority vote of the random
  experiments (`use_bootstrap_ci = FALSE`).
- **Screen-TRex Bootstrap-CI: TLARS** builds a bootstrap confidence band around the estimated FDR curve
  (`R_boot = 1000` replicates) and picks its threshold from that band (`use_bootstrap_ci = TRUE`).

Both report an **estimated FDR** alongside the realized FDR and TPR. Each MC trial builds the selector with
`trex_screening_selector()`, here for the Bootstrap-CI rule:

```r
library(TRexSelector)

ctrl <- trex_screening_control(
  screening_method = "TREX", use_bootstrap_ci = TRUE,
  solver_type = "TLARS", K = 20L, max_dummy_multiplier = 10L, use_max_T_stop = TRUE,
  lloop_strategy = "STANDARD", use_memory_mapping = FALSE,
  seed = -1L, verbose = FALSE
)
sel <- trex_screening_selector(X, y, ctrl)
sel$select()
fdp <- metric_fdp(sel$selected_indices, true_support)
tpp <- metric_tpp(sel$selected_indices, true_support)
est <- sel$estimated_FDR
```

`make_scr_trex_args()` and `run_mc_screen()` in [`../trex_scr_sim_utils.R`](../trex_scr_sim_utils.R) build exactly
this per trial. `R_boot` and `ci_grid_step` stay at the defaults of `trex_screening_control()`, which equal the values
the C++ and Python demos set. The selector seed `-1L` draws the dummies from hardware entropy in every trial.

---

## The Sweep

A single **SNR sweep** over $\mathrm{SNR} \in \lbrace0.01, 0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$, 200 MC trials per
point, with a fresh design, support and noise draw in every trial. The trial seeds carry the same labels as the C++
source. The `si`-th SNR value uses `base_seed = 24 + (si - 1) * 1000`, and trial `mc = 0, ..., 199` uses
`base_seed + mc`. The seeds do not depend on the method, so both rules screen the same 200 datasets at each SNR point
and differ only in their own random draws.

---

## Output Files

Written to `simulation_results/data/`:

- `scr_screen_trex_snr_n300_p1000.txt` / `.csv`, the FDR, the TPR and the estimated FDR per method and SNR level. The
  comma-separated values (CSV) file is a tidy long table with the columns `method,metric,SNR,value`.

The file names and the CSV schema match the C++ and Python demos. Figures in Portable Network Graphics (PNG) and
Portable Document Format (PDF) go to `simulation_results/plots/`, produced by [`generate_plots.sh`](generate_plots.sh).

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_screening/demo_trex_scr_01_mc_sim_screen_trex/demo_trex_scr_01_mc_sim_screen_trex.R

Rscript "$demo"      # full run, TREX_NUM_WORKERS workers (default 8)
Rscript "$demo" 8    # 8 worker cores
```

MC trials run in parallel on a parallel socket (PSOCK) cluster of spawned R worker processes
([`../../../mc_runtime.R`](../../../mc_runtime.R)). The worker count is the first command-line argument, else
`TREX_NUM_WORKERS`, else 8, and `0` uses every core. Every finished grid cell is appended to a cache in
`simulation_results/cache/`, so a stopped run resumes where it left off, and a completed run removes the cache. The
script also sources [`../trex_scr_sim_utils.R`](../trex_scr_sim_utils.R). For a quick smoke test, reduce `NUM_MC` and
`SNR_GRID` at the top of the script. The recorded reduced run with 25 MC trials took 17 s with 8 workers.

Afterwards, regenerate the figure from the CSV file with [`generate_plots.sh`](generate_plots.sh), which drives the
suite's ggplot2 plotting module [`../trex_scr_plt_utils.R`](../trex_scr_plt_utils.R) through `Rscript` (set `RSCRIPT`
to use another R installation).

---

## Simulation Results

The numbers and figure below are this R run's own results. They come from a reduced run with 25 MC trials per grid
point on library commit f4424a5f (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. R
draws its own random numbers, so they agree with the
[C++
reference](../../../../../cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_01_mc_sim_screen_trex/README.md#simulation-results) up to MC noise, not exactly. The screening tables store only the 25-trial means, without standard
deviations, so agreement is judged by size. The mean absolute difference from the C++ run is $0.043$ in the FDR,
$0.034$ in the TPR and $0.037$ in the estimated FDR, against $0.037$, $0.034$ and $0.046$ between the Python and C++
runs. Both rules screen the same 25 datasets per SNR point, so a deviation at one point repeats in both series and
stems from one dataset realization.

- **Screening does not keep the FDR at the target at low SNR.** At $\mathrm{SNR} \le 0.2$ the realized FDR runs between
  $0.15$ and $0.50$ for both rules, while the TPR stays at or below $0.128$. Screening has no target level that would
  hold the FDR down when almost no signal can be recovered. At $\mathrm{SNR} \le 0.1$ both rules lie up to $0.12$
  above the C++ run. With almost no true selections the false discovery proportion of a trial is close to $0$ or $1$,
  so a mean over 25 trials moves by about $0.1$ from one set of datasets to the next, and the gap is MC noise.
- **Both rules become reliable once signal is present.** At $\mathrm{SNR} = 0.5$ and $0.6$ the Ordinary rule's FDR
  drops to about $0.10$ and lies at $0.041\text{–}0.097$ for $\mathrm{SNR} \ge 1$, while its TPR climbs from $0.444$
  to $1.000$. At $\mathrm{SNR} = 5$ every trial recovers all ten active variables.
- **Bootstrap-CI is the conservative rule, with lower FDR and clearly less power.** Its FDR stays at or below $0.092$
  for $\mathrm{SNR} \ge 0.5$, about half the Ordinary rule's or less up to $\mathrm{SNR} = 1$ ($0.016$ against
  $0.050$ at $\mathrm{SNR} = 1$), while at $\mathrm{SNR} = 2$ both rules reach about $0.09$. The price is a TPR of
  $0.880$ against $1.000$ at $\mathrm{SNR} = 5$ and a much wider gap mid-sweep ($0.332$ against $0.784$ at
  $\mathrm{SNR} = 1$). Choose it when false discoveries are costlier than missed ones. It also runs 1,000 bootstrap
  replicates per trial on top of the voting step.
- **The internal FDR estimate lies above the realized FDR here.** It does so for both rules at every SNR point
  except for the Ordinary rule at $\mathrm{SNR} = 2$ ($0.091$ against $0.097$), for example $0.126$ against $0.050$
  for Ordinary at $\mathrm{SNR} = 1$. The gap is widest at the lowest SNR points ($0.863$ against $0.480$ for
  Ordinary at $\mathrm{SNR} = 0.01$) and for the Bootstrap-CI rule mid-sweep ($0.677$ against $0.016$ at
  $\mathrm{SNR} = 1$). An empty selection has an estimated FDR of $1$ (the estimator $1/\max(1, R)$ of the
  screening paper, with $R$ selected variables), so the mean estimate approaches $1$ where most trials select
  nothing, at low SNR and for the Bootstrap-CI selection. Demo 03 shows this same estimate failing far more
  dramatically under correlation.

TPR (left) and FDR (right) against SNR, one line per thresholding rule. On the FDR panel the solid line is the
realized FDR and the dashed line the procedure's own estimated FDR. The dotted line at $0.1$ is a visual reference
only, since screening has no target FDR.

![Screen-TRex on an i.i.d. design: TPR/FDR vs SNR](simulation_results/plots/scr_screen_trex_snr_n300_p1000.png)

---

## References

1. Machkour, J., Muma, M., & Palomar, D. P., "False Discovery Rate Control for Fast Screening of
   Large-Scale Genomics Biobanks.", IEEE Statistical Signal Processing Workshop (SSP), 2023,
    pp. 666–670, IEEE.
    [DOI-Link](https://doi.org/10.1109/SSP53291.2023.10207957)
