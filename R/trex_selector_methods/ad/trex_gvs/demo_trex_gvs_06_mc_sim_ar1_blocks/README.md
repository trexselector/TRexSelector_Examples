# Demo 06: T-Rex+GVS on AR(1) Blocks

## Purpose

Evaluate the Terminating-Random Experiments (T-Rex) selector with grouped variable selection (GVS), T-Rex+GVS, when
the within-block correlation follows a **first-order autoregressive (AR(1)) time-series structure** instead of
equicorrelation. The demo uses the four-block active/trap geometry of
[Demo 03](../demo_trex_gvs_03_mc_sim_mixed_blocks/README.md), but replaces its shared-latent-factor equicorrelated
model with an AR(1) Toeplitz covariance within each block, so it tests robustness to decaying correlation patterns.
Selection and evaluation are per variable (see
[What is actually measured](../../../../../cpp/trex_selector_methods/ad/trex_gvs/README.md#what-is-actually-measured-in-these-demos)
in the C++ suite README).

This is the R port of the C++ demo
[demo_trex_gvs_06_mc_sim_ar1_blocks](../../../../../cpp/trex_selector_methods/ad/trex_gvs/demo_trex_gvs_06_mc_sim_ar1_blocks/README.md),
using the `trex_gvs_selector()` of `TRexSelector`. It keeps the data-generating process (DGP), control
parameters, sweep, console summaries and result-file naming of the C++ demo. Indices are 1-based (R convention).

---

## Data Generation Parameters (`dgp_ar1_blocks_snr`)

The data follow the linear model

```math
\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, \sigma_{\varepsilon}^2 \boldsymbol{I}_n)
```

- $\boldsymbol{y} \in \mathbb{R}^n$ is the response vector.
- $\boldsymbol{X} \in \mathbb{R}^{n \times p}$ is the design matrix.
- $\boldsymbol{\beta} \in \mathbb{R}^p$ is the coefficient vector, with $s$ nonzero entries.
- $\boldsymbol{\epsilon}$ is the noise vector, independent and identically distributed (i.i.d.) normal.
- $\sigma_{\varepsilon}^2$ is the noise variance, calibrated to a target signal-to-noise ratio (SNR) as
  $\sigma_{\varepsilon}^2 = \widehat{\mathrm{Var}}(\boldsymbol{X}\boldsymbol{\beta}) / \mathrm{SNR}$.
- $n = 200$, $p = 500$, $s = 150$ (the sum of the three active blocks).

Unlike Demos 01–05, the within-block structure is **not** equicorrelated. Each block $k$ follows an AR(1) Toeplitz
covariance,

```math
\Sigma_k(i,j) = \rho^{\lvert i-j \rvert},
```

generated as $X_{\text{block}} = Z U$, where $Z$ has i.i.d. $\mathcal{N}(0,1)$ entries and $U$ is the upper-triangular
Cholesky factor of $\Sigma_k$ returned by `chol()`, so that $U^\top U = \Sigma_k$.

- Same four-block geometry as Demo 03, with sizes $\lbrace20, 50, 80, 65\rbrace$ (215 grouped columns in total).
- **Blocks 1–3 are active** ($\beta_j = 3$), while **block 4 is an inactive AR(1) trap** ($\beta_j = 0$).
- Each trial shuffles the block order and spreads the 285 remaining columns as gaps around the blocks, with at least
  one gap column between two blocks. The gap columns are i.i.d. $\mathcal{N}(0,1)$.
- The correlation between two variables of the same block decays with their column distance, so a block no longer
  behaves like a single tight cluster. Variables at opposite ends of a large block can be nearly uncorrelated.

![Design-matrix correlation, block-diagonal AR(1), natural order (no clustering)](../dgp_corr_plots/gvs_ar1_blocks.png)

Empirical Pearson correlation of an exemplary design drawn from this DGP (`dgp_ar1_blocks_snr`, $n=200$, $p=500$,
$\rho = 0.85$, seed 2026), in **natural variable order without hierarchical clustering**. Instead of the solid squares
of the equicorrelated demos, each block shows as a **band that fades off the diagonal** with the $\rho^{|i-j|}$ decay.
In the two large blocks the band dies out well before the block ends. At this $\rho$ even neighboring columns stay below
`corr_max = 0.98`, so the fixed cut of the hierarchical agglomerative clustering (HAC) leaves every variable in its own
cluster. One figure per DGP lives in [`../dgp_corr_plots/`](../dgp_corr_plots/). Regenerate the whole suite with
[`../generate_corr_plots.sh`](../generate_corr_plots.sh) (shared plotter
[`../../../corr_plt_utils.R`](../../../corr_plt_utils.R)).

---

## Control Parameters

```text
K = 20                          # Random experiments per T-loop iteration
tFDR = 0.1                      # Target FDR
corr_max = 0.98                 # HAC auto-clustering correlation threshold
hc_linkage = SINGLE             # Single-linkage HAC
lambda2_method = "CV_1SE_CCD"   # Elastic-net penalty selection, EN rows (TENET, TENET_AUG)
lambda2_method = "CV_1SE_IEN_CCD"  # IEN rows (TIENET_AUG)
cv_dfmax_ratio = 1.0            # IEN support cap 1.0 * n_train = 180 (default 0.8 gives 144)
num_MC = 200                    # Monte Carlo repetitions per grid point
seed = 2026                     # Base seed, trial k uses 2026 + k - 1
```

---

## Methods Compared

Three T-Rex+GVS solver variants are compared. **TENET** runs the elastic net (EN) [[3]](#references),
**TENET_AUG** its row-augmented form [[1]](#references), and **TIENET_AUG** the informed elastic net (IEN)
[[2]](#references). All three use single-linkage HAC grouping. TENET and TENET_AUG select $\lambda_2$ with
`CV_1SE_CCD`, and TIENET_AUG with `CV_1SE_IEN_CCD`, the rule built for the IEN geometry, with its support cap raised
to $180$ variables (see [Demo 01](../demo_trex_gvs_01_mc_sim_hastie_en_blocks/README.md), Part 2), as in the C++ and
Python demos. The script lists them in `GVS_METHODS`.

- **TENET**: `gvs_type = "EN"`, `solver_type = "TENET"`
- **TENET_AUG**: `gvs_type = "EN"`, `solver_type = "TENET_AUG"`
- **TIENET_AUG**: `gvs_type = "IEN"`, `lambda2_method = "CV_1SE_IEN_CCD"`, `cv_dfmax_ratio = 1.0`,
  `solver_type = "TIENET_AUG"`

Each Monte Carlo (MC) trial builds the selector through the shared adapter `.gvs_select()` in
[`../../../simulation_utils.R`](../../../simulation_utils.R), here for TENET:

```r
library(TRexSelector)

ctrl <- trex_gvs_control(
  tFDR = 0.1, gvs_type = "EN", corr_max = 0.98, hc_linkage = "SINGLE",
  lambda2_method = "CV_1SE_CCD", cv_seed = trial_seed,
  solver_type = "TENET", K = 20L, max_dummy_multiplier = 10, use_max_T_stop = TRUE,
  lloop_strategy = "HCONCAT", tloop_stagnation_stop = TRUE,
  tloop_max_stagnant_steps = 5, use_memory_mapping = FALSE,
  seed = trial_seed, verbose = FALSE
)
sel <- trex_gvs_selector(X, y, ctrl)
sel$select()
fdp <- metric_fdp(sel$selected_indices, true_support)
tpp <- metric_tpp(sel$selected_indices, true_support)
```

TENET_AUG changes only `solver_type`. TIENET_AUG sets `gvs_type = "IEN"` and `solver_type = "TIENET_AUG"`, so its
rows run the augmented IEN solver as in C++ and Python, and it passes `lambda2_method = "CV_1SE_IEN_CCD"` with
`cv_dfmax_ratio = 1.0`. The trial seed $2026 + k - 1$ of trial $k$ seeds the DGP, the selector and the
cross-validation folds.

---

## The Sweep

A single **2-D SNR $\times$ $\rho$ grid**, over
$\mathrm{SNR} \in \lbrace0.2, 0.5, 1, 2, 5\rbrace$ and
$\rho \in \lbrace0.30, 0.50, 0.70, 0.85, 0.90, 0.99\rbrace$, with 200 MC trials per cell. Here $\rho$ is the AR(1)
coefficient of the within-block Toeplitz covariance, so it sets how fast the correlation decays with column distance
rather than a uniform within-block correlation level.

---

## Output Files

The run writes `gvs_ar1_blocks_2d.txt` and `gvs_ar1_blocks_2d.csv` to `simulation_results/data/`. They hold the mean
false discovery proportion (FDP) and true positive proportion (TPP) of each method over the SNR $\times$ $\rho$ grid,
and the comma-separated values (CSV) file adds their standard deviations. The file names and the CSV schema match the
C++ and Python demos.

Figures in Portable Network Graphics (PNG) and Portable Document Format (PDF) go to `simulation_results/plots/`,
with the same file names as in the Python suite.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_gvs/demo_trex_gvs_06_mc_sim_ar1_blocks/demo_trex_gvs_06_mc_sim_ar1_blocks.R

Rscript "$demo"      # full run, TREX_NUM_WORKERS workers (default 8)
Rscript "$demo" 8    # 8 worker cores
```

- For a shorter run, set `TREX_NUM_MC` (for example `TREX_NUM_MC=25`), and `TREX_SOLVERS` selects the methods.
- MC trials run in parallel on a parallel socket (PSOCK) cluster of spawned R worker processes
  ([`../../../mc_runtime.R`](../../../mc_runtime.R)). The worker count is the first command-line argument, else
  `TREX_NUM_WORKERS`, else 8, and `0` uses every core.
- Every finished grid cell is appended to a cache in `simulation_results/cache/`, so a stopped run resumes where it left
  off, and a completed run removes the cache.
- The script also sources [`../../../support_generators.R`](../../../support_generators.R),
  [`../../../simulation_utils.R`](../../../simulation_utils.R), [`../trex_gvs_dgps.R`](../trex_gvs_dgps.R) and
  [`../trex_gvs_sim_common.R`](../trex_gvs_sim_common.R).

The recorded reduced run with 25 MC trials took about 25 minutes on 8 workers.

Afterwards, regenerate the figure from the CSV file with [`generate_plots.sh`](generate_plots.sh), which drives the
suite's ggplot2 plotting module [`../trex_gvs_plt_utils.R`](../trex_gvs_plt_utils.R) through `Rscript` (set `RSCRIPT`
to use another R installation).

---

## Simulation Results

The numbers and figure below are this R run's own results. They come from a reduced run with 25 MC trials per grid
point on library commit f4424a5f (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.
The false discovery rate (FDR) and
the true positive rate (TPR) of a cell are the means of FDP and TPP over its trials. R draws its own random numbers,
so the results agree with the
[C++ reference](../../../../../cpp/trex_selector_methods/ad/trex_gvs/demo_trex_gvs_06_mc_sim_ar1_blocks/README.md#simulation-results)
and the
[Python port](../../../../../Python/trex_selector_methods/ad/trex_gvs/demo_trex_gvs_06_mc_sim_ar1_blocks/README.md#simulation-results)
up to MC noise, not exactly. A cell-by-cell comparison with the C++ run, with $z$ the difference divided by
the combined MC standard error of the two 25-trial means, finds no cell with $|z| > 3$ among the 180 cells
of this demo (FDR and TPR of every solver at every grid point), and the largest is $|z| = 1.78$. Over Demos 01–07 of
the T-Rex+GVS suite no cell of 1,326 has $|z| > 3$.

- **TENET** and **TENET_AUG** keep the FDR below the $\mathrm{tFDR} = 0.1$ target in every cell (no cyan cells). They
  return identical numbers (means and standard deviations agree in every cell). Their FDR is $0\text{–}0.012$ at
  $\rho = 0.3$, rises column by column to a peak of $0.086$ ($\mathrm{SNR} = 5$, $\rho = 0.9$), and is
  $0.058\text{–}0.080$ at $\rho = 0.99$. The C++ run has one cell just above the target ($0.105$ at
  $\mathrm{SNR} = 5$, $\rho = 0.9$). The FDR of **TIENET_AUG** peaks at $0.052$, and from $\rho = 0.9$ on it lies
  below TENET's in every cell.
- **Up to $\rho = 0.9$ the TPR recovers much more slowly with SNR than in the equicorrelated demos.** At
  $\mathrm{SNR} = 5$, TENET's TPR runs $0.014 / 0.12 / 0.50 / 0.89 / 0.95 / 0.97$ across
  $\rho \in \lbrace0.3, 0.5, 0.7, 0.85, 0.9, 0.99\rbrace$, so the $\text{low-}\rho$ columns barely lift off zero. At
  $\rho = 0.5$ and $\mathrm{SNR} = 5$ it reaches $0.12$ here, against $0.91$ in the R run of the equicorrelated Demo 03.
  The AR(1) decay keeps only nearby columns of a block strongly correlated, so the active columns share no common factor
  and plausibly each carries too little of the signal on its own at $n = 200$. The HAC grouping is not the cause,
  because below $\rho = 0.99$ neighboring columns stay under `corr_max = 0.98` and the fixed cut leaves every variable
  in its own cluster, here as in Demo 03. The C++ and Python runs show the same gap. Full recovery needs both a high
  $\rho$ and a high SNR, and only the $\rho = 0.99$ column starts high ($0.80$ already at $\mathrm{SNR} = 0.2$).
- **TIENET_AUG** has less power than the TENET variants, as in most cells of the other block demos. It gains power
  with SNR (from $0.090$ to $0.87$ at $\rho = 0.9$, against $0.95$ for TENET at $\mathrm{SNR} = 5$). In the
  $\rho = 0.99$ column, the only one where neighboring columns exceed `corr_max = 0.98` and single-linkage HAC chains
  each block into one cluster, its TPR stays far below TENET's at $0.010\text{–}0.101$, rising with SNR, on average
  1.4 to 15.1 of the 150 active variables. Its FDR there is $0.007\text{–}0.014$. At $\rho \le 0.5$, where every
  method stays at a TPR of at most $0.12$, TIENET_AUG trails TENET by at most $0.016$.
- The $\rho$ axis is the most informative view of this demo. Recovery degrades sharply as $\rho$ decreases and the
  AR(1) decay becomes steeper. At $\mathrm{SNR} = 2$, TENET's TPR falls from $0.95$ at $\rho = 0.99$ to $0.81$ at
  $0.85$, $0.35$ at $0.7$ and $0.046$ at $0.5$.

TPR (top) and FDR (bottom) heatmaps over the SNR $\times$ $\rho$ grid, one column per solver.
FDR cells above the $\mathrm{tFDR} = 0.1$ target would be outlined in cyan (none are here).

![AR(1) blocks SNR × rho sweep](simulation_results/plots/gvs_ar1_blocks_2d.png)

---

## References

1. Machkour, J., Muma, M., & Palomar, D. P., "False Discovery Rate Control for Grouped Variable Selection
   in High-Dimensional Linear Models using the T-Knock Filter.", European Signal Processing Conference (EUSIPCO), 2022,
   pp. 892–896, European Association for Signal Processing (EURASIP).
   [DOI-Link](https://doi.org/10.23919/EUSIPCO55093.2022.9909883)
2. Machkour, J., Muma, M., & Palomar, D. P., "The Informed Elastic Net for Fast Grouped Variable Selection and
   FDR Control in Genomics Research.", Workshop on Computational Advances in Multi-Sensor Adaptive Processing (CAMSAP),
   2023, pp. 466–470, Institute of Electrical and Electronics Engineers (IEEE).
   [DOI-Link](https://doi.org/10.1109/CAMSAP58249.2023.10403489)
3. Zou, H., & Hastie, T. (2005). "Regularization and variable selection via the elastic net." *Journal of the Royal
   Statistical Society: Series B (Statistical Methodology)*, 67(2), pp. 301–320.
   [DOI-Link](https://doi.org/10.1111/j.1467-9868.2005.00503.x)
