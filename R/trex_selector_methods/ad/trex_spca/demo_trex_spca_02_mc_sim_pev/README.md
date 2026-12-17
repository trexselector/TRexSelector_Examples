# Demo 02: Cumulative Explained Variance of T-Rex SPCA

## Purpose

While demo 01 asks whether the false discovery rate (FDR) of the loading support is controlled, this demo asks two
other questions. **What proportion of variance does the selected support actually explain, and where does a
non-sparse method's apparent advantage come from?**

It runs all four sweeps of **Fig. 3** of [[1]](#references) for the Terminating-Random Experiments (T-Rex) selector
for sparse principal component analysis (SPCA), with the cumulative explained variance under the paper's
Definition 1, and reports the conventional total-variance normalization alongside it so the two can be compared
directly.
The pairing is the point. Under one denominator ordinary principal component analysis (PCA) looks best, under the
other its overshoot past $100\%$ exposes the variance it takes from null variables, and both readings are computed
from the very same explained variance.
A fifth part maps the realized FDR and true positive rate (TPR) of the first principal component (PC1) over the full
grid of target FDR and signal-to-noise ratio (SNR).

This is the R port of the
[C++ demo](../../../../../cpp/trex_selector_methods/ad/trex_spca/demo_trex_spca_02_mc_sim_pev/README.md),
using `trex_spca_selector()` and `trex_gvs_selector()` of the TRexSelector package. It keeps the
data-generating process (DGP), the sweeps, the measurement definitions and the result-file naming of the C++ demo and
of the
[Python port](../../../../../Python/trex_selector_methods/ad/trex_spca/demo_trex_spca_02_mc_sim_pev/README.md).
Support indices are 1-based (R convention).

The Definition-1 denominator is the **Signal + Mixed explained variance (EV) of the data**, the variance carried
by the true active variables, fixed per dataset and shared by all methods. The R port computes it exactly like the
C++ and Python demos, in `evaluate_spca()` of [`../trex_spca_sim_utils.R`](../trex_spca_sim_utils.R), as
$\lVert \boldsymbol X_{\mathcal A} \rVert_F^2 / (n-1)$ over the columns in the union of the true factor supports.
This convention reproduces the published panels' qualitative behaviour (curves *rising* with the SNR from about
$40\%$, ordinary PCA overshooting far past $100\%$). Normalizing each
method by its **own** Signal + Mixed EV ("Definition 1 as printed") instead is structurally $\geq 100\%$ for
null-capturing methods and inverts the SNR trend, so the published curves are unreachable under it. Digit-level
coincidence with the paper's Fig. 3 remains impossible either way, because the paper's exact normalization cannot
be reconstructed from its text (see [the dedicated section below](#relation-to-the-papers-fig-3)).

---

## Data Generation Parameters (`generate_sparse_factor_model()`)

The sparse $M$-factor model of
[demo 01](../demo_trex_spca_01_mc_sim/README.md#data-generation-parameters-generate_sparse_factor_model),
unchanged:

```math
\boldsymbol{X} = \boldsymbol{Z}\boldsymbol{V}^\top + \boldsymbol{E}
```

- $n = 50$, $p = 100$, $M = 3$ true factors, $\sigma_m \in \lbrace5, 3, 1\rbrace$.
- $p_1 = 10$ active loadings of value $0.9$ per factor, drawn without replacement from a **shared pool** of
   `overlap_pool_size` $= 30$ candidates, so factor supports partially coincide. Unlike demo 01 (which
   mirrors Fig. 2 at $p_1 = 5$), this demo mirrors Fig. 3 and therefore defaults to $p_1 = 10$.
- All methods see the same **center-only** $\boldsymbol{X}$ (covariance-PCA footing).

---

## Control Parameters

```text
tFDR = 0.10           # Target FDR (swept in Part 4)
lambda2 = -1          # < 0 selects the ridge penalty by k-fold CV (lambda2_method = "CV_1SE_CCD")
scaling = L2          # Per-component selector scaling (library default)
num_MC = 200          # Monte Carlo repetitions per grid point
base_seed = 42        # Per-grid-point seed band, derived from the swept value
```

As in demo 01, only the **data** is seeded deterministically, while each trial's dummies come from hardware
entropy (selector `seed = -1L`), which is what makes the Monte Carlo estimate valid. A rerun therefore
reproduces the results to within Monte Carlo noise, not exactly. The seed of a grid point is
`base_seed + round(7 * value) + index` with the 0-based grid index, as in the C++ and Python demos, and trial `mc`
adds `mc * 1000`. The C++ demo stores this offset in an unsigned integer, which wraps the negative offsets of the
SNR sweep, and the Python port mirrors that wrap. R accepts negative seeds, so the R port uses the offsets as they
are. R's generator draws other numbers from the same seeds in any case, so the R data differ from the C++ and Python
data.

---

## Methods Compared

The methods are those of [demo 01](../demo_trex_spca_01_mc_sim/README.md#methods-compared), namely **OrdPCA**,
**OraclePCA** and the four T-Rex SPCA variants crossing `TENET`/`TENET_AUG` with `ACTIVE_SET`/`THRESHOLDED`.

The metrics are those of [demo 01](../demo_trex_spca_01_mc_sim/README.md#metrics), the classical EV, corrected
to the adjusted EV of [[3]](#references), reported as `PEV` (total-variance share), `PEVsig`
(Definition 1) and `PEVsigmix` (the method's own Sig + Mix part, where OrdPCA's is the paper's
"Ordinary PCA (Sig + Mix)" reference curve). As in demo 01, realized FDR is evaluated on the support of PC1 only,
and FDR *control* is assumed for PC1 only, because the overlapping factor supports make later components' ground
truth ambiguous.

---

## The Sweeps

Each part varies **one** axis and holds the rest at their defaults, namely 3 extracted principal components (PCs),
SNR $= 0$ dB, $p_1 = 10$ and $\mathrm{tFDR} = 0.10$.

| Part | Axis | Grid |
| --- | --- | --- |
| 1 | Number of **extracted** PCs | $\lbrace1, 3, 5, 10, 20, 30, 40, 49\rbrace$ |
| 2 | SNR (dB) | $\lbrace-10, -7, -5, -3, 0, 3, 5, 7, 10\rbrace$ |
| 3 | Number of true active loadings $p_1$ | $\lbrace1, 5, 10, 15, 20, 25, 30\rbrace$ |
| 4 | Target FDR | $\lbrace0.01, 0.05, 0.10, 0.15, \ldots, 0.50\rbrace$ |
| 5 | Realized FDR / TPR **heatmaps** over target FDR $\times$ SNR | $11 \times 9$ points, PC1, two responses |

Notes on the grids:

- **Part 1 varies only how many components are *extracted*.** The data keeps its $M = 3$ true factors
   throughout, so every component beyond the third is null by construction and can contribute nothing but
   Null EV. That is exactly what makes the panel diagnostic.
- **Part 1 stops at 49, not at 50.** $\boldsymbol{X}$ is centered, so
   $\operatorname{rank}(\boldsymbol{X}) \leq n - 1 = 49$ and a 50th component carries no variance at all.
   Asking the per-component selector to regress on that null direction throws outright, because its response vector
   is constant. 49 is the largest attainable principal component (PC) count on an $n = 50$ design, not a safety margin.
- **Part 3 is bounded above by the overlap pool.** Each factor draws its support from a shared pool of 30
   candidates, so $p_1 \leq 30$.
- **Only the T-Rex variants respond to Part 4.** The two PCA baselines never see `tFDR`, so they are reported
   as flat reference lines.
- **Parts 2–4 are displayed as cumulative proportion of explained variance (PEV) only.** Their extraction is
   held at the $M = 3$ true factors, so what they show is the cumulative PEV of PCs 1–3 under both
   normalizations. Support-recovery metrics belong to demo 01's sweep. Here they remain in the comma-separated values
   (CSV) files as the data record but are not displayed.
- **Part 5 is the support-recovery counterpart of Part 4**, run over the full 2D grid instead of the 0 dB
   slice, and only for PC1. Each trial runs the per-PC selector for grouped variable selection (GVS) with the
   elastic net (EN), T-Rex+GVS(EN) [[2]](#references), twice on the same data. The plug-in run uses the
   **plug-in response** $y = \boldsymbol{X} v_1$ (what T-Rex SPCA actually regresses on), and the oracle run uses
   the **oracle response** $y = z_1$, the centered true factor scores. The pairing isolates the mechanism behind the FDR
   overshoot at loose targets (see the caveat section below). The data seed of a cell depends on the trial and the
   SNR only, so each heatmap row reuses the same datasets across its targets.

Part 5 calls `trex_gvs_selector()` directly, with the configuration that `trex_spca_selector()` uses per component:

```r
ctrl <- trex_gvs_control(tFDR = tfdr, gvs_type = "EN", lambda2 = -1,
                         lambda2_method = "CV_1SE_CCD", cv_n_lambda = 1000L,
                         solver_type = "TENET", scaling_mode = "L2",
                         seed = -1L, verbose = FALSE)
sel <- trex_gvs_selector(X + 0, y + 0, ctrl)
sel$select()
sel_idx <- sel$selected_indices
```

Here `y` is the first principal component score of `X` from `ml_pca()` for the plug-in response and the centered first
column of the true scores for the oracle response, and `score()` stands for the PC1 FDR and TPR computation in
`.trial_heatmap()` of the demo script. Parts 1–4 build `trex_spca_selector()` exactly as in
[demo 01](../demo_trex_spca_01_mc_sim/README.md#control-parameters).

---

## Output Files

Written to `simulation_results/data/`, one pair per sweep:

- `demo_trex_spca_02_mc_sim_pev_pcs.txt` / `.csv`
- `demo_trex_spca_02_mc_sim_pev_snr.txt` / `.csv`
- `demo_trex_spca_02_mc_sim_pev_loadings.txt` / `.csv`
- `demo_trex_spca_02_mc_sim_pev_tfdr.txt` / `.csv`
- `demo_trex_spca_02_mc_sim_pev_fdr_heatmap.csv`, Part 5 (`response,metric,tfdr,snr_db,value`)

The `pcs` table carries FDR, TPR, `PEV` (total-variance normalization), `PEVsig` (Definition 1) and
`PEVsigmix` (the method's Sig + Mix part) per method, while the `snr`, `loadings` and `tfdr` **tables are
restricted to the cumulative-PEV rows** (PCs 1–3). Every CSV still records all five metrics. The file names and CSV
schemas match the C++ and Python demos.

Figures in Portable Network Graphics (PNG) and Portable Document Format (PDF) go to `simulation_results/plots/`,
produced by [`generate_plots.sh`](generate_plots.sh) via the suite's ggplot2 plotting module
[`../trex_spca_plt_utils.R`](../trex_spca_plt_utils.R), which combines all four sweeps into one panel figure
per normalization:

- `demo_trex_spca_02_mc_sim_pev_signal.png`, the cumulative PEV under Definition 1.
- `demo_trex_spca_02_mc_sim_pev_total.png`, the cumulative PEV as a share of the total variance.
- `demo_trex_spca_02_mc_sim_pev_fdr_heatmap.png`, Part 5, the realized FDR / TPR heatmaps for both responses.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_spca/demo_trex_spca_02_mc_sim_pev/demo_trex_spca_02_mc_sim_pev.R

Rscript "$demo"                       # full run, TREX_NUM_WORKERS workers (default 8)
Rscript "$demo" 12                    # 12 worker cores
TREX_SPCA_PARTS=5 Rscript "$demo"     # only the Part 5 heatmaps
TREX_SPCA_NUM_MC=10 Rscript "$demo"   # pilot run with 10 MC trials per point
```

`TREX_SPCA_NUM_MC=<k>` overrides the Monte Carlo (MC) count for quick pilot runs, and `TREX_SPCA_PARTS` selects which
parts run (default `12345`, while `TREX_SPCA_PARTS=5`, for example, reruns only the FDR/TPR heatmap sweep). These are
the same environment switches as in the C++ and Python demos.

Monte Carlo trials run in parallel on a parallel socket (PSOCK) cluster of spawned R worker processes
([`../../../mc_runtime.R`](../../../mc_runtime.R)), each with single-threaded solvers. The worker count is the first
command-line argument, else `TREX_NUM_WORKERS`, else 8, and `0` uses every core. Every finished cell (one method at
one grid point, or one heatmap cell) is appended to a cache in `simulation_results/cache/`, so a stopped run resumes
where it left off. A completed run removes the cache, and a change of the configuration or of the run tag
`TREX_RUN_TAG` sets an old cache aside. The script also sources
[`../trex_spca_sim_utils.R`](../trex_spca_sim_utils.R).

The PC-count sweep is the most expensive part, because extracting 49 components means 49 independent T-Rex
selections per trial. The recorded run (all five parts, 25 MC trials per grid point, 8 workers) took about 11 min.

Afterwards, regenerate the figures from the CSV files with [`generate_plots.sh`](generate_plots.sh), which drives
[`../trex_spca_plt_utils.R`](../trex_spca_plt_utils.R) through `Rscript` (set `RSCRIPT` to use another R
installation). The figures need `ggplot2` and `patchwork`.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit f4424a5f
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The numbers and figures below are
this R run's own results.

### Agreement with the C++ and Python runs

R draws its own random numbers, so its results agree with the
[C++ reference](../../../../../cpp/trex_selector_methods/ad/trex_spca/demo_trex_spca_02_mc_sim_pev/README.md)
and the Python port up to Monte Carlo noise, not exactly. The result files carry no standard deviations, so each
R − C++ difference is set against the Python − C++ difference of the same cell.

- Over the 816 FDR and TPR cells of the four sweeps and the heatmap, the mean absolute difference to C++ is
   $0.010\text{–}0.015$ per table for R and $0.006\text{–}0.014$ for Python. The largest single gap is $0.117$ for R
   and $0.115$ for Python, both in the same heatmap cell, the oracle FDR at $\mathrm{tFDR} = 0.45$ and $-10$ dB. There
   R ($0.432$) and Python ($0.430$) agree with each other and both sit above C++ ($0.315$).
- Over the PEV cells the mean absolute difference to C++ is $0.0052\text{–}0.0066$ per table for R and
   $0.0040\text{–}0.0060$ for Python.
- The mean signed difference of R to C++ stays within $0.004$ in every table, so R shows no systematic offset.

R's gaps to C++ are of the same size as Python's, so the three ports agree up to Monte Carlo noise. As a supporting
check, the per-trial false discovery and true positive proportions lie in $[0, 1]$, so a proportion with mean $m$ has
a standard deviation of at most $\sqrt{m(1-m)}$. Under this loose bound no FDR or TPR cell lies more than two
standard errors of the difference from C++.

### Cumulative PEV under Definition 1

- **Panel (a) is the clearest statement in this suite.** The data has three true factors, so every component past
   the third can only add Null EV, and that is exactly what the curves show. Ordinary PCA climbs from $65.1\%$ at
   one PC past the $100\%$ line between five and ten PCs to $164.5\%$ at 49. By the time it has extracted 49
   components it is reporting about two thirds more variance than the true active variables carry. Its dashed
   Sig + Mix decomposition levels off near $108\%$ ($108.1\%$ at 40 PCs, $107.8\%$ at 49), and everything between
   the solid and dashed curves is Null EV.
- **OraclePCA climbs past the line as well**, to $117.6\%$ at 49 PCs, and crosses the dashed OrdPCA reference
   between 10 and 20 PCs. It is an oracle only about the support *size* $p_1$. A plausible reading is that on the
   components beyond the third, which carry no factor, its $\text{top-}p_1$ thresholding keeps mostly null variables
   and the renormalization hands them full weight, so knowing the cardinality does not protect against thresholding
   noise.
- **The four T-Rex variants stay nearly flat.** From 3 to 49 PCs they gain only $2.5\text{–}3.9$ points
   ($77.3\text{–}77.7\% \to 80.2\text{–}80.3\%$ for `ACTIVE_SET`,
   $81.7\text{–}81.9\% \to 85.6\text{–}85.7\%$ for `THRESHOLDED`),
   while OraclePCA gains $34.5$ points and ordinary PCA $73.1$. They decline to claim variance that is not theirs
   even when handed 46 components they do not need. The data do not record the supports on the extra components,
   so whether the selector returns (near-)empty supports there is not measured.
- **Panel (b) rises with SNR, as in the published Fig. 3(b).** At $-10$ dB the true active columns are
   dominated by noise that no 3-component method can capture, so everything sits low, at $39.2\text{–}45.3\%$ for
   the T-Rex variants, $47.6\%$ for OraclePCA and $71.0\%$ for ordinary PCA. Ordinary PCA's dashed Sig + Mix curve
   sits at $50.7\%$ there, so $20.3$ points of its $23.4$-point lead over OraclePCA are Null EV. With rising SNR the
   `THRESHOLDED` variants and OraclePCA converge toward the line ($92.8\text{–}93.0\%$ and $94.0\%$ at $+10$ dB), the
   `ACTIVE_SET` variants level off at $81.1\text{–}84.8\%$ from $+5$ dB up, and ordinary PCA's solid and dashed curves
   merge at $98.8\%$. At high SNR there is hardly any null variance left to harvest.
- **Panel (c) is non-monotone.** All methods start near or above $100\%$ at $p_1 = 1$ ($99.4\text{–}99.9\%$ for
   the sparse methods, $106.8\%$ for ordinary PCA, split again by its dashed curve at $103.4\%$). They sag to a
   minimum at $p_1 = 15$ ($73.9\text{–}74.0\%$ `ACTIVE_SET`) or $p_1 = 20$ ($77.6\text{–}77.7\%$ `THRESHOLDED`,
   $79.7\%$ OraclePCA, $85.3\%$ ordinary PCA) and recover toward $p_1 = 30$ ($78.7\text{–}78.8\%$,
   $80.9\text{–}81.1\%$, $84.7\%$ and $87.4\%$). At $p_1 = 1$ the union of the factor supports holds at most three
   variables, and at $p_1 = 30$ every factor's support is the whole overlap pool, so the three supports coincide. The
   middle of the range is where support selection actually matters.
- **Panel (d) shows the price of a strict target.** The two ordinary-PCA references are `tFDR`-blind and sit flat
   up to Monte Carlo noise ($90.2\text{–}91.2\%$ solid, $88.2\text{–}89.0\%$ dashed), as does OraclePCA
   ($81.7\text{–}83.2\%$). The T-Rex variants pay most at the strictest target ($61.9\text{–}62.6\%$ `ACTIVE_SET` and
   $66.0\text{–}66.2\%$ `THRESHOLDED` at $\mathrm{tFDR} = 0.01$). The step to $\mathrm{tFDR} = 0.05$ adds
   $9.6\text{–}10.8$ and $13.4\text{–}13.5$ points, and the whole range from $0.05$ to $0.50$ adds only
   $8.4\text{–}10.0$ and $9.2\text{–}9.3$ more ($75.4\% \to 81.0\text{–}82.2\%$ and $80.9\% \to 88.8\%$ from
   $\mathrm{tFDR} = 0.10$ to $0.50$).
   `THRESHOLDED` passes OraclePCA from $\mathrm{tFDR} = 0.20$ on. Loosening the target buys captured variance
   slowly, and it pays for it in realized FDR (see the caveat below).

![T-Rex SPCA: cumulative PEV (Definition 1)](simulation_results/plots/demo_trex_spca_02_mc_sim_pev_signal.png)

### The same variance, normalized by the total variance

Read through the conventional denominator, the ranking of the methods stays the same, but nothing marks ordinary
PCA's surplus as Null EV, and the story becomes "sparsity costs variance":

- In panel (a) ordinary PCA rises to exactly $100.0\%$ at 49 PCs. With $n - 1 = 49$ components it spans the
   whole centered row space and reproduces the data completely. The T-Rex variants reach $48.8\text{–}52.1\%$ at
   49 PCs and add only $1.3\text{–}1.8$ points after five components, which is the same flatness as before seen from
   the other side. OraclePCA keeps climbing, from $52.7\%$ at five PCs to $71.5\%$ at 49.
- The gap between the two figures at $p_1 = 10$ and 49 PCs is the whole argument in two numbers. Ordinary PCA
   explains $100.0\%$ of the total variance, and $164.5\%$ of the variance that belongs to the true active
   variables.

![T-Rex SPCA: cumulative PEV (total variance)](simulation_results/plots/demo_trex_spca_02_mc_sim_pev_total.png)

### Relation to the paper's Fig. 3

The paper's text does not pin down the normalization behind its plotted curves. The
[C++ README](../../../../../cpp/trex_selector_methods/ad/trex_spca/demo_trex_spca_02_mc_sim_pev/README.md)
reports that no constructible denominator reproduces all published anchors, so digit-level agreement with Fig. 3 is
not attainable from the paper alone. A self-normalized reading of Definition 1 is ruled out entirely, because it is
$\geq 100\%$ by construction for null-capturing methods and inverts the SNR trend. This demo therefore uses the fixed
active-column denominator throughout, which reproduces the figure's qualitative content. In the R run the curves
rise with SNR, ordinary PCA's Null-EV overshoot passes $100\%$, the T-Rex variants stay below $100\%$ in every
sweep, and the same ranking reads as a cost of sparsity under one normalization and as harvested Null EV under
the other.

### A caveat on FDR at loose targets

Part 5 maps the realized FDR and TPR of PC1's support over the **full** (target FDR $\times$ SNR) grid,
25 MC trials per cell in the recorded run, with the same datasets across each row's targets. The FDR panels show
the realized FDR on a red scale from $0$, and whether a cell is in control is read against its column's target.
Each configuration is run for two selector responses, and the pairing is a controlled test of the mechanism
suspected behind the overshoot:

- **plug-in response** $y = \boldsymbol{X} v_1$, the ordinary PC1, exactly what T-Rex SPCA regresses on.
   The regression's own true support is **dense** ($v_1$ is nonzero on every variable), while the scoring truth
   is the sparse factor-model support.
- **oracle response** $y = z_1$, the true factor scores (unobservable in practice). Here the regression
   truth is no longer dense. It lies within the union of the factor supports, so selector-level control and
   factor-model scoring come much closer, though they need not coincide while the supports overlap.

![T-Rex SPCA: realized FDR / TPR heatmaps](simulation_results/plots/demo_trex_spca_02_mc_sim_pev_fdr_heatmap.png)

What the grid shows:

- **Under the plug-in response the realized FDR overshoots already at the strict targets, and from
   $\mathrm{tFDR} = 0.25$ at every SNR.** At $\mathrm{tFDR} = 0.05$ the realized FDR is $0.023\text{–}0.133$, above
   target at six of the nine SNR points. At $0.10$ it is $0.049\text{–}0.183$, above target at $-10$ dB ($0.138$)
   and from $+3$ dB up ($0.112\text{–}0.183$). At $0.15$ and $0.20$ eight of the nine cells exceed their target (all
   but $-5$ dB), and from $0.25$ on every cell does, by $+0.004$ to $+0.144$ at $0.25$, growing to $+0.031$ to
   $+0.174$ at $0.50$ (realized $0.531\text{–}0.674$). The excess is present at every SNR, so low SNR is not its
   cause.
- **Under the oracle response most of the overshoot vanishes.** With the true factor as response the realized FDR
   stays at or below target through $\mathrm{tFDR} = 0.25$ at every SNR (for example $0.067\text{–}0.096$ against
   $0.15$ and $0.119\text{–}0.160$ against $0.20$), and at the strict targets it is far below them
   ($0.011\text{–}0.035$ against $0.10$). From $0.30$ on only the $+10$ dB cell drifts above target, by $+0.001$ at
   $0.30$ up to $+0.029$ at $0.45$ ($0.479$), while the other eight cells of each column stay below.
   The two responses share the data and the selector, so the comparison attributes the bulk of the plug-in
   overshoot to the response. A plausible reading is the **evaluation mismatch**, a dense-truth regression scored
   against a sparse truth, rather than a failure of the selector. A small overshoot remains at loose targets and
   high SNR even under the oracle response.
- **TPR is a non-issue except in the strict-target / low-SNR corner.** It is $\geq 0.960$ everywhere outside the
   $\mathrm{tFDR} = 0.01$ column, and inside it dips only at low SNR, where the selector keeps too few variables
   ($0.648$ plug-in and $0.440$ oracle at $-10$ dB, $1.000$ and $0.976$ at $-7$ dB). Panel (d) runs at $0$ dB,
   where the PC1 TPR is $1.000$ even at $\mathrm{tFDR} = 0.01$, so its PEV dip at the strictest target does not
   come from this corner.
- **The sweep CSVs show the same overshoot for the full T-Rex SPCA pipeline.** Their FDR rows (PC1, all four
   variants, $\mathrm{tFDR} = 0.10$ unless swept) read $0.061\text{–}0.174$ over the PC-count sweep at $0$ dB,
   $0.079\text{–}0.131$ up to $-3$ dB and $0.084\text{–}0.173$ from $0$ dB up in the SNR sweep, and
   $0.627\text{–}0.634$ at $\mathrm{tFDR} = 0.50$. The realized FDR also depends on the support size. It is
   $0.000$ at $p_1 = 1$, $0.102\text{–}0.127$ at $p_1 = 5$ and $10$, $0.181\text{–}0.217$ at
   $p_1 = 15\text{–}25$ and $0.120\text{–}0.131$ at $p_1 = 30$. The data do not show what drives the dependence on
   $p_1$.

**Consequences.** At this suite's default $\mathrm{tFDR} = 0.10$ the realized PC1 FDR stays within $0.09$ of the
target over the whole SNR range ($0.183$ at $+3$ dB in the heatmap, $0.173$ at $+7$ dB in the SNR sweep), with most
of the excess at $+3$ dB and above. Loosening the target is a poor trade under factor-model scoring, because
from $0.10$ to $0.50$ it buys six to seven PEV points (panel (d), `ACTIVE_SET`) while the realized factor-model FDR
climbs to $0.53\text{–}0.67$.
The general lesson is that the FDR control the selector aims at is conditional.
**T-Rex SPCA aims to control the FDR of the regression it is handed, and that transfers to the factor model
only insofar as the plug-in PC is a faithful proxy for the factor** (see also demo 01's union-FDR
section for the same condition read across components).

---

## References

1. Machkour, J., Breloy, A., Muma, M., Palomar, D. P., & Pascal, F., "Sparse PCA with False Discovery Rate Controlled
   Variable Selection.", IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2024,
   pp. 9716–9720, IEEE.
   [DOI-Link](https://doi.org/10.1109/ICASSP48485.2024.10448237)
2. Machkour, J., Muma, M., & Palomar, D. P., "False Discovery Rate Control for Grouped Variable Selection
   in High-Dimensional Linear Models using the T-Knock Filter.", European Signal Processing Conference (EUSIPCO), 2022,
    pp. 892–896, European Association for Signal Processing (EURASIP).
    [DOI-Link](https://doi.org/10.23919/EUSIPCO55093.2022.9909883)
3. Zou, H., Hastie, T., & Tibshirani, R., "Sparse Principal Component Analysis.", Journal of Computational
   and Graphical Statistics, vol. 15, no. 2, 2006, pp. 265–286, Taylor & Francis.
   [DOI-Link](https://doi.org/10.1198/106186006X113430)
