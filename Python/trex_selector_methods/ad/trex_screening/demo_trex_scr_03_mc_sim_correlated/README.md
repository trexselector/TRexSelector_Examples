# Demo 03: Screen-TRex under Correlated Designs (Python)

## Purpose

The demo measures what **predictor correlation does to Screen-TRex**, and whether the **dependency-aware (DA)**
variants repair the damage.
Three correlation structures are put in front of the screener — first-order autoregressive (AR(1)),
equicorrelated, and block-equicorrelated — and in each case the plain Ordinary rule and the Bootstrap-CI rule,
built on a bootstrap confidence interval (CI), are compared against their DA counterparts, which deflate the
vote share of every variable that resembles a correlated neighbour.
Demo 01 established the independent and identically distributed (i.i.d.) baseline that the results here are
read against.
Screening returns a *candidate set*, and the false discovery rate (FDR) and the true positive rate (TPR) are
evaluated on the individual selected variables
(see [What is actually measured](../README.md#what-is-actually-measured-in-these-demos)).

This is the Python port of the C++ demo
[demo_trex_scr_03_mc_sim_correlated](../../../../../cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_03_mc_sim_correlated/README.md),
using `trexselector`'s `TRexScreeningSelector`.

---

## Data Generation Parameters (`dgp_ar1`, `dgp_equi`, `dgp_block_equi`)

We consider the linear model:

```math
\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, \sigma_{\varepsilon}^2 \boldsymbol{I}_n)
```

- $\boldsymbol{y} \in \mathbb{R}^n$ is the response vector.
- $\boldsymbol{X} \in \mathbb{R}^{n \times p}$ is the design matrix.
- $\boldsymbol{\beta} \in \mathbb{R}^p$ is the coefficient vector, with $s$ nonzero entries.
- $\boldsymbol{\epsilon}$ is the noise vector, i.i.d. normal.
- $\sigma_{\varepsilon}^2$ is the noise variance, calibrated to achieve a target linear signal-to-noise ratio (SNR).
- $n = 300$, $p = 1{,}000$, $s = p_1 = 10$ (high-dimensional, $p > n$).

Three correlation structures are used. **AR(1)**, a decaying-correlation chain:

```math
x_j = \rho\, x_{j-1} + \sqrt{1 - \rho^2}\, w_j
\qquad \Longrightarrow \qquad
\mathrm{corr}(x_j, x_{j'}) = \rho^{|j - j'|}
```

**Equicorrelated**, one shared latent factor $z$ driving every column, so *all* pairs correlate equally:

```math
x_j = \sqrt{\rho}\, z + \sqrt{1 - \rho}\, w_j
\qquad \Longrightarrow \qquad
\mathrm{corr}(x_j, x_{j'}) = \rho \quad \forall\, j \neq j'
```

**Block-equicorrelated**, the same construction but with one latent factor $z_k$ per block, so columns
correlate at $\rho$ *within* a block and are independent across blocks. Five contiguous blocks of 200
columns each are used.

- All columns are **standardised to zero mean and unit variance** after generation, which leaves the column
   correlations, and so the meaning of $\rho$, unchanged.
- $\boldsymbol{\beta}$ has $p_1 = 10$ **evenly spaced** active entries, all of equal magnitude
   ($\beta_j = 1$ for the AR(1) parts, $\beta_j = 3$ for the equicorrelated and block-equicorrelated
   parts, matching the C++ source), and the design and the noise are drawn afresh in every Monte Carlo (MC)
   trial.

![Design-matrix correlation — AR(1), rho = 0.5](../dgp_corr_plots/scr_ar1.png)

![Design-matrix correlation — equicorrelated, rho = 0.4](../dgp_corr_plots/scr_equi.png)

![Design-matrix correlation — block-equicorrelated, 5 blocks, rho = 0.9](../dgp_corr_plots/scr_block_equi.png)

Empirical Pearson correlation of exemplary designs, one per data-generating process (DGP), with
$n=300$, $p=1{,}000$ and seed 2026, in **natural variable order — no hierarchical clustering**. The AR(1) panel
is cropped to the first 150 columns so the narrow decaying band around the diagonal stays visible at print size.
The equicorrelated panel is uniformly correlated everywhere (one shared factor), and the block panel shows the
five independent $200 \times 200$ blocks. One figure per DGP lives in [`../dgp_corr_plots/`](../dgp_corr_plots/).
Regenerate the whole suite with [`../generate_corr_plots.sh`](../generate_corr_plots.sh) (shared plotter
[`../../../corr_plt_utils.py`](../../../corr_plt_utils.py)).

---

## Control Parameters

```text
K = 20                       # Random experiments per T-loop iteration
rho_thresh_da = 0.02         # DA skip threshold (EQUI, BLOCK-EQUI), sets the DA-AR1 window
n_blocks = 5                 # Blocks assumed by the DA-BLOCK-EQUI variant (Part 5)
R_boot = 1000                # Bootstrap replicates (Bootstrap-CI rule only)
ci_grid_step = 0.001         # Bootstrap-CI threshold grid granularity
solver = TLARS               # T-Rex solver backend
MC = 200                     # Monte Carlo repetitions per grid point
```

Note that Screen-TRex has **no target-FDR parameter**, because unlike the classical Terminating-Random Experiments
(T-Rex) selector, screening
thresholds the voting statistic instead of calibrating to a user-specified level.

---

## Methods Compared

Every part compares four methods — the two thresholding rules of Demo 01, plain and DA
[[1]](#references):

- **Screen-TRex Ordinary: TLARS** — majority vote $\lbrace j : \Phi_j > 0.5 \rbrace$, no correlation handling
   (`ScreeningMethod.TREX`).
- **Screen-TRex Bootstrap-CI: TLARS** — bootstrap confidence band around the estimated FDR curve
   (`R_boot = 1000` replicates), no correlation handling.
- **Screen-TRex Ordinary+DA / Bootstrap-CI+DA: TLARS** — the same two rules on top of a
   **DA** adjustment (`ScreeningMethod.TREX_DA_AR1`, `.TREX_DA_EQUI`, or
   `.TREX_DA_BLOCK_EQUI`), defined below.

The DA adjustment deflates each vote share before the threshold is applied,

```math
\Phi'_j = \frac{\Phi_j}{2 - \min_{k \in \mathcal{N}(j),\, k \neq j} |\Phi_j - \Phi_k|},
```

where the neighbourhood $\mathcal{N}(j)$ holds the variables within the AR(1) window, all variables (EQUI), or
the variables of the same block (BLOCK-EQUI). A variable whose vote share matches a correlated neighbour's is
divided by up to 2, so a cluster of near-duplicate predictors cannot inflate the selection on its own. The
EQUI and BLOCK-EQUI adjustments are skipped when the estimated correlation does not exceed `rho_thresh_da = 0.02`,
while for AR1 the threshold sets the window half-width $\kappa = \lceil \log 0.02 / \log \hat\rho \rceil$.

The DA variant is always matched to the design that generated the data — this demo therefore reports the
**best case for DA**, not a misspecification study. All methods also report an **estimated FDR**
alongside the realized FDR/TPR. Under correlation the gap between the two becomes the main story.

---

## The Five Parts

| Part | Design | Fixed | Sweep | DA variant |
| :--- | :----- | :---- | :---- | :--------- |
| 1 | AR(1) | $\rho = 0.5$ | SNR $\in \lbrace0.01, 0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$ | DA-AR1 |
| 2 | Equicorrelated | $\rho = 0.4$ | same SNR grid | DA-EQUI |
| 3 | AR(1) | SNR $= 1$ | $\rho \in \lbrace0.1, \dots, 0.9\rbrace$ | DA-AR1 |
| 4 | Equicorrelated | SNR $= 1$ | $\rho \in \lbrace0.1, \dots, 0.9\rbrace$ | DA-EQUI |
| 5 | Block-equicorrelated (5 blocks) | SNR $= 1$ | $\rho \in \lbrace0.1, \dots, 0.9\rbrace$ | DA-BLOCK-EQUI |

Parts 1–2 ask *how much signal is needed at a fixed correlation level*, while Parts 3–5 ask *how much
correlation the screener survives at a fixed signal level*. 200 MC trials per grid point throughout,
with per-cell trial seeds following the C++ source (`base_seed = 42 + idx * 1000`).

---

## Output Files

Written to `simulation_results/data/`, each as `.txt` (human-readable table) and `.csv` (tidy long):

- `scr_ar1_snr_n300_p1000_rho0.50` — Part 1: AR(1), SNR sweep.
- `scr_equi_snr_n300_p1000_rho0.40` — Part 2: equicorrelated, SNR sweep.
- `scr_ar1_rho_n300_p1000_snr1.00` — Part 3: AR(1), $\rho$ sweep.
- `scr_equi_rho_n300_p1000_snr1.00` — Part 4: equicorrelated, $\rho$ sweep.
- `scr_block_equi_rho_n300_p1000_blocks5_snr1.00` — Part 5: block-equicorrelated, $\rho$ sweep.

Each file holds FDR, TPR, and estimated FDR per method and grid point. The file names and comma-separated
values (CSV) schemas match the C++ demo, and the suite plotter [`../trex_scr_plt_utils.py`](../trex_scr_plt_utils.py)
is the same module the C++ suite uses. Figures go to `simulation_results/plots/` as Portable Network Graphics (PNG)
and Portable Document Format (PDF) files, produced by `./generate_plots.sh`.

---

## Running the Demo

```bash
python demo_trex_scr_03_mc_sim_correlated.py   # full run with 8 workers
./generate_plots.sh                            # render the figures below from the saved CSVs
```

MC trials are parallelized with `ProcessPoolExecutor` over `TREX_NUM_WORKERS` worker processes
(default 8, capped at the usable cores, and `0` uses all of them).
This is the longest of the four non-biobank demos, with five parts $\times$ four
methods $\times$ 8–9 grid points $\times$ 200 trials. The recorded reduced run with 25 MC trials took
3 min 14 s with 8 workers.

---

## Simulation Results

The numbers and figures below are this Python run's own results. They come from a reduced run with 25 MC trials per
grid point on library commit f4424a5f (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.
They are compared with the
[C++ reference](../../../../../cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_03_mc_sim_correlated/README.md#simulation-results)
by size, not digit for digit, because the two ports draw from independent random number generator (RNG) streams
(NumPy here, the C++ engine there). The tables store only the 25-trial means without standard deviations. Over
the five tables the mean absolute difference from the C++ run is $0.006\text{–}0.064$ per table in the FDR and
the TPR.

### Part 1 — AR(1) Design, SNR Sweep ($\rho = 0.5$)

- **AR(1) correlation is survivable.** At $\rho = 0.5$ the Ordinary rule's FDR falls from $0.50\text{–}0.60$ at
   the two lowest SNR points to $0.08\text{–}0.10$ while TPR climbs $0.004 \to 1.00$, recovering all ten active
   variables at $\mathrm{SNR} = 5$. For $\mathrm{SNR} \ge 0.5$ the TPR matches Demo 01 within $0.03$ except at
   $\mathrm{SNR} = 0.6$ ($0.572$ vs. $0.488$), while the FDR runs $0.01\text{–}0.06$ higher ($0.134$ vs. $0.070$
   at $\mathrm{SNR} = 1$). The two demos also differ in the
   support placement (evenly spaced here, random there), so the data cannot attribute this gap to the
   correlation alone. Local, decaying dependence does not break the screener.
- **DA lowers the error rate at a modest power cost.** Ordinary+DA-AR1 more than *halves* the plain
   Ordinary FDR for $\mathrm{SNR} \ge 1$ ($0.066$ vs. $0.134$ at $\mathrm{SNR} = 1$, and $0.026$ vs. $0.079$
   at $\mathrm{SNR} = 2$) while giving up only a few points of TPR ($0.732$ vs. $0.804$ at $\mathrm{SNR} = 1$).
- **Bootstrap-CI+DA-AR1 is extremely conservative.** Its FDR never exceeds $0.011$ once
   $\mathrm{SNR} \ge 0.5$, but its TPR tops out at $0.400$ at $\mathrm{SNR} = 5$ — it buys near-zero
   false discoveries by leaving more than half the true signal on the table.
- **The internal estimate is still well-behaved here.** For $\mathrm{SNR} \ge 0.5$ it tracks the realized FDR
   of the plain Ordinary rule within $0.045$ and never lies more than $0.024$ below it. For the other three rules
   it sits above the realized FDR, 2 to 4 times for Ordinary+DA-AR1 ($0.132$ estimated vs. $0.066$ realized at
   $\mathrm{SNR} = 1$) and by $0.25\text{–}0.89$ for the two Bootstrap-CI rules up to $\mathrm{SNR} = 2$. An empty
   selection has an estimated FDR of $1$ (the estimator $1/\max(1, R)$ of the screening paper, with $R$ selected
   variables), so the mean estimate approaches $1$ where most trials select nothing, at low SNR and for the
   Bootstrap-CI selection. The equicorrelated parts below show where this breaks.

TPR (left) and FDR (right) vs. SNR, one line per method. On the FDR panel the solid line is
the realized FDR and the dashed line the procedure's own estimated FDR.

![Screen-TRex on an AR(1) design: TPR/FDR vs SNR](simulation_results/plots/scr_ar1_snr_n300_p1000_rho0.50.png)

### Part 2 — Equicorrelated Design, SNR Sweep ($\rho = 0.4$)

- **Equicorrelation breaks screening outright.** Even at a moderate $\rho = 0.4$, the Ordinary rule's FDR
   sits between $0.79$ and $0.97$ for every $\mathrm{SNR} \ge 0.1$ — four out of five selections are
   false — and it is still $0.793$ at $\mathrm{SNR} = 5$, where TPR has reached $0.988$. More signal
   recovers the true variables but does *not* clean up the candidate set.
- **Plain Bootstrap-CI is no better.** Its FDR stays at $0.79\text{–}0.97$ for $\mathrm{SNR} \ge 0.1$, with
   nearly the Ordinary rule's TPR.
- **DA-EQUI rejects the whole tied top of the vote and selects nothing.** From $\mathrm{SNR} = 0.1$ on both
   DA-EQUI rules return empty sets (FDR $=$ TPR $= 0$), and at $\mathrm{SNR} = 0.01$ their few selections are
   almost all false (Ordinary FDR $0.20$ with TPR $0$, Bootstrap-CI TPR $0.004$, one true discovery in 25
   trials). Screen-TRex runs a single step ($T = 1$), so the vote shares are coarse and
   dozens of variables reach exactly $\Phi_j = 1$, the ten active ones together with the nulls that share
   their factor. Every one of them has a twin with the same share, the adjustment divides it by $2 - 0 = 2$,
   and $\Phi_j' = 0.5$ fails the strict majority rule $\Phi_j' > 0.5$.
   Under equicorrelation the DA-EQUI variants of Screen-TRex therefore carry no information.
- **A non-monotone artifact at the bottom of the sweep.** The realized Ordinary FDR is *lower* at
   $\mathrm{SNR} = 0.01$ ($0.480$) than at $\mathrm{SNR} = 0.1$ ($0.972$). This is not a sweet spot, because at
   $\mathrm{SNR} = 0.01$ the rule finds almost nothing true (TPR $= 0.004$). Low-SNR FDR numbers must be read
   alongside the TPR column.
- **The FDR estimate has already come apart.** For $\mathrm{SNR} \ge 0.1$ the Ordinary estimate reports
   $0.021\text{–}0.120$ while the realized FDR is $0.79\text{–}0.97$, a factor of 8 to 38 too low, in the
   optimistic direction.

TPR (left) and FDR (right) vs. SNR, one line per method. Solid = realized FDR, dashed =
estimated FDR.

![Screen-TRex on an equicorrelated design: TPR/FDR vs SNR](simulation_results/plots/scr_equi_snr_n300_p1000_rho0.40.png)

### Part 3 — AR(1) Design, $\rho$ Sweep (SNR $= 1$)

- **Degradation is gradual and only bites at high $\rho$.** The Ordinary rule holds FDR near
   $0.078\text{–}0.105$ up to $\rho = 0.5$, then deteriorates to $0.193$, $0.195$, $0.289$, and
   finally $0.522$ at $\rho = 0.9$. TPR is remarkably stable ($0.77\text{–}0.85$) up to $\rho = 0.8$ and then
   drops to $0.648$ at $\rho = 0.9$.
- **DA-AR1 buys roughly one step of the $\rho$ grid.** Ordinary+DA-AR1 lowers FDR at every $\rho$
   ($0.362$ vs. $0.522$ at $\rho = 0.9$, and $0.118$ vs. $0.289$ at $\rho = 0.8$) at a cost of five to
   twenty-one points of TPR. It is a real improvement, but it delays the failure rather than preventing it.
- **Bootstrap-CI+DA-AR1 keeps the FDR near zero by declining to select.** Its FDR stays within $0.000\text{–}0.016$
   across the *entire* $\rho$ range — nominally the best result in this demo — but its TPR falls from
   $0.232$ at $\rho = 0.1$ to $0.068$ at $\rho = 0.6$ and $0.000$ at $\rho = 0.8$ and $0.9$. At high correlation it
   returns an empty set. This is an FDR/power trade, not a free fix, and a near-zero FDR
   is only meaningful when read next to its TPR.
- **The estimate degrades in step with the method.** At $\rho = 0.9$ Ordinary reports $0.074$ against a
   realized $0.522$ — the estimate is least trustworthy exactly where the user most needs a warning.

TPR (left) and FDR (right) vs. $\rho$, one line per method. Solid = realized FDR, dashed = estimated FDR.

![Screen-TRex on an AR(1) design: TPR/FDR vs rho](simulation_results/plots/scr_ar1_rho_n300_p1000_snr1.00.png)

### Part 4 — Equicorrelated Design, $\rho$ Sweep (SNR $= 1$)

- **Failure from the very first grid point.** Ordinary FDR starts at $0.626$ for $\rho = 0.1$ and rises
   monotonically to $0.961$ at $\rho = 0.9$, while TPR collapses $0.936 \to 0.056$. Unlike AR(1), there
   is no usable region of the sweep.
- **No variant rescues it.** Plain Bootstrap-CI tracks the Ordinary rule from $\rho = 0.3$ on (FDR
   $0.78 \to 0.96$) and lies clearly below it only at $\rho = 0.1$ ($0.446$ vs. $0.626$) and $\rho = 0.2$
   ($0.714$ vs. $0.787$). Both DA-EQUI rules
   select nothing at any $\rho$ (FDR $=$ TPR $= 0$), for the tie reason explained in Part 2.
- **The demo's central caution is that the FDR estimate is wildly optimistic exactly where the method
   fails.** Across the whole sweep the Ordinary rule's estimate reports $0.027\text{–}0.079$ while the realized
   FDR is $0.63\text{–}0.96$, a gap of a factor of twelve to thirty-one.
   Under equicorrelation the procedure's self-assessment cannot be trusted at all. Contrast this with
   Demo 01, where the same estimate sat *above* the realized FDR.

TPR (left) and FDR (right) vs. $\rho$, one line per method. Solid = realized FDR, dashed = estimated FDR.

![Screen-TRex on an equicorrelated design: TPR/FDR vs rho](simulation_results/plots/scr_equi_rho_n300_p1000_snr1.00.png)

### Part 5 — Block-Equicorrelated Design, $\rho$ Sweep (SNR $= 1$, 5 blocks)

- **Block structure sits between the two extremes — but closer to the bad one.** Ordinary FDR grows
   $0.207 \to 0.899$ over the sweep. It is far better than the fully equicorrelated case at low $\rho$
   ($0.207$ vs. $0.626$ at $\rho = 0.1$), plausibly because independence *across* blocks survives, but by
   $\rho = 0.9$ the two designs are equally hopeless.
- **DA-BLOCK-EQUI trades almost all power for a low FDR.** Ordinary+DA-BLOCK-EQUI keeps the FDR at
   $0.00\text{–}0.29$ up to $\rho = 0.6$ (against $0.21\text{–}0.76$ without DA), but its TPR falls from $0.256$
   at $\rho = 0.1$ to $0.040$ at $\rho = 0.6$ and $0.024$ at $\rho = 0.9$. The adjustment works within each
   block, so the tie effect of Part 2 halves every variable whose vote share has a twin in its block, and
   only shares that stand alone in their block survive.
- **Bootstrap-CI+DA-BLOCK-EQUI selects nothing** at any $\rho$ (FDR $=$ TPR $= 0$).
- **The estimate is again too optimistic for the plain rules, though less catastrophically at weak
   correlation.** Ordinary reports $0.036\text{–}0.099$ against a realized $0.21\text{–}0.90$, a factor of $2.1$
   too low at $\rho = 0.1$ but of $17\text{–}23$ from $\rho = 0.5$ on. As in Part 4, it gives no signal that
   anything has gone wrong. With DA-BLOCK-EQUI it lies above the realized FDR at every $\rho$
   ($0.50\text{–}0.98$ against $0.00\text{–}0.56$), because that rule selects very few variables or none in many
   trials (see Part 1).

TPR (left) and FDR (right) vs. $\rho$, one line per method. Solid = realized FDR, dashed = estimated FDR.

![Screen-TRex on a block-equicorrelated design: TPR/FDR vs rho](simulation_results/plots/scr_block_equi_rho_n300_p1000_blocks5_snr1.00.png)

---

## References

1. Machkour, J., Muma, M., & Palomar, D. P., "False Discovery Rate Control for Fast Screening of
   Large-Scale Genomics Biobanks.", IEEE Statistical Signal Processing Workshop (SSP), 2023,
    pp. 666–670, IEEE.
    [DOI-Link](https://doi.org/10.1109/SSP53291.2023.10207957)
