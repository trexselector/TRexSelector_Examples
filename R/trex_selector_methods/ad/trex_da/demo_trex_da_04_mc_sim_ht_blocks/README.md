# Demo 04: DA-TRex+BT (Binary-Tree Dependency-Aware T-Rex) on Heavy-Tailed Block Data

Monte Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
the binary tree (BT) group design, **DA-TRex+BT** (`da_method = "BT"`), on a **heavy-tailed** block-diagonal Toeplitz
design. The predictors always follow a multivariate $\text{Student-}t(\nu{=}3)$ law, and the response noise is either
Gaussian (**s1_Gauss**) or $t(\nu{=}3)$ (**s2_Heavy**).

The demo asks how much heavy tails cost in false discovery rate (FDR) control and power. It runs five
ceteris-paribus sweeps plus a dedicated linkage sweep, each under both noise scenarios and the three hierarchical
agglomerative clustering (HAC) linkage methods (Single / Complete / Average). The sweeps vary

- the signal-to-noise ratio (SNR),
- the correlation $\rho$,
- the block size $Q$,
- the number of blocks $M$,
- the target FDR (tFDR).

Common setup:

- $n=150$, amplitude $1.0$, $\rho=0.8$, $\nu=3$,
- $\mathrm{tFDR}=0.2$, $K=20$ random experiments, $\mathrm{MC}=200$ per grid point,
- solvers TLARS / TAFS / TOMP, plus TLARS_STAG (TLARS with the T-loop stagnation stop on, window 7, see the
  [C++ suite README](../../../../../cpp/trex_selector_methods/ad/trex_da/README.md)).

R port of the C++ demo
[cpp/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks](../../../../../cpp/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks/README.md)
with the same data-generating process (DGP), control parameters, sweep axes, console summaries, and result-file
naming. Indices are 1-based (R convention). The numbers below are this R run's own results. R draws its own random
numbers, so they differ from the C++ and Python runs within MC noise, not exactly. A cell-by-cell comparison
with the C++ run, with $z$ the difference divided by the combined MC standard error of the two 25-trial
means, finds $2$ cells with $|z| > 3$ among the 2,160 cells of this demo (FDR and true positive rate (TPR) of every
solver at every grid point), no more than noise alone produces, and the mean gap $|R - C|$ is $0.044$.

The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for TAFS/TOMP, `0` for
TLARS and TLARS_STAG) in every part, as in C++. TAFS runs with its adaptive forward stepwise (AFS) shrinkage
parameter `rho_afs = 0.3` throughout (`0` for TLARS, TLARS_STAG and TOMP), which is why the figures label it
`TAFS (rho = 0.3)`.

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. Ranges below run over the six cells of both noise
scenarios and the three linkages unless they name a scenario or linkage, and "six-cell mean" is their mean.

---

## Setup — the DA-TRex+BT selector

The selector deflates each variable's ordinary relative occurrence $\Phi_{T,L}(j)$ by the penalty
$\Psi_{T,L}^{\mathrm{BT}}(j) \in [1/2, 1]$ built from its most similar competitor within its
variable group,

```math
\Phi^{\mathrm{BT}}_{T,L}(j) := \Psi^{\mathrm{BT}}_{T,L}(j) \cdot \Phi_{T,L}(j),
```

where the **BT group design** obtains the groups $\mathrm{Gr}(j)$ from a **binary tree**. Variables
are clustered by HAC on the dissimilarity $1 - |\mathrm{corr}(\boldsymbol x_j, \boldsymbol x_{j'})|$ and the
dendrogram cut defines disjoint groups (see the
[Demo 02](../demo_trex_da_02_mc_sim_ar1_blocks_plus_white/README.md)
for the full penalty formula). The **linkage method** sets the between-cluster distance during agglomeration.
**Single** ($\min$) is prone to chaining, **Complete** ($\max$) builds compact clusters, and **Average** uses the mean,
the unweighted pair group method with arithmetic mean (UPGMA). Because heavy-tailed data make the sample correlations
that drive HAC noisier, every sweep is run once per linkage and Part 6 probes linkage directly.

Each MC trial builds the selector with `trex_da_selector()`, here for TOMP at Average linkage:

```r
library(TRexSelector)

ctrl <- trex_da_control(
  tFDR = 0.2, da_method = "BT", hc_linkage = "Average",
  solver_type = "TOMP", K = 20L, max_dummy_multiplier = 10, use_max_T_stop = TRUE,
  lloop_strategy = "STANDARD", tloop_stagnation_stop = TRUE,
  tloop_max_stagnant_steps = 7, rho_afs = 0, exch_tie_alpha = 0.25,
  seed = -1L, verbose = FALSE
)
sel <- trex_da_selector(X, y, ctrl)
sel$select()
fdp <- metric_fdp(sel$selected_indices, true_support)
tpp <- metric_tpp(sel$selected_indices, true_support)
```

`default_solvers("+BT")` in [`../da_sim_common.R`](../da_sim_common.R) sets the per-solver fields. TLARS runs
without the stagnation stop and with `exch_tie_alpha = 0`, TAFS and TOMP run with the stop and
`exch_tie_alpha = 0.25`, and TLARS_STAG is TLARS with the stop on. The selector seed `-1L` draws the dummies from
hardware entropy in every trial.

## Setup — data generating process (`dgp_block_toeplitz_hvt_snr`)

The design consists of $M$ statistically independent blocks of size $Q$ and nothing else. Each block follows the
first-order autoregressive (AR) model AR(1). As in Demo 03 there is no white-noise padding, so *every* column belongs
to a correlated block and $p = M \cdot Q$. The within-block correlation follows the $Q \times Q$ Toeplitz matrix

```math
\left[\boldsymbol{\Sigma}_{m}(\rho)\right]_{j,k} = \rho^{|j-k|},
\qquad m = 1, \ldots, M,
```

giving the block-diagonal scale matrix

```math
\boldsymbol{\Sigma} =
\begin{bmatrix}
\boldsymbol{\Sigma}_1(\rho) & & \\
& \ddots & \\
& & \boldsymbol{\Sigma}_M(\rho)
\end{bmatrix} \in \mathbb{R}^{p \times p},
\qquad p = M \cdot Q.
```

**Heavy-tailed predictors.** Each block is drawn as a **multivariate $\text{Student-}t$** with $\nu$ degrees
of freedom and scale matrix $\boldsymbol\Sigma_m$, via the Gaussian scale-mixture

```math
\boldsymbol{X}_i^{(m)} = \sqrt{\tfrac{\nu}{u_{i,m}}}\; \boldsymbol{L}_m \boldsymbol{z}, \qquad
\boldsymbol{z} \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{I}_Q),\;\;
u_{i,m} \sim \chi^2_{\nu},
```

where $\boldsymbol L_m$ is the Cholesky factor of $\boldsymbol\Sigma_m$ and the mixing variable
$u_{i,m}$ is drawn independently per row $i$ and block $m$, so extreme events are block-local. The R generator builds
$\boldsymbol L_m \boldsymbol z$ with the AR(1) column recursion of Demo 03, which has the same law. The correlation
structure $\rho^{|j-k|}$ is preserved. The marginals are $t(\nu)$ (finite variance $\tfrac{\nu}{\nu-2}$ for $\nu=3$),
so the tails are much heavier than Gaussian.

![Design-matrix correlation — heavy-tailed block Toeplitz](../dgp_corr_plots/da_block_toeplitz_hvt.png)

Empirical Pearson correlation of an exemplary design drawn from this DGP (illustrative instance:
$n=300$, $p=1{,}000$, 5 blocks of 200, $\rho=0.8$, $\nu=3$), in **natural variable order with no
hierarchical clustering**. Several of the five blocks show up as *noisy* squares. The within-block Toeplitz
decay concentrates near the diagonal. The heavy tails make the off-diagonal sample correlations themselves
erratic, and the HAC clustering behind the BT groups has to work with exactly these correlations.
Regenerate the per-DGP figures with [`../generate_corr_plots.sh`](../generate_corr_plots.sh) (shared plotter
[`../../../corr_plt_utils.R`](../../../corr_plt_utils.R)).

**Support (`OnePerBlock`).** Exactly one representative per AR(1) block, the block's first column
(`make_support_one_per_block()`),

```math
\mathcal{S} = \{s_1, \ldots, s_M\}, \qquad s_m = (m-1)Q + 1,
```

so $s = M$ and every block carries a signal.

**Linear model, noise scenarios, and SNR control.** Each trial draws $y = X\beta + \varepsilon$ with
active amplitude $\beta_{s_m} = 1.0$ and SNR-calibrated noise variance
$\sigma^2 = \widehat{\mathrm{Var}}(X\beta)/\mathrm{SNR}$. The two scenarios differ only in the noise
law:

- **s1_Gauss:** $\varepsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)$,
- **s2_Heavy:** $\varepsilon_i \propto t(\nu)$, variance-matched to $\sigma^2$ (scaled by
  $\sqrt{\sigma^2 (\nu-2)/\nu}$).

Note that the **predictors are heavy-tailed in *both* scenarios**. The s1/s2 switch isolates the
additional effect of heavy-tailed *noise* on top of an already heavy-tailed design.

**Base parameters** (each sweep varies one dimension, ceteris paribus): $M=5$, $Q=5$ ($p=25$,
$s=5$), $\rho=0.8$, $\nu=3$, $\mathrm{SNR}=2.0$, seed $2026$.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks/demo_trex_da_04_mc_sim_ht_blocks.R

Rscript "$demo"      # full run, TREX_NUM_WORKERS workers (default 8)
Rscript "$demo" 8    # 8 worker cores
```

- The six parts are toggled by the `RUN_PART_*` flags at the top of the script (all `TRUE`), and every non-linkage
  part loops scenario × linkage. Reduce `NUM_MC` to preview.
- MC trials run in parallel on a parallel socket (PSOCK) cluster of spawned R worker processes
  ([`../../../mc_runtime.R`](../../../mc_runtime.R)). The worker count is the first command-line argument, else
  `TREX_NUM_WORKERS`, else 8, and `0` uses every core.
- Every finished grid cell is appended to a cache in `simulation_results/cache/`, so a stopped run resumes where it
  left off, and a completed run removes the cache.
- The script also sources [`../trex_da_dgps.R`](../trex_da_dgps.R), [`../da_sim_common.R`](../da_sim_common.R), and
  [`../../../support_generators.R`](../../../support_generators.R).

The reduced run with 25 MC trials (5 sweeps × 2 scenarios × 3 linkages plus the linkage sweep, 8 workers) took
about 7 minutes.

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh), which drives the suite's ggplot2 plotting module
[`../trex_da_plt_utils.R`](../trex_da_plt_utils.R) through `Rscript` (set `RSCRIPT` to use another R installation).

---

## Output Files

Data tables are written to `simulation_results/data/` (64 files, the largest output set of any demo
here, 32 scenario stems with one `.txt`+`.csv` pair each). Five sweeps
(`snr`, `rho`, `Q`, `M`, `tFDR`) × 2 noise scenarios × 3 linkages give 30 stems following the pattern
`da_trex_mc_da_ht_blocks_{snr|rho|Q|M|tFDR}_{s1_Gauss|s2_Heavy}_{Single|Complete|Average}.{txt,csv}`, plus
the dedicated linkage sweep's 2 stems
`da_trex_mc_da_ht_blocks_linkage_{s1_Gauss|s2_Heavy}.{txt,csv}` (which omit the trailing linkage suffix
since linkage itself is the swept variable).

Figures go to `simulation_results/plots/` as Portable Network Graphics (PNG) and Portable Document Format (PDF) files
(the R port renders no interactive `.html` page). Each CSV gets an overview of the FDR and the TPR
(TPR), each (sweep × scenario) gets a linkage-comparison grid, and each sweep gets one **Gaussian-vs-heavy scenario
grid** at Average linkage, embedded below. The scenario grid is the figure for this demo's core question, namely how
much heavy tails cost in FDR control and power. The numbers quoted in Parts 1 to 5 are read at Average linkage unless
stated otherwise.

---

## Part 1 — SNR sweep ($\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$)

- **TOMP is the clear winner from $\mathrm{SNR}=1$ on**. Its FDR falls to $0.000\text{–}0.039$ at
  $\mathrm{SNR}=2\text{–}5$ while its TPR climbs to $0.90\text{–}0.99$. At Average linkage TAFS peaks at
  $\mathrm{SNR}=2$ (TPR $0.768$ / $0.784$ under Gaussian / heavy noise, FDR $0.086$ / $0.077$) and then *declines*
  toward $\mathrm{SNR}=5$ ($0.704$ / $0.656$), the same non-monotonicity as in Demo 03.
- **TLARS and TLARS_STAG carry the highest FDR from $\mathrm{SNR}=0.2$ on and come closest to the
  $\mathrm{tFDR}=0.2$ target at $\mathrm{SNR}=0.5$** (six-cell means $0.197$ and $0.206$, at Average linkage TLARS
  $0.241$ / $0.193$ and TLARS_STAG $0.281$ / $0.253$), and they stay at $0.10\text{–}0.17$ (six-cell means) for
  higher SNR. Nine cells of the sweep end above the target, none by more than two standard errors. Their power is
  the lowest from $\mathrm{SNR}=0.5$ to $2$, and at $\mathrm{SNR}=5$ TAFS falls below them (Average linkage
  $0.66\text{–}0.70$ against $0.73\text{–}0.77$).
- **The two noise laws track each other closely** (mean absolute gap $0.04$ in TPR and FDR, single cells up to
  $0.15$ apart at 25 trials), without a systematic shift in either direction.

![SNR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_snr_scenario_grid.png)

---

## Part 2 — $\rho$ sweep ($\rho \in \lbrace0.0, 0.1, \ldots, 0.9\rbrace$)

- **FDR rises with $\rho$ and at $\rho = 0.9$ TLARS does not keep the FDR at the target under any linkage**
  ($0.255$ under Gaussian and $0.202$ under heavy noise at Average linkage, $0.278$ / $0.209$ under Complete and
  $0.265$ / $0.237$ under Single linkage, TLARS_STAG $0.298$ / $0.219$ at Average linkage), although no cell lies
  more than two standard errors above it. TAFS stays below it ($0.165$ / $0.136$) and **TOMP lower still**
  ($0.101$ / $0.090$). The block shadows of the signal variables get harder to deflate as the within-block
  correlation grows.
- TPR peaks at $\rho = 0.5\text{–}0.7$ and falls at $\rho=0.9$, where at Average linkage TOMP keeps $0.74$ / $0.62$
  (peak $0.98$ / $0.96$), TAFS $0.65$ / $0.58$ (peak $0.96$ / $0.86$), and TLARS $0.58$ / $0.62$ (peak $0.90$ /
  $0.86$). TLARS and TLARS_STAG have the lowest TPR from $\rho = 0.4$ on. At $\rho \le 0.2$ Single linkage costs
  power (four-solver mean TPR $0.49\text{–}0.61$ against $0.76\text{–}0.94$ for Complete/Average), as in Demo 03.
- Again the two noise scenarios track each other closely (mean absolute change $0.048$ in TPR and $0.022$ in FDR).

![rho sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_rho_scenario_grid.png)

---

## Part 3 — Block-size $Q$ sweep ($Q \in \lbrace5, 10, \ldots, 50\rbrace$, $p = 5Q$ grows to $250 > n$)

- Performance is **remarkably flat across the whole sweep**, even as the design crosses well into the
  high-dimensional regime ($p = 250 > n = 150$ at $Q=50$). TOMP holds a six-cell mean TPR of $0.80\text{–}0.89$
  with FDR $\leq 0.064$, and TAFS reaches $0.67\text{–}0.80$ TPR at FDR $0.062\text{–}0.093$.
- **TLARS and TLARS_STAG are the FDR-loosest solvers at every $Q$** (six-cell means $0.10\text{–}0.19$, under the
  $0.2$ target, single cells up to $0.246$) with TPR $0.59\text{–}0.73$. That is looser than the fully Gaussian
  Demo 03, whose $Q$-sweep TLARS FDR (mean over its linkages) stays at $0.06\text{–}0.11$, but Demo 03 runs at
  $\rho = 0.7$ against $\rho = 0.8$ here (see the Interpretation).
- Single linkage trails Complete/Average by up to $0.31$ TPR from $Q = 10$ on (its TOMP $0.66\text{–}0.89$), as in
  Demo 03.

![Q sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_Q_scenario_grid.png)

---

## Part 4 — Number-of-blocks $M$ sweep ($M \in \lbrace1, 3, 5, 10, 15, 20, 30\rbrace$, $s = M$, $p = 5M$)

- This is the stress dimension. Here $s = M$ grows while $n=150$ and the amplitude stay fixed. **TPR collapses for
  $M \gtrsim 15\text{–}20$** ($0.26\text{–}0.41$ at $M=15$, $0.10\text{–}0.20$ at $M=20$, at most $0.080$ at
  $M=30$, where $p = n$). TLARS and TLARS_STAG run above the target in every cell at $M = 15$
  ($0.21\text{–}0.30$) and $M = 30$ ($0.21\text{–}0.29$), and at $M = 20$ in five of the six Gaussian-noise cells
  (up to $0.29$, while the heavy-noise cells stay at $0.07\text{–}0.15$). Only one TLARS cell lies more than two
  standard errors above it ($M = 15$, Gaussian noise, Complete linkage). TAFS and TOMP stay below it in most cells at
  $M = 15\text{–}20$ (above it in 3 and 4 of 12, up to $0.29$ and $0.24$).
- The $M=1$ corner is degenerate ($p=5$, a single active variable). TAFS almost never selects the active variable
  (TPR $0.00\text{–}0.04$, FDR $0.00\text{–}0.04$ over all linkages), while TOMP finds it in $16\text{–}20\,\%$ of
  the runs and TLARS in $16\text{–}24\,\%$.
- The best cell is $M = 5$, where TOMP holds $0.93\text{–}0.98$ TPR at FDR $0.01\text{–}0.02$. Its TPR drops on
  both sides ($0.79\text{–}0.87$ at $M = 3$, $0.72\text{–}0.83$ at $M = 10$).

![M sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_M_scenario_grid.png)

---

## Part 5 — Target-FDR sweep ($\mathrm{tFDR} \in \lbrace0.05, 0.10, \ldots, 0.50\rbrace$)

Unique to Demos 04–05, this part sweeps the *target* FDR to check calibration of the realized FDR.

- **Realized FDR increases with the target**, as it should, although not strictly at 25 trials, and from
  $\mathrm{tFDR}=0.2$ on every solver runs *below* the identity line under every linkage. Only TLARS and TLARS_STAG
  overshoot the strictest target (six-cell means $0.074$ and $0.070$ at $\mathrm{tFDR}=0.05$, single cells up to
  $0.10$, none by more than two standard errors) and sit at the target for $\mathrm{tFDR}=0.15$ ($0.153$ and
  $0.148$, above it in four of the six cells each), so they cannot deliver very low FDR. TAFS stays near the
  strictest target (six-cell mean $0.037$, single cells up to $0.058$).
  **TLARS is the least conservative** ($0.07\text{–}0.16$ at $\mathrm{tFDR}=0.2$, $0.19\text{–}0.23$
  at $\mathrm{tFDR}=0.5$), **TAFS** sits in between ($0.04\text{–}0.13$ at $\mathrm{tFDR}=0.2$,
  $0.08\text{–}0.19$ at $0.5$), and **TOMP is markedly conservative** ($0.02\text{–}0.06$ at $\mathrm{tFDR}=0.2$,
  still only $0.02\text{–}0.08$ at $\mathrm{tFDR}=0.5$).
- Power rises with the target and levels off from $\mathrm{tFDR} \approx 0.30\text{–}0.35$ (the six-cell mean of
  TLARS drops back from $0.79$ to $0.70$ at $\mathrm{tFDR}=0.5$), and TOMP stays high throughout
  ($0.71\text{–}0.98$, at least $0.74$ from $\mathrm{tFDR}=0.1$ on).

![tFDR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_tFDR_scenario_grid.png)

---

## Part 6 — HAC linkage sweep (Single / Complete / Average, base parameters)

At the well-correlated base point ($\rho=0.8$) **linkage choice matters little for TOMP** (FDR $0.008\text{–}0.026$,
TPR $0.86\text{–}0.98$ under both noise scenarios). TAFS lands at FDR $0.051\text{–}0.083$ / TPR $0.712\text{–}0.848$,
TLARS at FDR $0.085\text{–}0.223$ / TPR $0.59\text{–}0.76$, and TLARS_STAG at FDR $0.101\text{–}0.230$ / TPR
$0.61\text{–}0.77$. Single linkage gives TLARS the lowest TPR ($0.696$ / $0.592$), while Average linkage gives it the
highest FDR ($0.223$ / $0.211$). Linkage differences open up mainly at *low* $\rho$ and *large* $Q$, in this demo as
in Demo 03, where Single trails by $0.20\text{–}0.31$ TPR at $\rho \le 0.2$ and by up to $0.31$ at large $Q$.

![linkage sweep, heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_linkage_s2_Heavy_fdr_tpr.png)

---

## TLARS_STAG

TLARS_STAG (TLARS with the T-loop stagnation stop) matches TLARS within MC noise in every sweep. Averaged over a
sweep's cells, TPR changes by at most $0.013$ and FDR by at most $0.009$, while single cells move by up to $0.11$
TPR. The two also agree at the loosest targets of the tFDR sweep. At $\mathrm{tFDR} = 0.4\text{–}0.5$ under Complete
and Average linkage TLARS_STAG differs from TLARS by at most $0.039$ in FDR and $0.024$ in TPR. Its mean T-loop length
is at most $7.6$ steps, while TLARS runs to a median of $21$ and up to $37$ steps. It never exceeds the target by more
than two standard errors, and TLARS does so in one cell ($M = 15$). TAFS and TOMP never exceed it by that margin.
The figures draw TLARS_STAG dashed in the TLARS colour.

---

## Interpretation

- **The noise law matters little.** Since $X$ is $t(3)$ in both scenarios, adding a variance-matched $t(3)$ noise on
  top changes the results only slightly. Per sweep the mean absolute change is $0.04\text{–}0.06$ in TPR and
  $0.02\text{–}0.05$ in FDR, the size of the MC noise of 25 trials, without a systematic shift.
- **Heavy-tailed predictors cost power more than FDR control.** The $\rho$ sweeps of Demo 03 and of this demo share
  $n$, $p$, $M$, $Q$, $s$, SNR, tFDR, the support placement, the seeds and the solver pool, and differ only in the
  $t(3)$ mixing of $X$ (plus the $t(3)$ noise of the heavy-noise scenario). From $\rho = 0.4$ on the TPR here is
  lower than in Demo 03 in $45$ of the $48$ cells (Average linkage, every solver and both noise laws, by $0.08$ on
  average and up to $0.21$), while at $\rho \le 0.2$ it ranges from $0.03$ lower to $0.14$ higher. TLARS's FDR is
  on either side of Demo 03 at $\rho = 0.8$ ($0.148$ with Gaussian and $0.225$ with heavy noise against $0.171$) and
  higher at $\rho = 0.9$ ($0.255$ / $0.202$ against $0.152$), while over the whole grid it is about equal
  ($0.082$ / $0.080$ against $0.076$). The C++ and Python runs point the same way, less clearly (TPR lower in $30$
  and $31$ of the $48$ cells). The looser TLARS FDR on this demo's $Q$ sweep ($0.10\text{–}0.19$ against
  $0.06\text{–}0.11$ in Demo 03) is consistent with the higher base correlation, $\rho = 0.8$ against $0.7$ (Demo 03
  gives $0.171$ at $\rho = 0.8$, inside this range), while its mild further rise at large $Q$ ($0.138$ / $0.151$ at
  $Q \le 25$ against $0.166$ / $0.164$ at $Q \ge 30$) has no Gaussian counterpart in the data.
- **Solver ranking is consistent** with the other block demos. **TOMP is the most robust**, with the highest TPR
  *and* the lowest FDR in $200$ of the $270$ grid cells (the exceptions lie mostly at $\mathrm{SNR} \le 1$,
  $\rho \le 0.3$, $M = 1$ and $M \ge 15$). TAFS sits in between with its high-SNR power decline, and **TLARS is the
  most FDR-fragile**. It ends above the target at $\rho = 0.9$, at $M = 15\text{–}30$ and at
  $\mathrm{tFDR} = 0.05\text{–}0.15$, and it is the least conservative on the tFDR sweep. TLARS_STAG behaves like
  TLARS throughout.
- The failure modes are *safe*. Where the problem becomes too hard ($M \to 30$, $p \to n$), power
  collapses toward zero (TPR at most $0.080$ at $M = 30$) while FDR stays at $0.12\text{–}0.29$ instead of
  exploding.
- **Linkage** is a minor knob for TOMP at this correlation level, while Single linkage costs TLARS and TLARS_STAG up
  to $0.10\text{–}0.12$ TPR at the base point and much more at low $\rho$ and large $Q$. Complete or Average remain
  the safe defaults.

---

## References

- Machkour, J., Muma, M., & Palomar, D. P., "The Terminating-Random Experiments Selector: Fast
  High-Dimensional Variable Selection with False Discovery Rate Control," 2024.
