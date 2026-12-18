# Demo 03: DA-TRex+BT (Binary-Tree Dependency-Aware T-Rex) on Block-Diagonal AR(1) Data

Monte Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
the binary tree (BT) group design, **DA-TRex+BT** (`da_method = "BT"`). The design is a clean block-diagonal design of
first-order autoregressive (AR(1)) blocks without white-noise padding. The demo sweeps the signal-to-noise ratio
(SNR), $\rho$, the block size $Q$ and the number of blocks $M$, each across the three hierarchical agglomerative
clustering (HAC) linkage methods (Single / Complete / Average).

Common setup:

- $n=150$, amplitude $1.0$,
- target false discovery rate (FDR) $\mathrm{tFDR}=0.2$, $K=20$ random experiments, $\mathrm{MC}=200$ per grid point,
- solvers TLARS / TAFS / TOMP, plus TLARS_STAG (TLARS with the T-loop stagnation stop on, window 7, see the
  [C++ suite README](../../../../../cpp/trex_selector_methods/ad/trex_da/README.md)).

R port of the C++ demo
[cpp/trex_selector_methods/ad/trex_da/demo_trex_da_03_mc_sim_ar1_blocks](../../../../../cpp/trex_selector_methods/ad/trex_da/demo_trex_da_03_mc_sim_ar1_blocks/README.md)
with the same data-generating process (DGP), control parameters, sweep axes, console summaries, and result-file
naming. Indices are 1-based (R convention). The numbers below are this R run's own results. R draws its own random
numbers, so they differ from the C++ and Python runs within MC noise, not exactly. A cell-by-cell comparison
with the C++ run, with $z$ the difference divided by the combined MC standard error of the two 25-trial
means, finds $4$ cells with $|z| > 3$ among the 816 cells of this demo (FDR and true positive rate (TPR) of every
solver at every grid point), close to the rate that noise alone produces. All four are TLARS and TLARS_STAG at
$M = 1$, where the linkages share the data. The mean gap $|R - C|$ is $0.037$.

The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for TAFS/TOMP, `0` for
TLARS/TLARS_STAG), which the [C++ suite README](../../../../../cpp/trex_selector_methods/ad/trex_da/README.md#da-trex-specific-concepts)
explains. TAFS additionally runs with its adaptive forward stepwise (AFS) shrinkage parameter `rho_afs = 0.3`
(`0` for TLARS/TLARS_STAG/TOMP), which is why the figures label it `TAFS (rho = 0.3)`.

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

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
the unweighted pair group method with arithmetic mean (UPGMA). Every sweep below runs once per linkage to probe its
influence.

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

## Setup — data generating process (`dgp_ar1_block_snr`)

The design consists of $M$ statistically independent AR(1) blocks of size $Q$ and nothing else.
Unlike Demo 02 there is no white-noise padding, so *every* column belongs to a correlated block and
$p = M \cdot Q$. The within-block correlation follows the $Q \times Q$ Toeplitz matrix

```math
\left[\boldsymbol{\Sigma}_{m}(\rho)\right]_{j,k} = \rho^{|j-k|},
\qquad m = 1, \ldots, M,
```

generated per block via the recursion $z_{j} = \rho\, z_{j-1} + \sqrt{1-\rho^{2}}\,\varepsilon_{j}$
with $z_1, \varepsilon_j \sim \mathcal{N}(0,1)$, giving the block-diagonal covariance

```math
\boldsymbol{\Sigma} =
\begin{bmatrix}
\boldsymbol{\Sigma}_1(\rho) & & \\
& \ddots & \\
& & \boldsymbol{\Sigma}_M(\rho)
\end{bmatrix} \in \mathbb{R}^{p \times p},
\qquad p = M \cdot Q.
```

At the base point the problem is *low-dimensional* ($p = 25 \ll n = 150$). The $Q$ sweep pushes it
past $p > n$ ($p = 250$ at $Q = 50$), and the $M$ sweep reaches $p = n = 150$ at $M = 30$.

The block core is exactly the one shown in **Demo 02**'s design-correlation heatmap
([`../dgp_corr_plots/da_ar1_block_white.png`](../dgp_corr_plots/da_ar1_block_white.png)), minus the
white padding that follows it. The `da_ar1_block` figure in
[`../dgp_corr_plots/`](../dgp_corr_plots/) renders the same generator at an illustrative
$p = 1{,}000$ with 5 blocks of 200, where the within-block $\rho^{|j-k|}$ decay makes the blocks all but
invisible. The $\text{small-}Q$ view of Demo 02 is the more informative picture for this demo's base point.

**Support (`OnePerBlock`).** Exactly one representative per AR(1) block, the block's first column
(`make_support_one_per_block()`),

```math
\mathcal{S} = \{s_1, \ldots, s_M\}, \qquad s_m = (m-1)Q + 1,
```

so $s = M$ and every block carries a signal.

**Linear model and SNR control.** Each trial draws $y = X\beta + \varepsilon$ with active amplitude
$\beta_{s_m} = 1.0$, $\varepsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)$, and
$\sigma^2 = \widehat{\mathrm{Var}}(X\beta)/\mathrm{SNR}$.

**Base parameters** (each sweep varies one dimension, ceteris paribus): $M=5$, $Q=5$ ($p=25$,
$s=5$), $\rho=0.7$, $\mathrm{SNR}=2.0$, seed $2026$.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_da/demo_trex_da_03_mc_sim_ar1_blocks/demo_trex_da_03_mc_sim_ar1_blocks.R

Rscript "$demo"      # full run, TREX_NUM_WORKERS workers (default 8)
Rscript "$demo" 8    # 8 worker cores
```

- The four parts are toggled by the `RUN_PART_*` flags at the top of the script (all `TRUE`). Reduce `NUM_MC` to
  preview.
- MC trials run in parallel on a parallel socket (PSOCK) cluster of spawned R worker processes
  ([`../../../mc_runtime.R`](../../../mc_runtime.R)). The worker count is the first command-line argument, else
  `TREX_NUM_WORKERS`, else 8, and `0` uses every core.
- Every finished grid cell is appended to a cache in `simulation_results/cache/`, so a stopped run resumes where it
  left off, and a completed run removes the cache.
- The script also sources [`../trex_da_dgps.R`](../trex_da_dgps.R), [`../da_sim_common.R`](../da_sim_common.R), and
  [`../../../support_generators.R`](../../../support_generators.R).

The reduced run with 25 MC trials (8 workers) took about 3 minutes.

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh), which drives the suite's ggplot2 plotting module
[`../trex_da_plt_utils.R`](../trex_da_plt_utils.R) through `Rscript` (set `RSCRIPT` to use another R installation).

---

## Output Files

Data tables are written to `simulation_results/data/` (24 files = 12 scenario stems, one
`.txt`+`.csv` pair each):

- `da_trex_mc_da_ar1_blocks_snr_{Single,Complete,Average}.txt` / `.csv`
- `da_trex_mc_da_ar1_blocks_rho_{Single,Complete,Average}.txt` / `.csv`
- `da_trex_mc_da_ar1_blocks_Q_{Single,Complete,Average}.txt` / `.csv`
- `da_trex_mc_da_ar1_blocks_M_{Single,Complete,Average}.txt` / `.csv`

Figures go to `simulation_results/plots/`. Each sweep × linkage gets one overview of the FDR and the TPR as
Portable Network Graphics (PNG) and Portable Document Format (PDF) files (the R port renders no
interactive `.html` page), and each sweep gets one linkage-comparison grid with Single/Complete/Average columns. The
four grids are embedded below.

---

## Part 1 — SNR sweep ($\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$)

- **FDR stays under the $\mathrm{tFDR}=0.2$ target at every SNR** (worst cell $0.153$, TLARS_STAG at
  $\mathrm{SNR}=0.2$ under Complete linkage). It runs above the white-noise-diluted Demo 02 in $80$ of the $84$
  shared cells. Demo 02 stays at or below $0.060$ over its SNR sweep, at its stricter target of $0.1$ and twice the
  sample size, so the gap reflects the target and $n$ as well as the null structure. There most null variables are
  independent white-noise columns, while here every null variable shares a correlated block with a signal variable.
- TOMP has the highest TPR from $\mathrm{SNR}=1$ on ($0.93\text{–}1.00$ from $\mathrm{SNR}=2$), while TLARS and
  TLARS_STAG reach $0.77\text{–}0.92$ at $\mathrm{SNR}=2\text{–}5$. TAFS peaks at $\mathrm{SNR}=1\text{–}2$
  ($0.86\text{–}0.90$) and then *declines* to $0.77\text{–}0.81$ at $\mathrm{SNR}=5$.
- Linkage matters from $\mathrm{SNR}=0.5$ on. Single linkage trails Complete and Average by up to $0.19$ TPR at
  $\mathrm{SNR}=0.5\text{–}0.6$ and in return runs at a lower FDR, most visibly for TLARS and TLARS_STAG (TLARS
  $0.010\text{–}0.110$ against $0.063\text{–}0.148$ from $\mathrm{SNR}=0.5$ on).

![SNR sweep across HAC linkage](simulation_results/plots/da_trex_mc_da_ar1_blocks_snr_linkage_grid.png)

---

## Part 2 — $\rho$ sweep ($\rho \in \lbrace0.0, 0.1, \ldots, 0.9\rbrace$)

- **FDR stays at or below $0.08$ up to $\rho=0.5$ and climbs from $\rho=0.6$ on, but in this run no solver crosses
  the target.** TLARS peaks at $\rho=0.8$ ($0.154\text{–}0.171$ over the linkages) and ends at
  $0.093\text{–}0.157$ at $\rho=0.9$, and TLARS_STAG peaks at $0.181$ ($\rho=0.8$, Complete linkage). TAFS stays
  at or below $0.118$ and TOMP at or below $0.063$. The block shadows of the signal variables get harder to deflate
  as the within-block correlation grows.
- **Single linkage loses power at low $\rho$**. Its four-solver mean TPR is $0.33\text{–}0.39$ at $\rho \leq 0.1$
  against $0.72\text{–}0.81$ for Complete/Average. The gap narrows to at most $0.07$ at $\rho = 0.4\text{–}0.5$,
  and Single falls behind again at high $\rho$, most for TLARS and TLARS_STAG (TLARS $0.58\text{–}0.59$ against
  $0.70\text{–}0.74$ at $\rho \geq 0.8$).
- TPR peaks $\text{mid-}\rho$ and falls toward $\rho=0.9$. TOMP peaks at $1.00$ ($\rho = 0.6$) and ends at
  $0.71\text{–}0.74$, TAFS peaks at $0.94$ ($\rho = 0.4\text{–}0.7$) and ends at $0.62\text{–}0.74$, and TLARS and
  TLARS_STAG peak at $0.94$ ($\rho = 0.4\text{–}0.5$) and end at $0.59\text{–}0.74$.

![rho sweep across HAC linkage](simulation_results/plots/da_trex_mc_da_ar1_blocks_rho_linkage_grid.png)

---

## Part 3 — Block-size $Q$ sweep ($Q \in \lbrace5, 10, \ldots, 50\rbrace$, $p = 5Q$ grows to $250 > n$)

- The FDR stays well below the target over the whole sweep (max $0.151$, TLARS under Average linkage at
  $Q=35$) even as the design crosses into the high-dimensional regime ($p = 250 > n = 150$ at $Q=50$).
- Complete/Average linkage handle growing blocks well (TOMP $0.94\text{–}0.99$, TAFS $0.85\text{–}0.98$, TLARS and
  TLARS_STAG $0.74\text{–}0.94$ throughout), while **Single linkage loses power once blocks grow**. From $Q = 10$ on
  it trails them by $0.03\text{–}0.13$ TPR in the four-solver mean (TOMP $0.80\text{–}0.95$, TAFS
  $0.71\text{–}0.86$, TLARS and TLARS_STAG $0.62\text{–}0.86$). Demo 02's $Q$ sweep shows the same fragility, where
  Single trails by up to $0.265$ in the four-solver mean ($Q = 35$).

![Q sweep across HAC linkage](simulation_results/plots/da_trex_mc_da_ar1_blocks_Q_linkage_grid.png)

---

## Part 4 — Number-of-blocks $M$ sweep ($M \in \lbrace1, 3, 5, 10, 15, 20, 30\rbrace$, $s = M$, $p = 5M$)

- This is the stress dimension. Here $s = M$ grows while $n = 150$ and the amplitude stay fixed. **TPR falls from
  $M = 10$ on and collapses for $M \gtrsim 20$** ($0.37\text{–}0.50$ at $M=15$, $0.12\text{–}0.26$ at $M=20$, at
  most $0.06$ at $M=30$, where $p = n$), while FDR stays below target throughout (max $0.161$, TLARS at
  $M=20$ under Complete linkage and TLARS_STAG at $M=30$ under Single linkage). The selector fails *safe*.
- The $M=1$ corner is degenerate ($p=5$, one active variable), so all solvers are weak (TPR $\leq 0.12$). TAFS never
  selects the active variable (TPR $0$), so its FDR of $0.040\text{–}0.080$ is the share of runs in which it selects
  a null variable. TOMP never selects a null variable there (FDR $0$).
- The best region is $M = 5\text{–}10$, where TOMP holds $0.78\text{–}0.97$ TPR at FDR $0.02\text{–}0.05$ and TAFS
  $0.82\text{–}0.92$ TPR.

![M sweep across HAC linkage](simulation_results/plots/da_trex_mc_da_ar1_blocks_M_linkage_grid.png)

---

## TLARS_STAG

TLARS_STAG (TLARS with the T-loop stagnation stop) matches TLARS within MC noise in every sweep. Over all $102$ grid
cells its mean FDR and TPR changes stay below $0.004$, and a single cell loses at most $0.072$ TPR ($Q = 40$, Average
linkage). Its largest FDR increase, $0.115$ at $M = 30$ under Single linkage, stays below target. Its mean T-loop
length stays at or below $7.4$ steps in every cell, where TLARS runs to a median of $19$ and up to $36$ steps. It
also follows the TLARS rise of the FDR at high $\rho$, so that rise does not come from the long T-loop. The figures draw
TLARS_STAG dashed in the TLARS colour.

---

## Interpretation

- Read this demo against **Demo 02**, which adds $975$ white-noise columns (at its base point) to the same block
  AR(1) core and runs at $n=300$ with the stricter target $\mathrm{tFDR}=0.1$. Here the realized FDR is higher in
  $366$ of the $408$ cells the two demos share, and the TPR is lower in $315$ of them, with TAFS on the $Q$ sweep as
  the main exception. The pure block design at half the sample size is the harder problem, although the two demos
  differ in more than the white padding.
- The linkage story is consistent across both demos. Here Complete and Average agree within $0.12$ TPR and $0.05$
  FDR in every cell, while Single linkage has a lower TPR than their mean in $120$ of the $136$ solver × grid-point
  comparisons. At the base point it costs TLARS and TLARS_STAG up to $0.10\text{–}0.12$ TPR and TAFS and TOMP at
  most $0.05$, and the cost grows to $0.19$ at $\mathrm{SNR}=0.5$, $0.17$ on the $Q$ sweep and $0.44$ at low
  $\rho$. Complete or Average are the safer defaults.
- On block designs **TOMP is the most robust solver**. It has the highest TPR *and* the lowest FDR in $66$
  of the $102$ grid cells, the exceptions lying mostly at low SNR ($\leq 0.6$), weak to moderate correlation
  ($\rho \leq 0.4$), and $M \geq 10$. TAFS sits in between with its high-SNR power decline, and TLARS is the most
  FDR-fragile at strong within-block correlation, with or without the stagnation stop.
