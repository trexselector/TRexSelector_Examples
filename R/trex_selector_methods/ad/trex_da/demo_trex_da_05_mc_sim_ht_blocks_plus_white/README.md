# Demo 05: DA-TRex+BT (Binary-Tree Dependency-Aware T-Rex) on Heavy-Tailed Block + White-Noise Data

Monte Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
the binary tree (BT) group design, **DA-TRex+BT** (`da_method = "BT"`). The "combined effects" design embeds
heavy-tailed (multivariate $t_{\nu}$) first-order autoregressive (AR(1)) Toeplitz blocks in a larger design, padded
with independent and identically distributed (i.i.d.) $\text{Student-}t$ white-noise columns. It merges Demo 02's
white-noise dilution with Demo 04's heavy-tailed robustness study.

The demo sweeps the signal-to-noise ratio (SNR), $\rho$, the block size $Q$, the number of blocks $M$ and the target
false discovery rate (FDR), $\mathrm{tFDR}$. Each sweep runs across two noise scenarios (Gaussian vs. heavy-tailed
response noise) and the three hierarchical agglomerative clustering (HAC) linkage methods.

Common setup:

- $n=150$, $p_{\text{total}}=500$, amplitude $1.0$, $\nu=3$,
- $\mathrm{tFDR}=0.2$ (except in the target FDR (tFDR) sweep), $K=20$ random experiments, $\mathrm{MC}=200$ per grid
  point,
- solvers TLARS / TAFS / TOMP plus TLARS_STAG (TLARS with the T-loop stagnation stop on, window 7, see the
  [C++ suite README](../../../../../cpp/trex_selector_methods/ad/trex_da/README.md)).

R port of the C++ demo
[cpp/trex_selector_methods/ad/trex_da/demo_trex_da_05_mc_sim_ht_blocks_plus_white](../../../../../cpp/trex_selector_methods/ad/trex_da/demo_trex_da_05_mc_sim_ht_blocks_plus_white/README.md)
with the same data-generating process (DGP), control parameters, sweep axes, console summaries and result-file naming.
The numbers below are this R run's own results. R draws its own random numbers, so they agree with the C++ and Python
runs within MC noise, not exactly (see the comparison with C++ further below).

The solver pool is `default_solvers("+BT")` from [`../da_sim_common.R`](../da_sim_common.R). TLARS runs without the
T-loop stagnation stop, TAFS and TOMP run with it, and TLARS_STAG is TLARS with the stop switched on, all four with the
window `tloop_max_stagnant_steps = 7`. The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for
TAFS/TOMP, `0` for TLARS and TLARS_STAG) in every part, as in C++. TAFS runs with its adaptive forward stepwise (AFS)
shrinkage parameter `rho_afs = 0.3` throughout (`0` for TLARS, TLARS_STAG and TOMP), which is why the figures label
it `TAFS (rho = 0.3)`.

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The numbers below refer to Average linkage, the
linkage of the scenario grids, unless they name another linkage or all of them.

---

## Setup — the DA-TRex+BT selector

The selector deflates each variable's ordinary relative occurrence $\Phi_{T,L}(j)$ by the penalty
$\Psi_{T,L}^{\mathrm{BT}}(j) \in [1/2, 1]$ built from its most similar competitor within its
variable group. The groups come from a **binary tree**. HAC clusters the variables on the dissimilarity
$1 - |\mathrm{corr}(\boldsymbol x_j, \boldsymbol x_{j'})|$, and the dendrogram cut defines disjoint groups
(see [Demo 02](../demo_trex_da_02_mc_sim_ar1_blocks_plus_white/README.md) for the full penalty
formula). Every sweep runs across the three HAC **linkage methods** (Single / Complete / Average).
For heavy-tailed data the *sample* correlations feeding the clustering are themselves noisier, so
linkage robustness is part of what this demo probes.

Each trial calls `trex_da_selector()` with the linkage of the current loop.

```r
ctrl <- trex_da_control(tFDR = tFDR, da_method = "BT", hc_linkage = linkage,
                        solver_type = "TLARS", K = 20, max_dummy_multiplier = 10,
                        use_max_T_stop = TRUE, lloop_strategy = "STANDARD",
                        tloop_stagnation_stop = FALSE, tloop_max_stagnant_steps = 7,
                        use_memory_mapping = FALSE, rho_afs = 0, exch_tie_alpha = 0,
                        seed = -1L, verbose = FALSE)
sel <- trex_da_selector(X, y, ctrl)
sel$select()
```

The `control` arguments shown are the TLARS row, and the other rows change only `solver`, `tloop_stagnation_stop`,
`rho_afs` and `exch_tie_alpha`. The selector seed `-1` draws from hardware entropy, so every trial runs its own random
experiments.

## Setup — data generating process (`dgp_ht_block_white_snr`)

The design concatenates $M$ statistically independent **heavy-tailed** blocks of size $Q$ with a
white-noise block. Each block starts from the $Q \times Q$ AR(1) Toeplitz correlation

```math
\left[\boldsymbol{\Sigma}_{m}(\rho)\right]_{j,k} = \rho^{|j-k|},
\qquad m = 1, \ldots, M,
```

and transforms the Gaussian draw into a **multivariate $t_{\nu}$** vector,

```math
\boldsymbol{X}_{i}^{(m)} = \frac{\boldsymbol{Z}_{i}^{(m)}}{\sqrt{U_{i}^{(m)} / \nu}},
\qquad
\boldsymbol{Z}^{(m)}_{i} \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{\Sigma}_{m}(\rho)),
\quad U_{i}^{(m)} \sim \chi^2_{\nu},
```

with all $\boldsymbol Z_{i}^{(m)}, U_{i}^{(m')}$ independent across blocks.
**Heavy-tail behavior.** When a block draws $U_i^{(m)}$ near zero, *all* $Q$ variables of that block
explode simultaneously (within-block tail dependence), while the other blocks are unaffected, so
extreme events are block-local. The remaining $p_{\text{white}} = p_{\text{total}} - M \cdot Q$
columns are i.i.d. $t_{\nu}$ white noise, so the full design is heavy-tailed but only the blocks are
correlated. The generator lives in [`../trex_da_dgps.R`](../trex_da_dgps.R).

![Design-matrix correlation — heavy-tailed AR blocks plus t3 white padding](../dgp_corr_plots/da_ht_block_white.png)

Empirical Pearson correlation of an exemplary design drawn from this DGP ($M=5$, $Q=5$, $\rho=0.8$,
$\nu=3$, $p=500$, drawn at $n=300$ for a cleaner picture, seed 2026), in **natural variable order with
no hierarchical clustering**, cropped to the leading 75×75 corner. The five heavy-tailed blocks
occupy the first $p_{\text{ar}} = 25$ columns, and everything after them is $t_{\nu}$ white padding
(bare diagonal). Regenerate the per-DGP figures with
[`../generate_corr_plots.sh`](../generate_corr_plots.sh) (shared ggplot2 plotter
[`../../../corr_plt_utils.R`](../../../corr_plt_utils.R)).

**Noise scenarios.** The response is $y = X\beta + \varepsilon$ with

- `s1_Gauss`: $\varepsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)$, a heavy-tailed
  design with Gaussian noise,
- `s2_Heavy`: $\varepsilon_i \stackrel{\text{iid}}{\sim} t_{\nu}$, scaled to the variance $\sigma^2$, so heavy
  tails sit in *both* design and noise,

and $\sigma^2 = \widehat{\mathrm{Var}}(X\beta)/\mathrm{SNR}$ in both cases.

**Support (`OnePerBlock`).** One representative per heavy-tailed block, $s = M$, all actives in the
block part (amplitude $1.0$). Indices are 1-based (R convention), so the base support is `c(1, 6, 11, 16, 21)`.

**Base parameters** (each sweep varies one dimension, ceteris paribus): $M=5$, $Q=5$
($p_{\text{ar}}=25$, $p_{\text{white}}=475$, $s=5$), $\rho=0.8$, $\nu=3$, $\mathrm{SNR}=2.0$,
seed $2026$.

---

## Running the Demo

```bash
Rscript R/trex_selector_methods/ad/trex_da/demo_trex_da_05_mc_sim_ht_blocks_plus_white/demo_trex_da_05_mc_sim_ht_blocks_plus_white.R      # full run
Rscript R/trex_selector_methods/ad/trex_da/demo_trex_da_05_mc_sim_ht_blocks_plus_white/demo_trex_da_05_mc_sim_ht_blocks_plus_white.R 8    # 8 worker cores
```

- The five parts are toggled by the `RUN_PART_*` flags at the top of the script (all `TRUE`, mirroring the C++
  `if (true)` toggles), and every part loops scenario × linkage. Reduce `NUM_MC` to preview.
- MC trials run in parallel over `num_cores` spawned R worker processes (first command-line argument, else
  `TREX_NUM_WORKERS`, else 8, and `0` uses every core).
- Every finished grid cell is cached in `simulation_results/cache/`, so a stopped run resumes where it left off, and
  the cache is removed when the demo finishes.
- The script resolves its own directory and sources [`../../../mc_runtime.R`](../../../mc_runtime.R),
  [`../../../support_generators.R`](../../../support_generators.R), [`../trex_da_dgps.R`](../trex_da_dgps.R) and
  [`../da_sim_common.R`](../da_sim_common.R).

The reduced run with 25 MC trials (8 workers) took about 35 minutes.

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh), which drives the suite's ggplot2 plotter
[`../trex_da_plt_utils.R`](../trex_da_plt_utils.R).

---

## Output Files

Data tables are written to `simulation_results/data/` (60 files = 30 scenario stems, one
`.txt`+`.csv` pair each):
`da_trex_mc_da_ht_blocks_plus_white_{snr,rho,Q,M,tFDR}_{s1_Gauss,s2_Heavy}_{Single,Complete,Average}.txt` / `.csv`.

Figures go to `simulation_results/plots/` as Portable Network Graphics (PNG) and Portable Document Format (PDF) files
(this port renders no interactive `.html` page). There is one FDR and true positive rate (TPR) overview per sweep ×
scenario × linkage, one linkage-comparison grid per sweep × scenario, and one **Gaussian-vs-heavy scenario grid** per
sweep (at Average linkage). The five scenario grids are this demo's core exhibits and are embedded below. The numbers
quoted below are read at Average linkage unless stated otherwise.

---

## Part 1 — SNR sweep ($\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$)

- **Gaussian noise keeps the FDR below the target.** FDR peaks at $0.182$ (TLARS_STAG, $\mathrm{SNR}=1$) and
  falls to $0.013\text{–}0.044$ at $\mathrm{SNR}=5$, under the $\mathrm{tFDR}=0.2$ target everywhere and under
  every linkage.
- **Heavy-tailed noise costs FDR, not power.** The `s2_Heavy` column sits $0.003\text{–}0.320$ higher. Seven cells
  over all linkages end above the target, five at $\mathrm{SNR}=0.2$, where almost nothing is selected (TAFS and TOMP,
  up to $0.320$), and TLARS and TLARS_STAG at $\mathrm{SNR}=0.5$ ($0.216$ and $0.224$), none by more than two
  standard errors. TPR is higher than with Gaussian noise for every solver at $\mathrm{SNR}=0.5\text{–}0.6$, by up
  to $0.248$ (TOMP at $\mathrm{SNR}=0.6$), and at most $0.056$ lower (TLARS_STAG at $\mathrm{SNR}=1$). This fits
  the scaled $t_{3}$ noise, which puts more of its mass near zero at the same variance.
- From $\mathrm{SNR}=2$ on, TPR is nearly scenario-independent, with TOMP at $0.872\text{–}0.976$, TAFS at
  $0.800\text{–}0.864$, and TLARS and TLARS_STAG at $0.720\text{–}0.840$.

![SNR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_snr_scenario_grid.png)

---

## Part 2 — $\rho$ sweep ($\rho \in \lbrace0.0, 0.1, \ldots, 0.9\rbrace$)

- FDR stays flat up to $\rho = 0.8$ ($0.013\text{–}0.089$ with Gaussian noise, $0.045\text{–}0.169$ with heavy
  noise) and rises at $\rho = 0.9$, most for the greedy solvers. The Gaussian scenario peaks at $0.141$ (TAFS) and
  stays below the target, while under heavy noise TOMP ends above it at $\rho = 0.9$ ($0.223$, and $0.232$ under
  Complete linkage, both within MC noise). The heavy scenario sits $0.047$ higher on average over all cells.
- TPR holds up well to $\rho = 0.8$ (TOMP $0.93$ / $0.90$ with Gaussian / heavy noise) and drops at $\rho = 0.9$
  (TOMP $0.816$ / $0.744$, TAFS $0.680$ / $0.672$, TLARS and TLARS_STAG $0.576\text{–}0.688$). This is the usual
  strong-correlation power cost, similar across the noise scenarios. At $\rho \le 0.2$ Single linkage costs power
  (TPR $0.488\text{–}0.704$ against $0.872\text{–}1.000$ under Complete and Average linkage), as in Demo 03.

![rho sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_rho_scenario_grid.png)

---

## Part 3 — Block-size $Q$ sweep ($Q \in \lbrace5, 10, \ldots, 50\rbrace$)

The block part grows as $p_{\text{ar}} = 5Q$, while the white padding shrinks as $p_{\text{white}} = 500 - 5Q$.

- TPR is remarkably flat in $Q$ (TOMP $0.808\text{–}0.952$, TAFS $0.792\text{–}0.912$, TLARS and TLARS_STAG
  $0.704\text{–}0.872$ over both scenarios). Growing the correlated blocks inside a fixed $p_{\text{total}}$ barely
  affects power here.
- FDR stays below the target in the Gaussian scenario (at most $0.161$, TLARS at $Q=50$, and $0.191$ under Complete
  linkage). The two least-angle regression (LARS) rows climb with $Q$, not monotonically (TLARS from $0.068$ at $Q=5$
  to $0.161$ at $Q=50$), while TOMP stays at $0.029\text{–}0.079$. The heavy scenario sits up to $0.128$ higher (TAFS
  at $Q=40$) and reaches $0.200$ (TLARS_STAG at $Q=50$). Under Complete linkage TLARS and TLARS_STAG end above the
  target at $Q = 35\text{–}50$ (up to $0.261$), none by more than two standard errors.

![Q sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_Q_scenario_grid.png)

---

## Part 4 — Number-of-blocks $M$ sweep ($M \in \lbrace1, 3, 5, 10, 15, 20, 30\rbrace$, $s = M$)

- The power collapse hits **earlier and harder than in the Gaussian Demo 03**. TPR is already down to
  $\leq 0.277$ at $M=15$, $\leq 0.102$ at $M=20$ and $\leq 0.055$ at $M=30$ (against $0.12\text{–}0.26$ at $M=20$
  in Demo 03). Spreading a fixed signal budget over many *heavy-tailed* blocks at $n=150$ is the hardest setting in
  this suite.
- During the collapse TLARS and TLARS_STAG reach the target in seven cells over all linkages at $M=10\text{–}30$
  (up to $0.233$, TLARS at $M=30$ with heavy noise), and TAFS once ($0.208$), none by more than two standard errors.
  With almost nothing selected, a single false discovery dominates the false discovery proportion (FDP), so these
  cells are high-variance (standard deviation $0.17\text{–}0.32$ at $M = 15\text{–}20$).
- The $M=1$ corner separates the solvers sharply. TOMP finds the lone signal always (TPR $1.000$ under all
  linkages), TLARS and TLARS_STAG in $0.56\text{–}0.80$ of the runs, and TAFS almost never ($\leq 0.04$), the same
  TAFS single-signal failure seen in Demos 03 and 04.

![M sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_M_scenario_grid.png)

---

## Part 5 — tFDR sweep ($\mathrm{tFDR} \in \lbrace0.05, 0.10, \ldots, 0.50\rbrace$)

- Realized FDR **tracks at or below the target across most of the range** (the identity line is the reference in
  these panels). Small excesses sit at the strictest targets, for TOMP under heavy noise at $\mathrm{tFDR}=0.05$
  ($0.053\text{–}0.063$ over the linkages), for TLARS_STAG once under Gaussian noise ($0.063$, Complete linkage) and
  for TAFS under heavy noise at $\mathrm{tFDR}=0.1$ ($0.112\text{–}0.120$), none by more than two standard errors.
- The selector grows increasingly *conservative* as the target loosens. At $\mathrm{tFDR}=0.5$ TOMP realizes
  $0.188$ (Gaussian) and $0.229$ (heavy), which is $0.27\text{–}0.31$ below the target, while TLARS and TLARS_STAG
  stay closest ($0.25$ Gaussian, $0.27$ heavy). Single linkage is the most conservative (TLARS $0.087$ and $0.122$ at
  $\mathrm{tFDR}=0.5$). The TPR of TOMP stays at $0.86\text{–}0.94$ from $\mathrm{tFDR}=0.2$ on, and TAFS moves only
  within MC noise ($0.78\text{–}0.92$), so loosening the target beyond $0.2$ buys little power.

![tFDR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_tFDR_scenario_grid.png)

---

## TLARS_STAG

TLARS_STAG (TLARS with the T-loop stagnation stop) matches TLARS in every sweep. Averaged over a sweep's cells, TPR
changes by at most $0.008$ and FDR by at most $0.002$. The largest single-cell differences are $+0.064$ in TPR
($Q=20$, heavy noise, Complete linkage) and $+0.083$ in FDR ($\mathrm{tFDR}=0.45$, Gaussian noise, Complete linkage),
both within $1.6$ combined standard errors, so they are MC noise. Its mean T-loop length is at most $6.8$ steps,
while TLARS runs to a median of $9.6$ and up to $31$ steps. No solver exceeds the target by more than $1.3$ standard
errors in any cell.

---

## Agreement with the C++ run

A cell-by-cell comparison with the C++ run (25 trials each, $z$ = difference divided by the combined MC standard
error) finds $1$ of the $2{,}112$ FDR and TPR cells with $|z| > 3$, no more than noise alone produces. It is the TPR
of TLARS_STAG at $\mathrm{SNR}=1$ (heavy noise, Single linkage), with C++ $0.640$ against R $0.384$. The mean gap
$|R - C|$ over all cells is $0.038$.

---

## Interpretation

- Read as the "combined effects" check against **Demo 03** (Gaussian, no white noise), **Demo 02**
  (Gaussian, with white noise), and **Demo 04** (heavy-tailed, no white noise). The white-noise
  padding again *helps* FDR control (TLARS realizes $0.035$ at $\mathrm{SNR}=2$ in the Gaussian scenario here against
  $0.179$ in Demo 04, although Demo 04 also has far fewer variables, $p = 25$ against $500$), while heavy-tailed
  *response* noise adds an FDR offset on top (mean over all cells $0.117$ against $0.067$ with Gaussian noise). The
  two effects partially offset, and every base-parameter cell stays under the target (at most $0.172$).
- Heavy tails cost no power (mean TPR $0.698$ against $0.690$). Their price is paid in FDR (the `s2_Heavy` offset,
  plus the high-variance cells at low SNR and in the $M$-collapse).
- Solver ranking matches the block-design pattern. **TOMP is strongest** (highest TPR in 227 of the 264 sweep cells,
  and the lowest FDR in 79 of the 132 Gaussian-noise cells). TLARS is weakest in power (lowest TPR of TLARS, TAFS and
  TOMP in 215 of 264 cells). All four solvers end above the target in a few cells (TLARS 8, TLARS_STAG 7, TAFS 5 and
  TOMP 9 of 264), none by more than two standard errors. TAFS sits in between but is unusable in the single-signal
  corner.
