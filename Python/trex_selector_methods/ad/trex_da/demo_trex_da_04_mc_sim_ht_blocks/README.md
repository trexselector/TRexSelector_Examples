# Demo 04: DA-TRex+BT (Binary-Tree Dependency-Aware T-Rex) on Heavy-Tailed Block Data (Python)

Monte-Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
the binary tree (BT) group design, **DA-TRex+BT** (`DAMethod.BT`), on a **heavy-tailed** block-diagonal Toeplitz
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
  [suite README](../README.md)).

Python port of the C++ demo
[cpp/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks](../../../../../cpp/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks/README.md),
with the same data-generating process (DGP), control parameters, sweep axes, console summaries, and result-file
naming. The numbers below are this Python run's own results. They agree with the C++ reference **CSVs** up to
MC noise, because the random number generator (RNG) streams are independent. Over the 2,160 FDR and true positive
rate (TPR) cells of the demo the mean gap $|P - C|$ to the C++ run is $0.046$, and 3 cells differ by more than three
combined MC standard errors.

The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for TAFS/TOMP, `0` for
TLARS and TLARS_STAG) in every part, as in C++. TAFS runs with its adaptive forward stepwise (AFS) shrinkage
parameter `rho_afs = 0.3` throughout (`0` for TLARS, TLARS_STAG and TOMP), which is why the figures label it
`TAFS (rho = 0.3)`.

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. Ranges below run over the six cells of both noise
scenarios and the three linkages unless they name a scenario, and "six-cell mean" is their mean.

---

## Setup — the DA-TRex+BT selector

The selector deflates each variable's ordinary relative occurrence $\Phi_{T,L}(j)$ by the penalty
$\Psi_{T,L}^{\mathrm{BT}}(j) \in [1/2, 1]$ built from its most similar competitor within its
variable group,

```math
\Phi^{\mathrm{BT}}_{T,L}(j) := \Psi^{\mathrm{BT}}_{T,L}(j) \cdot \Phi_{T,L}(j),
```

where the **BT group design** obtains the groups $\mathrm{Gr}(j)$ from a **binary tree**. Variables
are clustered by HAC on the dissimilarity $1 - |\mathrm{corr}(\boldsymbol x_j, \boldsymbol x_{j'})|$, and the
dendrogram cut defines disjoint groups (see [Demo 02](../demo_trex_da_02_mc_sim_ar1_blocks_plus_white/README.md) for
the full penalty formula). The **linkage method** sets the between-cluster distance during agglomeration:

- **Single** ($\min$, prone to chaining),
- **Complete** ($\max$, compact clusters),
- **Average** (mean, unweighted pair group method with arithmetic mean (UPGMA)).

Heavy-tailed data make the sample correlations that drive HAC noisier, so every sweep is run once per linkage and
Part 6 probes linkage directly.

## Setup — data generating process (`dgp_block_toeplitz_hvt_snr`)

The design consists of $M$ statistically independent first-order autoregressive (AR(1)) blocks of size $Q$ — and
nothing else. As in Demo 03 there is no white-noise padding, so *every* column belongs to a correlated block and
$p = M \cdot Q$. The within-block correlation follows the $Q \times Q$ Toeplitz matrix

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
$u_{i,m}$ is drawn independently per row $i$ and block $m$ — so extreme events are block-local. The
correlation structure $\rho^{|j-k|}$ is preserved. The marginals are $t(\nu)$ (finite variance
$\tfrac{\nu}{\nu-2}$ for $\nu=3$), so the tails are much heavier than Gaussian.

![Design-matrix correlation — heavy-tailed block Toeplitz](../dgp_corr_plots/da_block_toeplitz_hvt.png)

Empirical Pearson correlation of an exemplary design drawn from this DGP (illustrative instance:
$n=300$, $p=1{,}000$, 5 blocks of 200, $\rho=0.8$, $\nu=3$), in **natural variable order — no
hierarchical clustering**. The five blocks show up as *noisy* squares. The within-block Toeplitz
decay concentrates near the diagonal, and the heavy tails make the off-diagonal sample correlations
themselves erratic — which is exactly why the HAC clustering that drives the BT groups gets harder
here. Regenerate the per-DGP figures with
[`../generate_corr_plots.sh`](../generate_corr_plots.sh) (shared plotter
[`../../../corr_plt_utils.py`](../../../corr_plt_utils.py)).

**Support (`OnePerBlock`).** Exactly one representative per AR(1) block (the block's first column),

```math
\mathcal{S} = \{s_1, \ldots, s_M\}, \qquad s_m = (m-1)Q,
```

(0-based Python indices, while the R suite is 1-based), so $s = M$ and every block carries a signal.

**Linear model, noise scenarios, and SNR control.** Each trial draws $y = X\beta + \varepsilon$ with
active amplitude $\beta_{s_m} = 1.0$ and SNR-calibrated noise variance
$\sigma^2 = \widehat{\mathrm{Var}}(X\beta)/\mathrm{SNR}$. The two scenarios differ only in the noise
law:

- **s1_Gauss:** $\varepsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)$,
- **s2_Heavy:** $\varepsilon_i \propto t(\nu)$, variance-matched to $\sigma^2$ (scaled by
  $\sqrt{\sigma^2 (\nu-2)/\nu}$).

Note that the **predictors are heavy-tailed in *both* scenarios** — the s1/s2 switch isolates the
additional effect of heavy-tailed *noise* on top of an already heavy-tailed design.

**Base parameters** (each sweep varies one dimension, ceteris paribus): $M=5$, $Q=5$ ($p=25$,
$s=5$), $\rho=0.8$, $\nu=3$, $\mathrm{SNR}=2.0$, seed $2026$.

---

## Running the Demo

```bash
python Python/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks/demo_trex_da_04_mc_sim_ht_blocks.py
```

- The six parts are toggled by the `RUN_PART_*` flags at the top of the file (all `True`, mirroring the C++
  `if (true)` toggles), and every non-linkage part loops scenario × linkage. Reduce `NUM_MC` to preview.
- The file inserts its own folder and the parent suite directory into `sys.path`, so `dgp_generators` /
  `da_sim_common` resolve in the demo *and* in the spawned workers. Run it as a file, not piped via `python -`.
- MC trials run in parallel through `concurrent.futures.ProcessPoolExecutor` on `TREX_NUM_WORKERS` worker
  processes (default 8, and `0` uses every usable core, see `resolve_workers()` in
  [`../da_sim_common.py`](../da_sim_common.py)).

The reduced run with 25 MC trials (5 sweeps × 2 scenarios × 3 linkages, plus the linkage sweep) took about
6 minutes on 8 workers.

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh), which drives the suite plotting module
[`../trex_da_plt_utils.py`](../trex_da_plt_utils.py) through the repo-root `.venv`
(`pip install matplotlib pandas plotly`).

---

## Output Files

Data tables are written to `simulation_results/data/` (64 files — the largest output set of any demo
here: 32 scenario stems, one `.txt`+`.csv` pair each). Five sweeps
(`snr`, `rho`, `Q`, `M`, `tFDR`) × 2 noise scenarios × 3 linkages = 30 stems following the pattern
`da_trex_mc_da_ht_blocks_{snr|rho|Q|M|tFDR}_{s1_Gauss|s2_Heavy}_{Single|Complete|Average}.{txt,csv}`, plus
the dedicated linkage-sweep section's 2 stems
`da_trex_mc_da_ht_blocks_linkage_{s1_Gauss|s2_Heavy}.{txt,csv}` (which omit the trailing linkage suffix
since linkage itself is the swept variable).

Figures go to `simulation_results/plots/`: per-CSV FDR and TPR overviews (Portable Network
Graphics (PNG) and Portable Document Format (PDF), plus interactive Plotly `.html` with `--plotly`), one
linkage-comparison grid per (sweep × scenario), and — embedded below — one **Gaussian-vs-heavy scenario grid** per
sweep (at Average linkage).
The scenario grid is the figure for this demo's core question, namely how much heavy tails cost in FDR control and
power. The numbers quoted in Parts 1 to 5 are read at Average linkage unless stated otherwise.

---

## Part 1 — SNR sweep ($\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$)

- **TOMP is the clear winner**. FDR falls to $0.00\text{–}0.03$ at $\mathrm{SNR}=2\text{–}5$ while TPR climbs to
  $0.88\text{–}1.00$. TAFS peaks at $\mathrm{SNR}=2$ (TPR $0.79\text{–}0.86$, FDR $\leq 0.13$) then
  *declines* toward $\mathrm{SNR}=5$ ($0.70\text{–}0.74$) — the same non-monotonicity seen in the
  Gaussian block demos.
- **TLARS carries the highest FDR from $\mathrm{SNR}=0.5$ to $2$ and comes closest to the $\mathrm{tFDR}=0.2$ target
  at $\mathrm{SNR}=0.6\text{–}1$** (six-cell means $0.18\text{–}0.19$, single cells up to $0.24$ but none more than
  two standard errors above the target), settling at $0.07\text{–}0.11$ at $\mathrm{SNR}=5$. Its power is the
  lowest from $\mathrm{SNR}=0.5$ to $2$, and at $\mathrm{SNR}=5$ it passes the declining TAFS (six-cell means
  $0.75$ against $0.73$).
- **Gaussian vs. heavy-tailed noise changes little** — the mean absolute gap between the two columns is $0.05$
  (single cells up to $0.18$ at 25 trials), because the predictors are heavy-tailed in both cases and dominate the
  added noise.

![SNR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_snr_scenario_grid.png)

---

## Part 2 — $\rho$ sweep ($\rho \in \lbrace0.0, 0.1, \ldots, 0.9\rbrace$)

- **FDR rises with $\rho$ and TLARS does not keep the FDR at the target at $\rho = 0.9$** ($0.322$ under Gaussian
  noise and $0.309$ under heavy noise at Average linkage, TLARS_STAG $0.320$ / $0.282$, and $0.16\text{–}0.32$ over
  all six cells), while TAFS stays below it ($0.10\text{–}0.14$) and **TOMP lower still** ($0.03\text{–}0.05$).
  Strong within-block correlation makes the block shadows progressively harder to deflate — the block counterpart
  of the $\text{high-}\rho$ corner in Demos 01 and 07.
- TPR peaks mid-to-high $\rho$ and falls at $\rho=0.9$ (six-cell means): TOMP $0.76\text{–}0.97$ (best), TAFS
  $0.67\text{–}0.88$, TLARS $0.58\text{–}0.84$ (lowest from $\rho = 0.6$ on). At $\rho \le 0.2$ Single
  linkage costs power (four-solver mean TPR $0.57\text{–}0.69$ against $0.81\text{–}0.90$), as in Demo 03.
- Again the two noise scenarios track each other closely (mean absolute gap $0.03$).

![rho sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_rho_scenario_grid.png)

---

## Part 3 — Block-size $Q$ sweep ($Q \in \lbrace5, 10, \ldots, 50\rbrace$, $p = 5Q$ grows to $250 > n$)

- Performance is **remarkably flat across the whole sweep**, even as the design crosses well into the
  high-dimensional regime ($p = 250 > n = 150$ at $Q=50$). TOMP holds a six-cell mean TPR of $0.82\text{–}0.93$
  with FDR $\leq 0.05$, and TAFS reaches $0.70\text{–}0.83$ TPR at FDR $0.05\text{–}0.10$.
- **TLARS and TLARS_STAG are the FDR-loosest solvers at every $Q$** (six-cell means $0.10\text{–}0.15$, under the
  $0.2$ target, single cells up to $0.20$) with TPR $0.66\text{–}0.73$ — visibly looser than the fully-Gaussian
  Demo 03, whose $Q$-sweep TLARS FDR (mean over its linkages) stays at $0.04\text{–}0.11$, but Demo 03 runs at
  $\rho = 0.7$ against $\rho = 0.8$ here (see the Interpretation).

![Q sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_Q_scenario_grid.png)

---

## Part 4 — Number-of-blocks $M$ sweep ($M \in \lbrace1, 3, 5, 10, 15, 20, 30\rbrace$, $s = M$, $p = 5M$)

- This is the stress dimension. Here $s = M$ grows while $n=150$ and the amplitude stay fixed. **TPR collapses
  for $M \gtrsim 15\text{–}20$** ($0.14\text{–}0.25$ at $M=20$, $\leq 0.09$ at $M=30$, where $p = n$),
  while FDR climbs to $0.09\text{–}0.27$ at $M=15\text{–}20$. TLARS does not keep the FDR at the target there
  (six-cell mean $0.21$ at both $M=15$ and $M=20$, single cells up to $0.27$), TLARS_STAG alike, while TAFS and
  TOMP stay around or below it (six-cell means $0.15\text{–}0.16$, single cells up to $0.21$).
- The $M=1$ corner is degenerate ($p=5$, a single active variable), and TAFS almost never selects anything
  (TPR $0.00$) — with one signal there is no occurrence spread for the DA deflation to exploit.
- The sweet spot sits at $M \approx 5\text{–}10$, where TOMP holds $0.70\text{–}0.97$ TPR at FDR
  $0.01\text{–}0.11$.

![M sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_M_scenario_grid.png)

---

## Part 5 — Target-FDR sweep ($\mathrm{tFDR} \in \lbrace0.05, 0.10, \ldots, 0.50\rbrace$)

Unique to Demos 04–05, this part sweeps the *target* FDR to check calibration of the realized FDR.

- **Realized FDR increases with the target**, as it should, although not strictly at 25 trials, and from
  $\mathrm{tFDR}=0.15$ on every solver runs *below* the identity line. Only TLARS and TLARS_STAG overshoot the
  strictest target (six-cell means $0.084$ and $0.078$ at $\mathrm{tFDR}=0.05$, single cells up to $0.14$) and,
  under Gaussian noise, the target of $0.1$ in some cells (up to $0.155$), so they cannot deliver very low FDR.
  **TLARS is the least conservative** ($0.06\text{–}0.14$ at $\mathrm{tFDR}=0.2$, $0.17\text{–}0.26$
  at $\mathrm{tFDR}=0.5$), **TAFS** sits in between ($0.06\text{–}0.11$ at $\mathrm{tFDR}=0.2$,
  $0.06\text{–}0.15$ at $0.5$), and **TOMP is markedly conservative** ($0.01\text{–}0.04$ at $\mathrm{tFDR}=0.2$,
  still only $0.03\text{–}0.07$ at $\mathrm{tFDR}=0.5$).
- Power rises with the target, with dips of the size of the MC noise (TOMP at $\mathrm{tFDR}=0.15$), and TOMP stays
  high throughout (six-cell means $0.76\text{–}0.96$).

![tFDR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_tFDR_scenario_grid.png)

---

## Part 6 — HAC linkage sweep (Single / Complete / Average, base parameters)

At the well-correlated base point ($\rho=0.8$) **linkage choice matters little**. TOMP has FDR
$0.02\text{–}0.05$ and TPR $0.86\text{–}0.95$, TAFS FDR $0.04\text{–}0.09$ and TPR $0.74\text{–}0.80$, TLARS FDR
$0.07\text{–}0.22$ and TPR $0.59\text{–}0.77$, and TLARS_STAG FDR $0.07\text{–}0.21$ and TPR $0.60\text{–}0.78$.
Within each noise scenario Single, Complete and Average land within $0.14$ TPR and $0.12$ FDR of one another,
differences of the size of the MC noise of 25 trials. As Demo 03 shows,
linkage differences open up mainly at *low* $\rho$ and *large* $Q$, where the correlation signal HAC
relies on is weak.

![linkage sweep, heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_linkage_s2_Heavy_fdr_tpr.png)

---

## TLARS_STAG

TLARS_STAG (TLARS with the T-loop stagnation stop) matches TLARS within MC noise in every sweep. Averaged over a
sweep's cells, TPR changes by at most $0.007$ and FDR by at most $0.006$, while single cells move by up to $0.13$
TPR. The two also coincide at the loosest target of the tFDR sweep (six-cell mean $0.195$ against $0.198$ at
$\mathrm{tFDR}=0.5$). Its mean T-loop length is at most $7.7$ steps, while TLARS runs to a median of $22$ and up to
$45$ steps. It exceeds the target by more than two standard errors in $2$ cells, against $4$ for TLARS, all at
$\rho = 0.9$ apart from one TLARS cell at $\mathrm{tFDR} = 0.05$.

---

## Interpretation

- **The noise law matters little.** Across every sweep the s1_Gauss and s2_Heavy columns stay close (mean over
  the DA cells FDR $0.093$ / $0.089$ and TPR $0.674$ / $0.669$). Since $X$ is $t(3)$ in both scenarios, adding a
  variance-matched $t(3)$ *noise* on top changes little.
- **Heavy-tailed predictors cost some power, not FDR control.** The $\rho$ sweeps of Demo 03 and of this demo share
  $n$, $p$, $M$, $Q$, $s$, SNR, tFDR, the support placement, the seeds and the solver pool, and differ only in the
  $t(3)$ mixing of $X$ (plus the $t(3)$ noise of the heavy-noise scenario). From $\rho = 0.4$ on the TPR here is
  lower than in Demo 03 in $31$ of the $48$ cells (Average linkage, every solver and both noise laws, $0.04$ lower on
  average, between $0.18$ lower and $0.10$ higher), while at $\rho \le 0.2$ it is $0.09\text{–}0.18$ higher.
  TLARS's FDR is not systematically looser at the same $\rho$. It matches at $\rho = 0.9$ ($0.322$ with Gaussian
  and $0.309$ with heavy noise against $0.324$), lies on either side at $\rho = 0.8$ ($0.159$ / $0.109$ against
  $0.134$), is tighter at $\rho = 0.7$ ($0.036$ / $0.085$ against $0.142$), and about equal on average over the grid
  ($0.086$ / $0.085$ against $0.088$). The looser TLARS FDR on this demo's $Q$ sweep ($0.10\text{–}0.15$ against
  $0.04\text{–}0.11$ in Demo 03) is consistent with the higher base correlation, $\rho = 0.8$ against $0.7$
  (Demo 03 gives $0.134$ at $\rho = 0.8$, inside this range). Its mild further rise toward large $Q$ (mean
  $0.119$ / $0.127$ at $Q \le 25$ against $0.138$ / $0.138$ at $Q \ge 30$) has no counterpart in the flat $Q$ sweep
  of Demo 03.
- **Solver ranking is consistent** with the other block demos. **TOMP is the most robust** (highest TPR in $228$
  and lowest FDR in $229$ of the $270$ cells, the exceptions mostly at low SNR and in the $M$ collapse), TAFS sits
  in between with its high-SNR power decline, and **TLARS is the most FDR-fragile** — it does not keep the FDR at
  the target at $\rho = 0.9$, in the $M$ collapse region and at $\mathrm{tFDR} = 0.05$, and is the least
  conservative on the tFDR sweep. TLARS_STAG behaves like TLARS throughout.
- The failure modes are *safe*. Where the problem becomes too hard ($M \to 30$, $p \to n$), power
  collapses toward zero rather than FDR exploding.
- **Linkage** is a minor knob at this correlation level, while Complete or Average remain the safe defaults
  for the regimes (low $\rho$, large blocks) where it starts to matter.

---

## References

- Machkour, J., Muma, M., & Palomar, D. P., "The Terminating-Random Experiments Selector: Fast
  High-Dimensional Variable Selection with False Discovery Rate Control," 2024.
