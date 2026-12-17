# Demo 04: DA-TRex+BT (Binary-Tree Dependency-Aware T-Rex) on Heavy-Tailed Block Data

Monte-Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
the binary tree (BT) method, **DA-TRex+BT** (`DAMethod::BT`), on a **heavy-tailed** block-diagonal Toeplitz design.
The predictors always follow a multivariate $\text{Student-}t(\nu{=}3)$ law, and the response noise is either Gaussian
(**s1_Gauss**) or $t(\nu{=}3)$ (**s2_Heavy**).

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
- solvers TLARS / TAFS / TOMP, plus TLARS_STAG (TLARS with the T-loop stagnation stop, see the
  [suite README](../README.md)).

The R and Python versions live in the folders of the same name
([R](../../../../../R/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks/),
[Python](../../../../../Python/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks/)).

The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for TAFS/TOMP, `0` for
TLARS), which the [suite README](../README.md#da-trex-specific-concepts) explains.
TAFS additionally runs with its adaptive forward stepwise (AFS) shrinkage parameter `rho_afs = 0.3`
(`0` for TLARS/TOMP), which is why the figures label it `TAFS (rho = 0.3)`.

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. Ranges below run over the six cells of both noise
scenarios and the three linkages, and "six-cell mean" is their mean.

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

## Setup — data generating process (`dgp_block_toeplitz_hvt`)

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
$u_{i,m}$ is drawn independently per row $i$ and block $m$. The correlation structure $\rho^{|j-k|}$
is preserved. The marginals are $t(\nu)$ (finite variance $\tfrac{\nu}{\nu-2}$ for $\nu=3$), so the
tails are much heavier than Gaussian.

**Support (`OnePerBlock`).** Exactly one representative per AR(1) block (the block's first column),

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

Note that the **predictors are heavy-tailed in *both* scenarios** — the s1/s2 switch isolates the
additional effect of heavy-tailed *noise* on top of an already heavy-tailed design.

**Base parameters** (each sweep varies one dimension, ceteris paribus): $M=5$, $Q=5$ ($p=25$,
$s=5$), $\rho=0.8$, $\nu=3$, $\mathrm{SNR}=2.0$, seed $2026$.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks/demo_trex_da_04_mc_sim_ht_blocks
```

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh).

---

## Output Files

Data tables are written to `simulation_results/data/` (64 files — the largest output set of any demo
here: 32 scenario stems, one `.txt`+`.csv` pair each). Five sweeps
(`snr`, `rho`, `Q`, `M`, `tFDR`) × 2 noise scenarios × 3 linkages = 30 stems following the pattern
`da_trex_mc_da_ht_blocks_{snr|rho|Q|M|tFDR}_{s1_Gauss|s2_Heavy}_{Single|Complete|Average}.{txt,csv}`, plus
the dedicated linkage-sweep section's 2 stems
`da_trex_mc_da_ht_blocks_linkage_{s1_Gauss|s2_Heavy}.{txt,csv}` (which omit the trailing linkage suffix
since linkage itself is the swept variable).

Figures go to `simulation_results/plots/`: per-CSV FDR and true positive rate (TPR) overviews (`.png` and `.pdf`, plus
an interactive Plotly `.html` page with `--plotly`), one linkage-comparison grid per (sweep × scenario), and
— embedded below — one **Gaussian-vs-heavy scenario grid** per sweep (at Average linkage). The scenario grid is the
figure for this demo's core question, namely how much heavy tails cost in FDR control and power.

---

## Part 1 — SNR sweep ($\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$)

- **TOMP is the clear winner**. FDR falls to $0.00\text{–}0.05$ from $\mathrm{SNR}=2$ on while TPR climbs to
  $0.94\text{–}0.98$ at $\mathrm{SNR}=5$. TAFS peaks at $\mathrm{SNR}=2$ (six-cell mean TPR $0.76$, FDR
  $\leq 0.07$) then *declines* toward $\mathrm{SNR}=5$ ($0.69$) — the same non-monotonicity seen in the Gaussian
  block demos.
- **TLARS runs closest to the $\mathrm{tFDR}=0.2$ target** (six-cell mean FDR $0.10\text{–}0.19$ from
  $\mathrm{SNR}=0.5$ on, single cells up to $0.24$ but none more than two standard errors above the target) with the
  lowest power at $\mathrm{SNR}=1\text{–}2$ ($0.55\text{–}0.79$), and at $\mathrm{SNR}=5$ it passes the declining
  TAFS ($0.77$ against $0.69$).
- **Gaussian vs. heavy-tailed noise changes little on average**. The mean absolute gap between the two columns is
  $0.06$ over the sweep, while single cells differ by up to $0.26$ at 25 trials. The predictors are heavy-tailed in
  both cases and dominate the added noise.

![SNR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_snr_scenario_grid.png)

---

## Part 2 — $\rho$ sweep ($\rho \in \lbrace0.0, 0.1, \ldots, 0.9\rbrace$)

- **FDR rises with $\rho$ and TLARS does not keep the FDR at the target at $\rho = 0.9$** ($0.15\text{–}0.40$,
  above the target in five of the six cells and highest under heavy-tailed noise), while TAFS ends around it
  ($0.17\text{–}0.23$) and **TOMP stays below it** ($0.07\text{–}0.12$). Strong within-block correlation makes the
  block shadows progressively harder to deflate — the block counterpart of the $\text{high-}\rho$ corner in
  Demos 01 and 07.
- TPR peaks at $\rho = 0.7$ (six-cell means $0.98$ for TOMP, $0.89$ for TAFS and TLARS). All fall at $\rho=0.9$
  (TOMP $0.66\text{–}0.78$, TAFS $0.54\text{–}0.66$, TLARS $0.46\text{–}0.56$). At $\rho \le 0.4$ Single linkage
  costs power, as in Demo 03.
- Again the two noise scenarios track each other closely (mean absolute gap $0.03$), apart from TLARS at
  $\rho = 0.9$, where the heavy-tailed noise raises its FDR from $0.15\text{–}0.25$ to $0.32\text{–}0.40$.

![rho sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_rho_scenario_grid.png)

---

## Part 3 — Block-size $Q$ sweep ($Q \in \lbrace5, 10, \ldots, 50\rbrace$, $p = 5Q$ grows to $250 > n$)

- Performance is **remarkably flat across the whole sweep**, even as the design crosses well into the
  high-dimensional regime ($p = 250 > n = 150$ at $Q=50$). TOMP holds TPR $0.71\text{–}0.96$ with
  FDR $\leq 0.07$, and TAFS has TPR $0.55\text{–}0.89$ with FDR $0.03\text{–}0.12$.
- **TLARS runs closest to the target at every $Q$** (six-cell mean FDR $0.12\text{–}0.21$, single cells
  $0.05\text{–}0.26$, the highest at $Q = 35$) — looser than in the fully-Gaussian Demo 03, whose $Q$-sweep TLARS
  FDR stays at $0.04\text{–}0.13$. Demo 03 runs at $\rho = 0.7$ against $\rho = 0.8$ here, and at the same $\rho$
  with Gaussian noise the two demos give TLARS about the same FDR (see the Interpretation).

![Q sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_Q_scenario_grid.png)

---

## Part 4 — Number-of-blocks $M$ sweep ($M \in \lbrace1, 3, 5, 10, 15, 20, 30\rbrace$, $s = M$, $p = 5M$)

- This is the stress dimension. Here $s = M$ grows while $n=150$ and the amplitude stay fixed. **TPR collapses for
  $M \gtrsim 15\text{–}20$** ($0.08\text{–}0.23$ at $M=20$, $\leq 0.08$ at $M=30$, where $p = n$),
  while FDR climbs to $0.12\text{–}0.35$ at $M=20$. TLARS does not keep the FDR at the target there
  ($0.20\text{–}0.35$, six-cell mean $0.26$), while TAFS ($0.15\text{–}0.23$) and TOMP ($0.12\text{–}0.24$) sit
  around it (six-cell means $0.20$ and $0.18$).
- The $M=1$ corner is degenerate ($p=5$, a single active variable), and TAFS never finds the active variable
  (TPR $0.00$). In up to $8\,\%$ of the runs it selects a null variable instead — with one signal there is no
  occurrence spread for the DA deflation to exploit.
- The sweet spot sits at $M \approx 5\text{–}10$, where TOMP holds $0.71\text{–}0.95$ TPR at FDR
  $0.02\text{–}0.09$.

![M sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_M_scenario_grid.png)

---

## Part 5 — Target-FDR sweep ($\mathrm{tFDR} \in \lbrace0.05, 0.10, \ldots, 0.50\rbrace$)

Unique to Demos 04–05, this part sweeps the *target* FDR to check calibration of the realized FDR.

- **Realized FDR rises with the target**, as it should, although not strictly (at 25 trials the six-cell means of
  every solver dip at $\mathrm{tFDR}=0.25$ and $0.40$), and each solver has a floor it cannot dip below. **TLARS is
  the least conservative** — its realized FDR *exceeds* the target only for the smallest targets
  ($0.05\text{–}0.08$ at $\mathrm{tFDR}=0.05$, up to $0.16$ at $\mathrm{tFDR}=0.1$) and stays at or below it from
  there on ($0.13\text{–}0.20$ at $\mathrm{tFDR}=0.2$, $0.10\text{–}0.32$ at $\mathrm{tFDR}=0.5$), so it cannot
  deliver very low FDR. **TAFS** runs below the target (e.g. $0.07\text{–}0.10$ at $\mathrm{tFDR}=0.2$), and
  **TOMP is markedly conservative** ($0.02\text{–}0.04$ at $\mathrm{tFDR}=0.2$, still only $0.04\text{–}0.06$ at
  $\mathrm{tFDR}=0.5$).
- Power rises with the target up to about $\mathrm{tFDR}=0.25\text{–}0.40$ and then levels off (TLARS drops from a
  six-cell mean of $0.85$ at $\mathrm{tFDR}=0.40$ to $0.69$ at $0.50$), and TOMP stays high throughout
  ($0.63\text{–}0.97$, at least $0.79$ from $\mathrm{tFDR}=0.1$ on).

![tFDR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_tFDR_scenario_grid.png)

---

## Part 6 — HAC linkage sweep (Single / Complete / Average, base parameters)

At the well-correlated base point ($\rho=0.8$) **linkage choice matters little**. TOMP has FDR $0.02\text{–}0.05$
and TPR $0.86\text{–}0.95$, TAFS FDR $0.03\text{–}0.13$ and TPR $0.66\text{–}0.80$, and TLARS FDR
$0.09\text{–}0.18$ and TPR $0.58\text{–}0.79$. Within each noise scenario Single, Complete and Average land within
$0.14$ TPR and $0.10$ FDR of one another, differences of the size of the MC noise of 25 trials. As Demo 03 shows,
linkage differences open up mainly at *low* $\rho$ and *large* $Q$, where the correlation signal HAC relies on is weak.

![linkage sweep, heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_linkage_s2_Heavy_fdr_tpr.png)

---

## TLARS_STAG

TLARS_STAG (TLARS with the T-loop stagnation stop) matches TLARS within MC noise in every sweep. Its mean TPR and FDR
changes stay at or below $0.002$, while single cells move by up to $0.11$ TPR in either direction. Its T-loop stops
after at most $7.7$ steps on average, where TLARS runs to a median of $22$ and up to $41$ steps. It exceeds the target
by more than two standard errors in $3$ cells, as TLARS does.

---

## Interpretation

- **Heavy-tailed *predictors* are the dominant stressor, not the noise.** Across every sweep the
  s1_Gauss and s2_Heavy columns stay close. Since $X$ is $t(3)$ in both scenarios, adding a
  variance-matched $t(3)$ *noise* on top changes little (mean over the DA cells FDR $0.092$ / $0.093$ and TPR
  $0.652$ / $0.655$), apart from TLARS at $\rho = 0.9$. The cost of the heavy-tailed predictors shows only against
  the fully-Gaussian Demo 03.
- **Heavy-tailed predictors cost some power.** The $\rho$ sweeps of Demo 03 and of this demo share
  $n$, $p$, $M$, $Q$, $s$, SNR, tFDR, the support placement, the seeds and the solver pool, and differ only in the
  $t(3)$ mixing of $X$ (plus the $t(3)$ noise of the s2_Heavy scenario). From $\rho = 0.4$ on the TPR here is
  lower than in Demo 03 in $30$ of the $48$ cells (Average linkage, every solver and both noise laws), by $0.05$ on
  average and by up to $0.24$ at $\rho = 0.9$. With Gaussian noise TLARS's FDR is not systematically looser at the
  same $\rho$ ($0.141$ against $0.127$ at $\rho = 0.8$, $0.231$ against $0.220$ at $\rho = 0.9$), while the
  heavy-tailed noise raises it to $0.191$ and $0.368$. The looser TLARS FDR on this demo's $Q$ sweep
  ($0.05\text{–}0.26$ against $0.04\text{–}0.13$ in Demo 03) is consistent with the higher base correlation,
  $\rho = 0.8$ against $0.7$ (Demo 03 gives $0.127$ at $\rho = 0.8$, inside this range).
- **Solver ranking is consistent** with the other block demos. **TOMP is the most robust** (highest
  TPR in $237$ and lowest FDR in $227$ of the $270$ cells), TAFS sits in between with its high-SNR power decline,
  and **TLARS is the most FDR-fragile** — it does not keep the FDR at the target at $\rho = 0.9$ and at $M = 20$,
  comes closest to it on the $Q$ sweep, and is the least conservative on the tFDR sweep (cannot reach low realized
  FDR).
- The failure modes are *safe*. Where the problem becomes too hard ($M \to 30$, $p \to n$), power
  collapses toward zero rather than FDR exploding.
- **Linkage** is a minor knob at this correlation level, while Complete or Average remain the safe defaults
  for the regimes (low $\rho$, large blocks) where it starts to matter.

---

## References

- Machkour, J., Muma, M., & Palomar, D. P., "The Terminating-Random Experiments Selector: Fast
  High-Dimensional Variable Selection with False Discovery Rate Control," 2024.
