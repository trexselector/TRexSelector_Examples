# Demo 05: DA-TRex+BT (Binary-Tree Dependency-Aware T-Rex) on Heavy-Tailed Block + White-Noise Data

Monte-Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
the binary tree (BT) method, **DA-TRex+BT** (`DAMethod::BT`). The "combined effects" design embeds heavy-tailed
(multivariate $t_{\nu}$) first-order autoregressive (AR(1)) Toeplitz blocks in a larger design, padded with
independent and identically distributed (i.i.d.) $\text{Student-}t$ white-noise columns. It merges Demo 02's
white-noise dilution with Demo 04's heavy-tailed robustness study.

The demo sweeps the signal-to-noise ratio (SNR), $\rho$, the block size $Q$, the number of blocks $M$ and the target
false discovery rate (FDR), $\mathrm{tFDR}$. Each sweep runs across two noise scenarios (Gaussian vs. heavy-tailed
response noise) and the three hierarchical agglomerative clustering (HAC) linkage methods.

Common setup:

- $n=150$, $p_{\text{total}}=500$, amplitude $1.0$, $\nu=3$,
- $\mathrm{tFDR}=0.2$ (except in the target FDR (tFDR) sweep), $K=20$ random experiments, $\mathrm{MC}=200$ per grid
  point,
- solvers TLARS / TAFS / TOMP, plus TLARS_STAG (TLARS with the T-loop stagnation stop, see the
  [suite README](../README.md)).

The R and Python versions live in the folders of the same name
([R](../../../../../R/trex_selector_methods/ad/trex_da/demo_trex_da_05_mc_sim_ht_blocks_plus_white/),
[Python](../../../../../Python/trex_selector_methods/ad/trex_da/demo_trex_da_05_mc_sim_ht_blocks_plus_white/)).

The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for TAFS/TOMP, `0` for
TLARS), which the [suite README](../README.md#da-trex-specific-concepts) explains.
TAFS additionally runs with its adaptive forward stepwise (AFS) shrinkage parameter `rho_afs = 0.3`
(`0` for TLARS/TOMP), which is why the figures label it `TAFS (rho = 0.3)`.

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. Ranges below run over both noise scenarios and the
three linkages unless they name one.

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

## Setup — data generating process (`dgp_ht_block_white`)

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
**Heavy-tail behavior:** when a block draws $U_i^{(m)}$ near zero, *all* $Q$ variables of that block
explode simultaneously (within-block tail dependence), while the other blocks are unaffected —
extreme events are block-local. The remaining $p_{\text{white}} = p_{\text{total}} - M \cdot Q$
columns are i.i.d. $t_{\nu}$ white noise, so the full design is heavy-tailed but only the blocks are
correlated.

**Noise scenarios.** The response is $y = X\beta + \varepsilon$ with

- `s1_Gauss`: $\varepsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)$ — heavy-tailed
  design, Gaussian noise,
- `s2_Heavy`: $\varepsilon_i \stackrel{\text{iid}}{\sim} t_{\nu}$ (scaled) — heavy tails in *both*
  design and noise,

and $\sigma^2 = \widehat{\mathrm{Var}}(X\beta)/\mathrm{SNR}$ in both cases.

**Support (`OnePerBlock`).** One representative per heavy-tailed block, $s = M$, all actives in the
block part (amplitude $1.0$).

**Base parameters** (each sweep varies one dimension, ceteris paribus): $M=5$, $Q=5$
($p_{\text{ar}}=25$, $p_{\text{white}}=475$, $s=5$), $\rho=0.8$, $\nu=3$, $\mathrm{SNR}=2.0$,
seed $2026$.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_da/demo_trex_da_05_mc_sim_ht_blocks_plus_white/demo_trex_da_05_mc_sim_ht_blocks_plus_white
```

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh).

---

## Output Files

Data tables are written to `simulation_results/data/` (60 files = 30 scenario stems, one
`.txt`+`.csv` pair each):
`da_trex_mc_da_ht_blocks_plus_white_{snr,rho,Q,M,tFDR}_{s1_Gauss,s2_Heavy}_{Single,Complete,Average}.txt` / `.csv`.

Figures go to `simulation_results/plots/`: one FDR and true positive rate (TPR) overview (`.png` and `.pdf`, plus an
interactive Plotly `.html` page with `--plotly`) per sweep × scenario × linkage, one linkage-comparison grid per
sweep × scenario, and one **Gaussian-vs-heavy scenario grid** per sweep (at Average linkage) — the five scenario
grids, this demo's core exhibits, are embedded below.

---

## Part 1 — SNR sweep ($\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$)

- **Gaussian noise keeps the FDR near or below the target.** FDR peaks at $0.22$ (TOMP at $\mathrm{SNR}=0.5$,
  Complete linkage), and four cells at $\mathrm{SNR}=0.5$ end slightly above $\mathrm{tFDR}=0.2$, none by more than
  two standard errors.
- **Heavy-tailed noise pushes FDR toward the target** — up to $0.24$ (TLARS_STAG at $\mathrm{SNR}=0.5$, Complete
  linkage), with 14 cells slightly above it at $\mathrm{SNR} \le 0.6$, again none by more than two standard errors.
  Heavy noise costs no power.
- From $\mathrm{SNR}=2$ on TPR depends little on the scenario: TOMP $0.89\text{–}0.98$, TAFS $0.76\text{–}0.90$,
  TLARS $0.74\text{–}0.82$.

![SNR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_snr_scenario_grid.png)

---

## Part 2 — $\rho$ sweep ($\rho \in \lbrace0.0, 0.1, \ldots, 0.9\rbrace$)

- FDR rises with $\rho$ in both scenarios. Under Gaussian noise it stays below the target (at most $0.127$, TOMP
  under Complete linkage at $\rho = 0.9$). Under heavy-tailed noise TAFS ends above it at $\rho = 0.9$ under every
  linkage ($0.22\text{–}0.26$) and TOMP touches it ($0.203$, Average linkage), none by more than two standard errors.
- TPR holds up well to $\rho = 0.8$ (TOMP $0.91\text{–}0.94$) and drops at $\rho = 0.9$
  (TOMP $0.76\text{–}0.83$, TAFS $0.66\text{–}0.70$, TLARS $0.58\text{–}0.63$) — the usual strong-correlation power
  cost, essentially identical across noise scenarios. At $\rho \le 0.4$ Single linkage costs power ($0.16\text{–}0.35$
  below the Complete/Average mean), as in Demo 03.

![rho sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_rho_scenario_grid.png)

---

## Part 3 — Block-size $Q$ sweep ($Q \in \lbrace5, 10, \ldots, 50\rbrace$)

The block part grows as $p_{\text{ar}} = 5Q$, while the white padding shrinks as $p_{\text{white}} = 500 - 5Q$.

- TPR is remarkably flat in $Q$ (TOMP $0.84\text{–}0.98$, TAFS $0.78\text{–}0.94$, TLARS $0.66\text{–}0.84$ over both
  scenarios and all linkages) — growing the correlated blocks inside a fixed $p_{\text{total}}$ barely affects
  power here.
- FDR: TLARS and TLARS_STAG come closest to the target and touch it in three cells ($0.204$ under Gaussian noise at
  $Q = 50$, $0.208$ and $0.217$ under heavy noise at $Q = 40$).

![Q sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_Q_scenario_grid.png)

---

## Part 4 — Number-of-blocks $M$ sweep ($M \in \lbrace1, 3, 5, 10, 15, 20, 30\rbrace$, $s = M$)

- The power collapse hits **earlier and harder than in the Gaussian demos 02/03**. TPR is already
  down to $\leq 0.09$ at $M=20$ and $\leq 0.04$ at $M=30$ (vs. $0.12\text{–}0.21$ at $M=20$ in Demo 03) —
  spreading a fixed signal budget over many *heavy-tailed* blocks at $n=150$ is the hardest setting
  in this suite.
- During the collapse the realized FDR drifts over the target in 31 cells at $M = 10\text{–}30$, for all four
  solvers and most often for TLARS and TLARS_STAG (up to $0.34$ at $M = 20$), none by more than two standard errors
  — with almost nothing selected, a single false discovery dominates the false discovery proportion (FDP) ratio, so
  these cells are high-variance.
- The $M=1$ corner separates the solvers sharply. TOMP finds the lone signal essentially always
  (TPR $0.96\text{–}1.00$), TLARS in $0.72\text{–}0.88$ of the runs, TAFS almost never ($\le 0.04$) — the same
  TAFS single-signal failure seen in Demos 02 and 03.

![M sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_M_scenario_grid.png)

---

## Part 5 — tFDR sweep ($\mathrm{tFDR} \in \lbrace0.05, 0.10, \ldots, 0.50\rbrace$)

- Realized FDR **tracks at or below the target across the whole range** (the identity line is the
  reference in these panels). The only excess beyond $0.005$ is a small $+0.009$ overshoot of TAFS at the strictest
  target ($\mathrm{tFDR}=0.05$) under Gaussian noise (Complete and Average linkage).
- The selector grows increasingly *conservative* as the target loosens — at $\mathrm{tFDR}=0.5$
  TOMP realizes only $0.07\text{–}0.23$ — while TOMP's TPR saturates around $0.9$ from
  $\mathrm{tFDR}\approx 0.2$ on ($0.87\text{–}0.97$), so loosening the target beyond that buys little power.

![tFDR sweep, Gaussian vs heavy-tailed noise](simulation_results/plots/da_trex_mc_da_ht_blocks_plus_white_tFDR_scenario_grid.png)

---

## TLARS_STAG

TLARS_STAG (TLARS with the T-loop stagnation stop) matches TLARS within MC noise in every sweep, with mean changes
below $0.001$ in FDR and TPR. The largest single-cell difference is $+0.124$ in FDR at $M = 20$ (Gaussian noise,
Average linkage), a collapse cell where both T-loops stop early ($5.1$ steps for TLARS_STAG against $3.7$ for TLARS)
and almost nothing is selected, which is MC noise. Its T-loop stops after at most $7.4$ steps on average, where TLARS
runs to a median of $10$ and up to $38$ steps.

---

## Interpretation

- Read as the "combined effects" check against **Demo 03** (Gaussian, no white noise), **Demo 02**
  (Gaussian, with white noise), and **Demo 04** (heavy-tailed, no white noise). The white-noise
  padding again *helps* FDR control (in the Gaussian scenario the mean FDR over the DA cells is $0.079$ here against
  $0.092$ in Demo 04, mostly through TLARS with $0.089$ against $0.127$, while TOMP runs higher here, $0.062$ against
  $0.045$), although Demo 04 also has far fewer variables ($p = 25$ against $500$), so the gap is not due to the
  padding alone. Heavy-tailed *response* noise is what pushes cells to the target (mean $0.120$ against $0.079$) —
  the two effects partially offset.
- Heavy tails cost no power. Their price is paid in FDR, which moves toward the target in the `s2_Heavy`
  scenario. Cells above the target appear during the $M$-collapse, at $\mathrm{SNR} = 0.5\text{–}0.6$, for TAFS at
  $\rho = 0.9$ under heavy noise and as a touch at $Q = 40\text{–}50$, none by more than two standard errors.
- Solver ranking matches the block-design pattern: **TOMP strongest** in power (highest TPR in $222$ of the $264$
  cells, lowest FDR in $111$), TLARS weakest in power and with the most cells above the target ($17$, as
  TLARS_STAG, against $16$ for TAFS and $8$ for TOMP), TAFS in between but unusable in the single-signal corner.
