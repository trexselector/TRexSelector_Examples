# Demo 06: DA-TRex+AKG (A Priori Known Groups) on Multi-Level Nested Data

Monte-Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
**a priori known groups (AKG)**, **DA-TRex+AKG**. The true group structure is supplied to the selector as a hard
**constraint** on its dependency tree (constrained sub-clustering), instead of letting hierarchical agglomerative
clustering (HAC) discover the structure from scratch. The data-generating process (DGP) is a three-level nested
latent-factor model with a non-exchangeable Toeplitz leaf layer.

Common setup:

- $n=300$, $p=1{,}000$, $s=10$, `Random` support,
- target false discovery rate (FDR) $\mathrm{tFDR}=0.2$, $K=20$ random experiments, $\mathrm{MC}=200$ per grid point,
- solvers TLARS / TAFS / TOMP plus TLARS_STAG (TLARS with the T-loop stagnation stop, see the
  [suite README](../README.md)),
- a signal-to-noise ratio (SNR) sweep $\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 1, 2, 5\rbrace$.

The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for TAFS/TOMP, `0` for TLARS), which the
[suite README](../README.md#da-trex-specific-concepts) explains. TAFS additionally runs with its adaptive
forward stepwise (AFS) shrinkage parameter `rho_afs = 0.3` (`0` for TLARS/TOMP), which is why the figures label it
`TAFS (rho = 0.3)`.

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

---

## Setup — the DA-TRex+AKG selector (constrained sub-clustering)

The known three-level hierarchy is passed via `da_ctrl.prior_groups`. The
`PRIOR_GROUPS` method treats these labels as **merge constraints**, not as deflation
neighbourhoods:

1. the **finest common refinement** of the supplied levels (here the groups of 10) partitions the
   variables — two variables can only ever share a deflation neighbourhood if they share a group
   on every level,
2. **HAC runs within each constraint group** (`hc_linkage`, correlation distance) — merges across
   group boundaries are structurally impossible,
3. the calibration **rho grid is data-driven**, with the pooled within-group dendrogram heights
   subsampled to `hc_grid_length` (default $\min(20, p) = 20$) grid points, terminated by the
   conservative $\rho = 1$ singleton anchor (every neighbourhood empty $\Rightarrow$ the paper's
   maximal penalty $\Psi = 1/2$ everywhere),
4. the binary-tree (BT) style occurrence deflation and 3D $(T, v, \rho)$ calibration (see
   [Demo 02](../demo_trex_da_02_mc_sim_ar1_blocks_plus_white/README.md) for the penalty formula)
   run unchanged on these tight within-group neighbourhoods.

**Why not use the raw groups as neighbourhoods?** That fails by design, because the nearest-partner penalty
$\Psi_j = 1/(2 - \min_{j' \in \mathrm{Gr}(j)} |\Phi_j - \Phi_{j'}|)$ presumes tight, near-exchangeable
neighbourhoods. Inside a 10/50/250-member group nearly every variable has *some*
member with an almost identical occurrence, so the denominator of $\Psi_j$ tends to $2$ uniformly and the shadow/active
ranking is left invariant.

**Relation to BT.** The method is exactly "BT, tightened by prior knowledge". It uses the same
machinery, but the tree can never merge across known group boundaries, so actives are never deflated against
unrelated variables. The figures label the method `TREX-DA+AKG: <solver>`.

## Setup — data generating process (`dgp_groups_toeplitz_leaf`)

Each predictor is a sum of nested latent factors plus a correlated leaf term,

```math
X_{i,j} = \sum_{x=1}^{L-1} \sqrt{\rho_x - \rho_{x+1}}\; f_{g_x(j)}
        + \sqrt{\rho_0 - \rho_1}\; u_{g_0(j),\,j}
        + \sqrt{1-\rho_0}\;\eta_{i,j},
```

where the coarser levels $x \geq 1$ use one standard-normal latent factor per group, and the finest
level ($x = 0$) uses a **Toeplitz-correlated leaf block** — within each finest group the leaf
variables $u_r$ satisfy $\mathrm{Cov}(u_r, u_s) = \phi^{|r-s|}$ with $\phi_{\text{leaf}} = 0.5$ —
so even the members of a finest-level group are *not* exchangeable.

- **Three nested grouping levels** over $p = 1{,}000$, with groups of $10$ on the finest level $x = 0$
  ($100$ groups), groups of $50$ on level $x = 1$ ($20$ groups) and groups of $250$ on level $x = 2$ ($4$ groups).
- **Cumulative correlation masses** (fine → coarse): $\rho = \lbrace0.55, 0.25, 0.10\rbrace$. The group of 250
  contributes $0.10$ of each variable's variance, the group of 50 another $0.15$ and the Toeplitz leaf of the group
  of 10 another $0.30$, while $0.45$ is idiosyncratic. Two members of the same group of 10 therefore correlate at
  $0.25 + 0.30 \cdot 0.5^{|r-s|}$, that is $0.25\text{–}0.40$, members of the same group of 50 but different groups of
  10 at $0.25$ and members of the same group of 250 but different groups of 50 at $0.10$.
- Support: $s = 10$ active variables drawn by the `Random` policy per trial, amplitude $3.0$ (the
  `SimConfig` default), and $y = X\beta + \varepsilon$ with
  $\sigma^2 = \widehat{\mathrm{Var}}(X\beta)/\mathrm{SNR}$.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_da/demo_trex_da_06_mc_sim_groups/demo_trex_da_06_mc_sim_groups
```

Afterwards, regenerate the figure from the comma-separated values (CSV) file with
[`generate_plots.sh`](generate_plots.sh).

---

## Output Files

Data tables are written to `simulation_results/data/`:

- `da_trex_mc_da_groups_toeplitz_leaf.txt` / `.csv`

The figure (`.png` and `.pdf`, plus an interactive Plotly `.html` page with `--plotly`) goes to
`simulation_results/plots/`.

---

## Results — SNR sweep

- **The greedy solvers keep the FDR below the target everywhere and win on power once the signal is clear**. TOMP's
  maximum FDR is $0.120$ (dropping to $0.03\text{–}0.04$ from $\mathrm{SNR}=2$ on) with a true positive rate (TPR) up
  to $0.968$. TAFS
  stays below the target at every grid point (max $0.182$) with TPR up to $0.972$. TAFS overtakes TLARS in TPR from
  $\mathrm{SNR}=1$ on, and TOMP overtakes it from $\mathrm{SNR}=2$ on. Below that, TLARS has the higher TPR ($0.364$
  against $0.348$ for TAFS and $0.252$ for TOMP at $\mathrm{SNR}=0.5$), bought with an FDR of $0.273$.
- **TLARS remains the outlier among the solvers**, with FDR $0.27\text{–}0.43$ from $\mathrm{SNR}=0.5$ on
  (vs. the $\mathrm{tFDR}=0.2$ target) and TPR $0.84\text{–}0.88$ from $\mathrm{SNR}=2$ on.
- **TLARS_STAG shows the same violation** ($0.28\text{–}0.45$ from $\mathrm{SNR}=0.5$ on) with the same power,
  although its T-loop stops after $4\text{–}5.5$ steps, where TLARS runs up to $13$. At $\mathrm{SNR}=2$ both
  T-loops are short ($4.5$ and $5.5$ steps) while the FDR stays above $0.4$, so the leak does not come from a long
  T-loop, which supports the structural explanation below.

![SNR sweep on multi-level prior-groups data](simulation_results/plots/da_trex_mc_da_groups_toeplitz_leaf_fdr_tpr.png)

---

## Interpretation — why does TLARS still fail although the groups are known?

With the constrained sub-clustering, the deflation operates on tight, data-driven neighbourhoods
inside the true groups — the structure the nearest-partner penalty

```math
\Psi_j = \frac{1}{2 - \min_{j' \in \mathrm{Gr}(j)} |\Phi_j - \Phi_{j'}|}
```

was designed for. What it *cannot* repair is the penalty's **pairwise symmetry**. It deflates a
shadow and its nearest neighbour (typically the true active) by the same factor, leaving their
*ranking* invariant. Whether the ranking is decided correctly is therefore up to the solver's
occurrence profile:

- **Greedy solvers thrive** at moderate within-group correlation ($0.25\text{–}0.40$ inside a group of 10, far from
  Demo 01's near-collinear $0.9$). Winner-take-all in-group competition reliably crowns the *true*
  active once the signal is clear. Their low FDR is consistent with shadows that finish near $\Phi = 0$ and never
  reach the voting threshold.
- **The least-angle regression (LARS) path distributes credit**. After an active enters, its group siblings still carry
  residual correlation with $y$ and collect *intermediate* occurrences — distinct from both the
  active's high $\Phi$ and the bulk at $\approx 0$, exactly the profile a symmetric pairwise
  penalty cannot separate. The dummy-calibrated estimate $\widehat{\mathrm{FDP}}$ of the false discovery
  proportion (FDP) cannot see them either (dummies are uncorrelated with $X$), so they are selected. The FDR stays
  above the target at every SNR from $0.5$ on ($0.27\text{–}0.43$), which is consistent with a structural leak.
  Shadows inherit signal through the shared group factors and rise together with the actives.
- Together with Demo 01 this brackets the design space. *Mutual deflation* handles the
  near-collinear regime (where LARS naturally produces ties, and the greedy solvers need the exchangeable
  tie-breaking), while *winner-take-all* handles the moderate-correlation regime (where
  LARS's graded credit-sharing defeats the deflation). TLARS on moderate multi-level correlation
  falls into the gap between the two mechanisms.

**Follow-ups worth running**:

- an *asymmetric* penalty (gap-to-leader instead of nearest-partner), which the constrained sub-clustering does not
  subsume,
- a sweep of the finest mass $\rho_0$ toward $0.9$, where TLARS should *recover* as the fine groups approach
  exchangeability and mutual deflation kicks in,
- per-trial occurrence histograms per solver, to verify the "intermediate shadow occurrence" picture directly.
