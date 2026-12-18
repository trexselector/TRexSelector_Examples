# Demo 07: DA-TRex+NN (Nearest-Neighbor Dependency-Aware T-Rex) on Banded Data + AR(1) Method-Mismatch Study

Monte-Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
the nearest-neighbor (NN) method, **DA-TRex+NN** (`DAMethod::NN`). It runs on banded moving-average (MA($\kappa$))
data, the correctly-specified case, plus a **method-mismatch stress test** that applies the same NN correction to
first-order autoregressive (AR(1)) data.

Common setup:

- $n=300$, $p=1{,}000$, $s=10$, amplitude $3.0$,
- target false discovery rate (FDR) $\mathrm{tFDR}=0.2$, $K=20$ random experiments, $\mathrm{MC}=200$ per grid point,
- solvers TLARS / TAFS / TOMP, plus TLARS_STAG (TLARS with the T-loop stagnation stop, see the
  [suite README](../README.md)),
- Part 1 additionally runs the classical no-DA T-Rex baseline.

The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for TAFS/TOMP, `0` for TLARS), which the
[suite README](../README.md#da-trex-specific-concepts) explains.
TAFS additionally runs with its adaptive forward stepwise (AFS) shrinkage parameter `rho_afs = 0.3`
(`0` for TLARS/TOMP), which is why the figures label it `TAFS (rho = 0.3)`.

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

---

## Setup — the DA-TRex+NN selector

The DA-TRex+NN selector deflates each variable's ordinary relative occurrence $\Phi_{T,L}(j)$ by a penalty
built from its most similar competitor within a group of correlated variables,

```math
\Phi^{\mathrm{NN}}_{T,L}(j, \rho_{\text{thr}}) := \Psi^{\mathrm{NN}}_{T,L}(j, \rho_{\text{thr}}) \cdot \Phi_{T,L}(j),
\qquad
\Psi^{\mathrm{NN}}_{T,L}(j, \rho_{\text{thr}}) :=
\begin{cases}
\displaystyle \frac{1}{2 - \underset{j' \in \mathrm{Gr}(j, \rho_{\text{thr}})}{\min}
  \left| \Phi_{T,L}(j) - \Phi_{T,L}(j') \right|}\,,
& \mathrm{Gr}(j, \rho_{\text{thr}}) \neq \emptyset \\[10pt]
\displaystyle 1/2, & \mathrm{Gr}(j, \rho_{\text{thr}}) = \emptyset
\end{cases}
```

with the **NN group design**, in which every variable correlated with $j$ beyond a threshold joins its group,

```math
\mathrm{Gr}(j, \rho_{\text{thr}}) := \left\{ j' \in \{1, \ldots, p\} \setminus \{j\} :
\left|\mathrm{corr}(\boldsymbol{x}_j, \boldsymbol{x}_{j'})\right| \geq \rho_{\text{thr}} \right\}.
```

Unlike the `BT` (binary-tree) design, these groups may overlap arbitrarily. A true active whose group members
all carry clearly *lower* occurrences keeps $\Psi \approx 1$ (no penalty), while a collinear shadow whose occurrence
resembles its group's leader is deflated toward $1/2$. Selection then thresholds
$\widehat{\mathcal{A}} = \lbrace j : \Phi_{T,L}^{\mathrm{NN}}(j, \rho_{\text{thr}}) > v \rbrace$ as usual.

## Setup — data generating processes

**NN / MA($\kappa$) model (Parts 1–2, `dgp_nn`).** The $j$-th predictor is a causal convolution of independent and
identically distributed (i.i.d.) standard-normal innovations $\eta$ across columns (a finite-impulse-response filter of
length $\kappa+1$),

```math
X_{i,j} = \sum_{l=0}^{\kappa} \theta_l\, \eta_{i,j+l},
\qquad
\theta_l = c\,\rho^{\,l},
\qquad
c = \Bigl(\textstyle\sum_{m=0}^{\kappa} \rho^{2m}\Bigr)^{-1/2},
```

i.e. the coefficients follow a geometric path with common ratio $\rho$ and are normalized to unit variance.
The resulting covariance is **banded Toeplitz**: for column distance $d = |j-k| \leq \kappa$,

```math
\Sigma_{jk} = c^2 \rho^{d} \sum_{l=0}^{\kappa-d} \rho^{2l},
\qquad
\Sigma_{jk} = 0 \;\text{ for } |j-k| > \kappa,
```

so correlation decays roughly geometrically *inside* the band and **cuts off exactly at bandwidth $\kappa$** —
the hallmark difference to AR(1), whose correlation never truly vanishes. (Note that "nearest-neighbor" classically
refers to a banded *precision* matrix. The MA($\kappa$) model instead has a banded *covariance* and a dense
precision. $\rho$ here is the common ratio of the filter, not the lag-1 autocorrelation, although for
$\kappa \gg 1$ the correlation at distance $d$ approaches $\rho^d$.)

**AR(1) model (Part 3, `dgp_ar1` — same data-generating process (DGP) as Demo 01).**

```math
X_{i,j} = \rho\, X_{i,j-1} + \sqrt{1-\rho^2}\; \eta_{i,j},
\qquad
\Sigma_{jk} = \rho^{|j-k|},
```

geometrically decaying but *unbanded* correlation — deliberately mismatched to the NN correction's finite-range
group design.

**Linear model and signal-to-noise ratio (SNR) control.** Each trial draws $y = X\beta + \varepsilon$ with
$\varepsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)$ and
$\sigma^2 = \widehat{\mathrm{Var}}(X\beta)/\mathrm{SNR}$. The $s=10$ active coefficients (amplitude $3.0$) are
placed by two support policies:

- **CappedSpread**: deterministic even spacing, $\text{gap} = \min(\lfloor p/s \rfloor, \text{max\_gap}=20)$,
  i.e. support $\lbrace1, 21, 41, \ldots, 181\rbrace$ — fixed across trials,
- **Random**: drawn uniformly without replacement, redrawn each trial.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_da/demo_trex_da_07_mc_sim_nn/demo_trex_da_07_mc_sim_nn
```

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh).

---

## Output Files

Data tables are written to `simulation_results/data/` (`.txt` pretty-printed, `.csv` tidy long format):

- `da_trex_mc_da_nn_snr_capped.txt` / `.csv`, `da_trex_mc_da_nn_snr_random.txt` / `.csv` (Part 1)
- `da_trex_mc_da_nn_kappa_rho.txt` / `.csv` (Part 2, two-support 2D schema)
- `da_trex_mc_da_nn_ar_snr_rho.txt` / `.csv` (Part 3, two-support 2D schema)

Figures (`.png` and `.pdf`, plus uncommitted interactive `.html` pages with `./generate_plots.sh --plotly`) go to
`simulation_results/plots/`, and the 2D CSVs are rendered by the plotter's `sweep2d` mode.

---

## Part 1 — SNR sweep on NN data ($\kappa = 3$, $\rho = 0.7$)

DA-TRex+NN vs. base T-Rex over $\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 1, 2, 5\rbrace$, CappedSpread vs. Random support:

- All four DA solvers stay below $\mathrm{tFDR}=0.2$ at every SNR (worst cell $0.122$, DA-TLARS at
  $\mathrm{SNR}=5$, CappedSpread), while base T-Rex TLARS does not keep the FDR at the target from $\mathrm{SNR}=0.5$
  on with CappedSpread and from $\mathrm{SNR}=1$ on with Random support (FDR $0.202\text{–}0.262$). Base TLARS_STAG
  behaves the same from $\mathrm{SNR}=1$ on ($0.210\text{–}0.256$), and base TAFS stays below the target (at most
  $0.180$, at $\mathrm{SNR}=0.5$ with CappedSpread).
- From $\mathrm{SNR}=2$ on, the DA cost in true positive rate (TPR) is modest and concentrates in DA-TLARS (e.g.
  $0.84\text{–}0.88$ vs. base $1.00$ at $\mathrm{SNR}=2$), while DA-TAFS/TOMP reach $0.93\text{–}1.00$. Below
  that the cost is larger (at $\mathrm{SNR}=1$ DA-TLARS $0.62\text{–}0.64$ vs. base $0.87$, and at
  $\mathrm{SNR}=0.5$ all DA rows stay at $0.08\text{–}0.15$ vs. base $0.36\text{–}0.49$).
- DA-TLARS runs its T-loop almost to the cap ($T \approx 125\text{–}150$ of $150$), and TLARS' path then selects so
  many columns that some of them become linearly dependent, which the console reports as `collinear; dropped`.
  TLARS_STAG stops after about $8$ steps with nearly the same FDR and TPR (within $0.03$ and $0.06$ per cell).
- The two support placements behave alike, and the DA rows differ between them by at most $0.07$ in TPR and $0.06$
  in FDR. With a hard correlation cutoff at $\kappa=3$, the CappedSpread actives (spacing 20) sit far outside each
  other's bands, and Random placements put a pair of actives within $\kappa$ of each other in only about a quarter
  of the trials.

![SNR sweep by support placement](simulation_results/plots/da_trex_mc_da_nn_snr_support_grid.png)

---

## Part 2 — 2D $\kappa \times \rho$ sweep on NN data ($\mathrm{SNR} = 2$)

Per-solver TPR/FDR heatmaps over $\kappa \in \lbrace1,2,3,5,7,10,15\rbrace$ (band width) $\times$
$\rho \in \lbrace0.1, 0.3, 0.5, 0.7, 0.8, 0.9\rbrace$ (filter common ratio). FDR cells above the target are outlined in
cyan.

- **The FDR stays at or below the target almost everywhere**. The excesses lie in the top-right corner
  ($\rho = 0.9$ *and* $\kappa \geq 7$, plus TLARS_STAG at $\kappa = 10$, $\rho = 0.8$ with $0.204$), where the
  effective correlation neighborhood is both wide and strong. TLARS is hit hardest ($0.401$ at $\kappa=15$,
  $\rho=0.9$, CappedSpread), TAFS exceeds the target once per placement ($0.207$ and $0.217$), and TOMP stays at or
  below it with CappedSpread (at most $0.177$) and exceeds it once with Random support ($0.216$ at $\kappa=15$,
  $\rho=0.9$).
- From $\kappa = 7$ on, the groups grow with $\kappa$ and residual shadow discoveries accumulate — the NN analogue
  of Demo 01's gap-vs-window story, but entering through the band width rather than the support spacing.
- **TPR degrades gracefully** toward the same corner, down to $0.57\text{–}0.70$ for every solver at $\kappa = 15$,
  $\rho = 0.9$, and stays at or above $0.868$ for $\rho \leq 0.5$.
- TLARS_STAG gives the same heatmaps as TLARS (mean FDR and TPR changes below $0.005$).

![kappa x rho, CappedSpread support](simulation_results/plots/da_trex_mc_da_nn_kappa_rho_capped.png)

![kappa x rho, Random support](simulation_results/plots/da_trex_mc_da_nn_kappa_rho_random.png)

---

## Part 3 — 2D SNR $\times$ $\rho$ sweep on AR(1) data (method mismatch)

The same DA-TRex+NN selector applied to AR(1) data over $\mathrm{SNR} \in \lbrace0.1, \ldots, 5\rbrace$ $\times$
$\rho \in \lbrace0.1, \ldots, 0.9\rbrace$:

- **Up to $\rho \approx 0.7$ the mismatch is benign**. FDR stays at or below target for all solvers and SNRs
  (worst cell $0.161$) — the NN groups capture enough of the (rapidly decaying) AR(1) neighborhood to deflate the
  nearby shadows.
- **At $\rho = 0.8\text{–}0.9$ the FDR rises far above the target** (up to $0.673$ for TLARS at $\mathrm{SNR}=0.5$,
  $\rho=0.9$, CappedSpread). AR(1) correlation beyond the effective NN window leaks through as false discoveries,
  exactly the failure mode the finite-range group design cannot see (a plausible reading the data do not test
  directly). TOMP is again the most robust ($8$ cells above the target against $9$ for TAFS, $17$ for TLARS_STAG and
  $18$ for TLARS) but does not keep the FDR at the target at $\rho = 0.8\text{–}0.9$ either (up to $0.537$).
  TLARS_STAG exceeds the target in the same cells as TLARS but one.
- Read this against **Demo 01** (same AR(1) data, correctly-specified `AR1` correction, with the FDR at or below the
  target over the full $\rho$ grid). The gap between the two quantifies the price of the wrong dependency model —
  negligible at moderate correlation, large in the strong-correlation regime.

![SNR x rho on AR(1) data, CappedSpread support](simulation_results/plots/da_trex_mc_da_nn_ar_snr_rho_capped.png)

![SNR x rho on AR(1) data, Random support](simulation_results/plots/da_trex_mc_da_nn_ar_snr_rho_random.png)
