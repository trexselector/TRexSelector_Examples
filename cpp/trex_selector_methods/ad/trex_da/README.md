# DA-TRex: Dependency-Aware T-Rex Demonstration Suite

## Overview

This folder contains the C++ demos of the dependency-aware Terminating-Random Experiments (T-Rex) selector
(DA-TRex). DA-TRex extends the T-Rex selector with a dependency-aware (DA) correction for correlated design matrices.
The classical T-Rex selector (see [../trex_core/](../trex_core/README.md)) assumes exchangeable, weakly correlated
predictors. DA-TRex models the correlation among nearby or grouped variables, so that a single true signal does not
get "smeared" into false discoveries among its correlated neighbors.

The demos cover five dependency structures, each with its matching DA method:

- **first-order autoregressive (AR(1))** correlation with Toeplitz decay (`AR1`),
- **equicorrelation** (`EQUI`),
- **banded nearest-neighbor (NN)** correlation (`NN`),
- **blocks found by a binary tree (BT)**, the dendrogram of a hierarchical agglomerative clustering (HAC) (`BT`),
- **a priori known groups** on several levels (`PRIOR_GROUPS`).

---

## What this folder covers

- **AR(1) Toeplitz correlation** (Demo 01): the classical case DA-TRex was designed for. The correlation decays
  geometrically with the column distance.
- **Block-diagonal AR(1) designs**, with and without appended white-noise columns (Demos 03 and 02), using BT
  aggregation with a sweep over HAC linkage methods.
- **Heavy-tailed (Student-t) block designs** (Demos 04–05): testing DA-TRex robustness when predictors and/or noise
  depart from Gaussianity.
- **Multi-level nested group structures** (Demo 06): three-level hierarchical latent factors with a non-exchangeable
  Toeplitz leaf layer.
- **Banded NN correlation** plus a **method-mismatch stress test** (Demo 07: NN data, and the NN
  correction applied to AR(1) data).
- **Equicorrelation** (Demo 08): compound-symmetry correlation via a single shared latent factor.
- **Thread speed-up** (Demo 09): which thread option of the DA selector parallelizes what, on the Demo 02 design.

A correctness diagnostic compares the BT clustering pipeline step by step against an R reference implementation. It
lives in the test suite of the [TRexSelector library](https://github.com/trexselector/TRexSelector)
(`cpp/tests/validation/trex_selector_methods/ad/trex_da/`), not in this demo suite. It compares C++ and R dendrogram
heights, group memberships and selection results on one fixed dataset and measures no error rates.

---

## Statistical model and notation

DA-TRex uses the same Gaussian linear model as the classical T-Rex selector,

```math
\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon},
\qquad
\boldsymbol{\varepsilon} \sim \mathcal{N}(0, \sigma^2 \boldsymbol{I}_n),
```

but $\boldsymbol{X}$'s columns are no longer (close to) exchangeable — they follow one of several explicit dependency
structures:

- **AR(1) / Toeplitz**: $\Sigma_{jk} = \rho^{|j-k|}$, built via the recursion
  $X_{i,j} = \rho X_{i,j-1} + \sqrt{1-\rho^2}\,\eta_{i,j}$.
- **Equicorrelated**: $X_{i,j} = \sqrt{\rho}\, f_i + \sqrt{1-\rho}\,\eta_{i,j}$, a single shared latent factor $f_i$
  across all columns.
- **Banded / moving-average (MA($\kappa$))**: $X_{i,j} = \sum_{l=0}^{\kappa} \theta_l\, \eta_{i,j+l}$, with
  $\theta_l \propto \rho^l$ normalized to unit variance — only the $\kappa$ nearest neighboring columns are correlated.
- **BT / two-level block**, requiring $\rho_{\text{within}} > \rho_{\text{between}}$:

```math
X_{i,j} = \sqrt{\rho_{\text{between}}}\, f_0 + \sqrt{\rho_{\text{within}} - \rho_{\text{between}}}\, f_{\text{block}(j)} + \sqrt{1-\rho_{\text{within}}}\,\eta_{i,j}
```

- **Multi-level nested groups**:
  $X_{i,j} = \sum_{x} \sqrt{\rho_x - \rho_{x+1}}\, f_{g_x(j)} + \sqrt{1-\rho_0}\,\eta_{i,j}$, with strictly decreasing
  $\rho$ levels from fine to coarse groupings.

Signal-to-noise ratio (SNR) follows the same convention as elsewhere:
$\mathrm{SNR} = \mathrm{Var}(\boldsymbol{X}\boldsymbol{\beta})/\mathrm{Var}(\boldsymbol{\varepsilon})$.

---

## DA-TRex specific concepts

- **`DAMethod`** — the dependency-correction strategy: `AR1`, `EQUI`, `NN`, `BT`. Each targets the matching correlation
  structure above, and DA-TRex uses this structure to widen or narrow the "correction window" around each candidate
  variable when accumulating dummy-based voting evidence.
- **BT linkage method** (`hac::LinkageMethod`) — for the `BT` method, variables are grouped via hierarchical
  agglomerative clustering, and several demos sweep **Single**, **Complete**, and **Average** linkage to study
  sensitivity to this choice.
- **Support placement policies** (`SupportPolicy`):
  - `CappedSpread`: deterministic, evenly spaced with a capped gap, to probe how the spacing interacts with a
    correction window,
  - `Random`: redrawn per trial,
  - `Clustered`: stochastic small groups,
  - `OnePerBlock`: one active variable per block, the natural choice for a block-structured data-generating process
    (DGP).
- **Base T-Rex comparison row**: several demos also run the *classical* T-Rex selector (no DA correction) side by side
  with DA-TRex on the same correlated data. The pair shows the gain in false discovery rate (FDR) control and the cost
  in true positive rate (TPR) of the DA correction.
- **Exchangeable tie-breaking for greedy solvers** (`exch_tie_alpha`): the DA deflation
  $\delta_j = 2 - \min_k |\Phi_j - \Phi_k|$ suppresses collinear shadows only when exchangeable cluster members end up
  with *similar occurrence values within a trial*.
  - Path solvers of the least-angle regression (LARS) type produce that spread naturally.
  - Greedy solvers (TOMP/TAFS) are winner-take-all. The in-sample cluster winner is a deterministic function of
    $(X, y)$, so the deflation degenerates to the identity, and shadows that beat their active in-sample survive as
    false positives. The realized FDR then approaches the intrinsic shadow-win rate, e.g. $\approx 34\,\%$ per cluster
    at $\rho = 0.9$, above the target FDR (tFDR) of $\mathrm{tFDR} = 0.2$.
  - `default_solvers()` therefore sets `exch_tie_alpha = 0.25` for TAFS/TOMP. Statistically indistinguishable top
    candidates within highly correlated clusters are then picked uniformly at random per random experiment, which
    restores the occurrence spread the DA correction relies on. TLARS keeps `0` (not needed).
  - The DA selector of the library applies the same band of 0.25 to greedy solvers by default
    (`exch_tie_alpha = -1`), and path solvers ignore it. The class comment in
    [trex_da.hpp](https://github.com/trexselector/TRexSelector/blob/main/cpp/src/trex_selector_methods/ad/trex_da/trex_da.hpp)
    gives the validation.
- **TAFS' adaptive forward stepwise (AFS) shrinkage parameter** (`rho_afs = 0.3`): `default_solvers()` runs TAFS with
  `rho_afs = 0.3`, the shrinkage step of AFS (`1` is plain forward stepwise), while TLARS and TOMP take `0`
  (unused).
  - The value is a defining part of the method rather than an incidental tuning knob, so the plotting module labels
    every legend entry `TAFS (rho = 0.3)`.
  - The label comes from `TAFS_RHO` in `trex_da_plt_utils.py`, which has to match `default_solvers()` in
    `trex_da_sim_common.hpp`.
  - The comma-separated values (CSV) files keep the raw `TREX-DA...: TAFS` label of the demo binaries, so the label is
    applied at plot time and needs no re-run.
- **TLARS_STAG, TLARS with the stagnation stop**: `default_solvers()` runs TLARS without the T-loop stagnation stop,
  because its monotone path needs none, and in correlated designs its T-loop then often runs far, up to the cap of
  $T = 150$. The fourth pool entry TLARS_STAG is the same TLARS with the stop on (window 7), on the same data and seeds.
  In every demo it matches TLARS within Monte Carlo (MC) noise (averaged over a demo's DA cells, the TPR changes by at
  most $0.005$ and the FDR by at most $+0.015$, the latter in Demo 06). It ends above the target about as often as
  TLARS ($83$ against $82$ DA cells over all demos), e.g. in demo 04 in $33$ cells for both and in $3$ cells more than
  two standard errors above it for both. Its T-loop stops after at most $8$ steps on average in the DA rows. The
  figures draw it dashed in TLARS' colour. A single solver can be rerun with `TREX_SOLVERS=TLARS_STAG` and merged into
  the tables with [merge_result_files.py](merge_result_files.py).

---

## Statistical targets

Same FDR/TPR definitions as throughout this project:

```math
\mathrm{FDR}
=
\mathbb{E}
\left[
\frac{|\widehat{\mathcal{A}} \setminus \mathcal{A}|}
{\max\{1, |\widehat{\mathcal{A}}|\}}
\right],
\qquad
\mathrm{TPR}
=
\mathbb{E}
\left[
\frac{|\mathcal{A} \cap \widehat{\mathcal{A}}|}
{\max\{1, |\mathcal{A}|\}}
\right].
```

---

## Start here

1. **Demo 01 — AR(1)**: the foundational scenario, with a direct DA-TRex vs. base-T-Rex comparison and a "gap ×
   rho" sweep that shows when correlated neighbors start hurting the classical selector.
2. **Demo 03 — BT on block AR(1)**: introduces the `BT` method and the HAC linkage sweep on a clean block-diagonal
   design.
3. **Demo 06 — Prior groups**: the most structurally rich DGP (three nested levels of correlation).

---

## Demo descriptions

| # | Name | DA Method | DGP | Key parameters | Status |
| --- | --- | --- | --- | --- | --- |
| **01** | [AR(1)](demo_trex_da_01_mc_sim_ar1/README.md) | `AR1` | `dgp_ar1` | $n=300,p=1{,}000,s=10,\rho=0.7$, with SNR & $\rho$ sweeps + 2D gap × $\rho$ | Results committed |
| **02** | [BT + white noise](demo_trex_da_02_mc_sim_ar1_blocks_plus_white/README.md) | `BT` | `dgp_ar1_block_white` | $n=300,p_{\text{total}}=1{,}000,M=5,Q=5(p_{ar}=25),\rho=0.7$, with linkage × {SNR, $\rho$,Q,M} sweeps | Results committed |
| **03** | [BT](demo_trex_da_03_mc_sim_ar1_blocks/README.md) | `BT` | `dgp_ar1_block` | $n=150,M=5,Q=5(p=25,s=5),\rho=0.7$, with linkage × {SNR, $\rho$,Q,M} sweeps | Results committed |
| **04** | [BT, heavy-tailed](demo_trex_da_04_mc_sim_ht_blocks/README.md) | `BT` | `dgp_block_toeplitz_hvt` | $n=150,M=5,Q=5,\rho=0.8,\nu=3$, with Gauss/Heavy × linkage × {SNR, $\rho$, Q, M,tFDR} | Results committed |
| **05** | [BT, heavy-tailed + white](demo_trex_da_05_mc_sim_ht_blocks_plus_white/README.md) | `BT` | `dgp_ht_block_white` | $n=150,p_{\text{total}}=500,M=5,Q=5,\rho=0.8,\nu=3$, with Gauss/Heavy × linkage × {SNR, $\rho$, Q, M,tFDR} | Results committed |
| **06** | [Prior groups (AKG)](demo_trex_da_06_mc_sim_groups/README.md) | `PRIOR_GROUPS` (a priori known groups) | `dgp_groups_toeplitz_leaf` | $n=300,p=1{,}000,s=10$, with 3-level groups $\lbrace10,50,250\rbrace$, $\rho=\lbrace0.55,0.25,0.10\rbrace$, $\phi=0.5$ | Results committed |
| **07** | [NN + mismatch test](demo_trex_da_07_mc_sim_nn/README.md) | `NN` | `dgp_nn`, `dgp_ar1` | $n=300,p=1{,}000,\kappa=3,\rho=0.7$, with SNR sweep + 2D $\kappa\times\rho$ + 2D SNR × $\rho$ on AR(1) data (NN misspecified) | Results committed |
| **08** | [Equi](demo_trex_da_08_mc_sim_equi_and_bt/README.md) | `EQUI` | `dgp_equi` | $n=300,p=1{,}000,s=10$, with $\rho$ sweep × SNR $\in\lbrace0.5,1,2,5\rbrace$ | Results committed |
| **09** | [Thread speed-up](demo_trex_da_09_thread_speedup/README.md) | `BT` | `dgp_ar1_block_white` | $n=300,p_{\text{total}}=1{,}000,M=5,Q=5,\rho=0.7$, SNR = 2, one selection serially and with each thread option at 4 and 8 threads, 24 trials on 1, 4 and 8 workers | Results committed |

---

## Folder contents

```txt
trex_da/
  ├── README.md
  ├── CMakeLists.txt
  ├── dgp_generators.hpp
  ├── trex_da_sim_common.hpp            <- shared MC / output helpers (C++)
  ├── trex_da_plt_utils.py              <- shared plotting module (all DA demos)
  ├── merge_result_files.py             <- adds a TREX_SOLVERS selection run to the full tables
  ├── demo_trex_da_01_mc_sim_ar1/
  ├── demo_trex_da_02_mc_sim_ar1_blocks_plus_white/
  ├── demo_trex_da_03_mc_sim_ar1_blocks/
  ├── demo_trex_da_04_mc_sim_ht_blocks/
  ├── demo_trex_da_05_mc_sim_ht_blocks_plus_white/
  ├── demo_trex_da_06_mc_sim_groups/
  ├── demo_trex_da_07_mc_sim_nn/
  ├── demo_trex_da_08_mc_sim_equi_and_bt/
  └── demo_trex_da_09_thread_speedup/
```

Each demo subfolder holds its `.cpp` file, a `README.md`, a `generate_plots.sh` and a `simulation_results/` folder.
That folder splits into `data/`, the `.txt` and `.csv` files the demo binary writes, and `plots/`, the figures rendered
from those CSV files. Demo 09 has no `generate_plots.sh` and no `plots/`.

---

## What to expect

Demos 01–08 ship with committed results, and a consistent pattern emerges. The numbers below come from reduced runs
of demos 01–08 with 25 MC trials per grid point, on library commit `f4424a5f` for demos 01 and 03–08 and on
`a4c623c8` for demo 02 (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of these demos is 200. The timings
of Demo 09 come from a run on library commit `a4c623c8` on an idle machine with 8 performance cores.

- DA-TRex keeps the FDR much closer to the target than the classical (no-DA) T-Rex selector on the same correlated
  data. In Demo 01 at $\mathrm{SNR}=2.0$, for example, DA-TRex achieves $\mathrm{FDR}\approx0.03\text{–}0.06$ against
  $\mathrm{FDR}\approx0.28$ for base T-Rex TLARS.
- The correction costs some TPR, most around $\mathrm{SNR} = 1$ and under `Random` support.
- With exchangeable tie-breaking (see *DA-TRex specific concepts* above), Demo 01's DA rows keep the FDR at or below the
  target for **all four solvers across the full $\rho$ sweep and both support placements** (the gap × $\rho$ study has
  two cells just above it, within MC noise). This includes the greedy-solver cells at $\rho=0.9$ with power, where
  the greedy DA solvers also retain *more* power than DA-TLARS.
- With $975$ white-noise columns, Demo 02 keeps the FDR far below its stricter target of $0.1$ outside the $M$
  stress sweep (at most $0.053$). Single linkage costs power where the block structure is weak or large (TPR
  $0.58\text{–}0.68$ at $\rho \leq 0.1$ against $0.96\text{–}0.98$ for Complete and Average linkage).
- Heavy-tailed predictors cost some power (Demo 04 against the Gaussian Demo 03 at the same $\rho$).
- Heavy-tailed noise raises the FDR in Demo 05 (mean over the DA cells $0.120$ against $0.079$ with Gaussian noise)
  without costing power, while in Demo 04 the two noise models give the same averages ($0.092$ / $0.093$).
- The multi-level grouped design of Demo 06 pushes DA-TLARS above the $\mathrm{tFDR}$ target (FDR
  $0.27\text{–}0.43$ from $\mathrm{SNR}=0.5$ on), while TAFS and TOMP stay below it.
- The NN correction keeps the FDR at or below the target on banded data except in the wide and strong corner
  ($\kappa \geq 7$, $\rho \geq 0.8$), and it does not keep the FDR at the target when applied to AR(1) data at
  $\rho \geq 0.8$ (Demo 07, FDR up to $0.673$ for TLARS at $\rho = 0.9$).
- In Demo 09 `max_inner_threads` speeds one selection up $3.57$ times at 8 threads, and $4.12$ times together with
  `max_outer_threads`, while `max_outer_threads` alone gives $1.07$. The selection stays the same.

---

## Building the demos

```bash
cd TRexSelector_Examples/cpp
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="<path-to-TRexSelector>/cpp/install"
cmake --build build/release
```

The `release` preset of [cpp/README.md](../../../README.md) builds the same tree.

---

## Running a demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1/demo_trex_da_01_mc_sim_ar1
```

Each binary mirrors the source tree:
`./build/release/bin/trex_selector_methods/ad/trex_da/<demo_folder>/<demo_name>`.

Demos 01–08 write a `.txt` and a `.csv` file per scenario into their local `simulation_results/data/` folder, named
`da_trex_mc_{scenario_tag}.{txt,csv}`. Demo 09 writes `da_trex_thread_speedup_n300_p1000.{txt,csv}`.

---

## Plotting the results

Demos 01–08 have a `generate_plots.sh` that renders its figures from the committed
`simulation_results/data/*.csv` into `simulation_results/plots/` (as
`png` / `pdf`, plus interactive `html` with `--plotly`), via the suite-level plotting module
[trex_da_plt_utils.py](trex_da_plt_utils.py). The scripts use the repo-root
`.venv` (`pip install matplotlib pandas plotly`):

```bash
cd TRexSelector_Examples/cpp/trex_selector_methods/ad/trex_da
./demo_trex_da_01_mc_sim_ar1/generate_plots.sh          # this demo's full figure set
./demo_trex_da_03_mc_sim_ar1_blocks/generate_plots.sh
# ... one per demo; pass a single CSV to plot just that file, or extra flags
# (e.g. --formats png, --bands) which pass straight through to the plotter.
```

All the tidy demos share the CSV schema `solver,metric,<SWEEP>,value`, where
`<SWEEP>` is whatever that scenario sweeps (`SNR`, `Rho`, `M`, `Q`, `tFDR`, or a
`Linkage` index) — the plotter auto-detects the sweep column and picks the
matching x-axis. It offers four figure patterns:

- **per-CSV FDR/TPR overview** — side-by-side FDR | TPR vs the swept quantity,
  one line per method (`TREX-DA:` TLARS/TAFS/TOMP/TLARS_STAG, and the classical `TREX:`
  baseline in Demos 01, 07 and 08), with the `tFDR` target drawn as a reference (a
  horizontal line, or the identity line for a `tFDR` sweep),
- **comparison grid** (`grid` mode) — a 2×N grid sharing FDR/TPR scales across
  columns, used for the HAC-linkage sensitivity study (Single/Complete/Average
  columns, Demos 02–05), the Gaussian-vs-heavy-tailed scenario contrast
  (Demos 04–05), and the CappedSpread-vs-Random support contrast (Demos 01
  and 07),
- **gap × ρ study** (`gaprho` mode, Demo 01) — `mean_TPP` / `mean_FDP` heatmaps
  over the (gap, ρ) grid with the DA+AR1 correction-window (κ-boundary) overlaid,
- **generic 2D sweep** (`sweep2d` mode, Demo 07) — per-solver TPR/FDR heatmaps
  over a 2D grid (κ × ρ on NN data, and SNR × ρ for the AR(1) method-mismatch
  study), one figure per support placement, with FDR cells above the `tFDR`
  target outlined in cyan.

---

## Notes for new users

- Start with **Demo 01** to see the core AR(1) scenario and the DA-vs-base-T-Rex comparison.
- Use **Demos 02–05** to explore the `BT` method and HAC linkage sensitivity on block-structured designs, including
  heavy-tailed robustness.
- Use **Demo 06** for the richest hierarchical dependency structure.
- Use **Demo 09** to choose the thread options for a large DA selection.
- Cross-check against the [Python](../../../../Python/trex_selector_methods/ad/trex_da/README.md) and
  [R](../../../../R/trex_selector_methods/ad/trex_da/README.md) suites, which use the same demo folders and numbers as
  this one. The R suite shares `da_sim_common.R` and `trex_da_dgps.R`, and its `support_generators.R` and
  `mc_runtime.R` helpers live one level up, in `R/trex_selector_methods/`.

---

## References

- See [../../README.md](../../README.md) for the category overview of all T-Rex selector variants.
- See [../trex_core/README.md](../trex_core/README.md) for the classical (non-DA) T-Rex selector and shared statistical
  background.
