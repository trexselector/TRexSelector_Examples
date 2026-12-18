# DA-TRex: Dependency-Aware T-Rex Demonstration Suite — Python Demos

## Overview

This folder contains the Python demos of the dependency-aware Terminating-Random Experiments (T-Rex) selector
(DA-TRex). DA-TRex extends the T-Rex selector with a dependency-aware (DA) correction for correlated design matrices.
The classical T-Rex selector (see [../trex_core/](../trex_core/README.md)) assumes exchangeable, weakly correlated
predictors. DA-TRex models the correlation among nearby or grouped variables, so that a single true signal does not
get "smeared" into false discoveries among its correlated neighbors.

The demos mirror the reference C++ suite in
[cpp/trex_selector_methods/ad/trex_da/](../../../../cpp/trex_selector_methods/ad/trex_da/README.md) one-to-one, with
the same data-generating processes, control parameters, sweep axes, console summaries and result-file names. They
cover five dependency structures, each with its matching DA method:

- **first-order autoregressive (AR(1))** correlation with Toeplitz decay (`AR1`),
- **equicorrelation** (`EQUI`),
- **banded nearest-neighbor (NN)** correlation (`NN`),
- **blocks found by a binary tree (BT)**, the dendrogram of a hierarchical agglomerative clustering (HAC) (`BT`),
- **a priori known groups (AKG)** on several levels, through the constrained sub-clustering of `PRIOR_GROUPS`.

---

## What this folder covers

- **AR(1) Toeplitz correlation** (Demo 01): the classical case DA-TRex was
  designed for. The correlation decays geometrically with the column distance.
- **Block-diagonal AR(1) designs**, with and without appended white-noise
  columns (Demos 03 and 02), using BT aggregation with a sweep over HAC
  linkage methods.
- **Heavy-tailed (Student-t) block designs** (Demos 04-05): testing DA-TRex
  robustness when predictors and/or noise depart from Gaussianity.
- **Multi-level nested group structures** (Demo 06): three-level hierarchical
  latent factors with a non-exchangeable Toeplitz leaf layer, driven through
  the `prior_groups` merge constraints.
- **Banded NN correlation** plus a **method-mismatch stress
  test** (Demo 07: NN data, and the NN correction applied to AR(1) data).
- **Equicorrelation** (Demo 08): compound-symmetry correlation via a single
  shared latent factor.
- **Thread speed-up** (Demo 09): which thread option of the DA selector parallelizes what, on the Demo 02 design.

---

## DA-TRex specific concepts

- **`tsn.DAMethod`** — the dependency-correction strategy: `AR1`, `EQUI`, `NN`, `BT` (plus `PRIOR_GROUPS`, engaged
  automatically whenever `da_control.prior_groups` is non-empty). Each targets the matching correlation structure, and
  DA-TRex uses this structure to widen or narrow the "correction window" around each candidate variable when
  accumulating dummy-based voting evidence.
- **BT linkage method** (`LinkageMethod` from `trexselector.ml_methods.clustering`) — for the `BT` method,
  variables are grouped via HAC, and several demos sweep **Single**, **Complete**, and
  **Average** linkage to study sensitivity to this choice.
- **Prior groups as merge constraints**: the `PRIOR_GROUPS` method sub-clusters *within* the finest
  common refinement of the supplied label vectors and calibrates over a data-driven ascending rho grid anchored at the
  conservative rho = 1 singleton point. Negative labels are rejected.
- **Support placement policies** (`da_sim_common.make_support_*`):
  - `CappedSpread`: deterministic, evenly spaced with a capped gap,
  - `Random`: redrawn per trial,
  - `OnePerBlock`: one active variable per block, the natural choice for a block-structured data-generating process
    (DGP).
- **Base T-Rex comparison rows**: Demos 01, 07, and 08 additionally run the
  *classical* T-Rex selector (no DA correction) side by side with DA-TRex on
  the same correlated data (`TREX: <solver>` rows).
- **Exchangeable tie-breaking for greedy solvers** (`exch_tie_alpha`): `default_solvers()` sets
  `exch_tie_alpha = 0.25` for TAFS/TOMP. Statistically indistinguishable top candidates within highly correlated
  clusters are then picked uniformly at random per random experiment, which restores the occurrence spread that the
  false discovery rate (FDR) control of the DA deflation relies on. TLARS and TLARS_STAG keep `0`, because path
  solvers spread naturally. The DA selector of the library applies the same band of 0.25 to greedy solvers by default
  (`exch_tie_alpha = -1`), and the class comment in
  [trex_da.hpp](https://github.com/trexselector/TRexSelector/blob/main/cpp/src/trex_selector_methods/ad/trex_da/trex_da.hpp)
  gives the validation.
- **TAFS' adaptive forward stepwise (AFS) shrinkage parameter**: `default_solvers()` runs TAFS with
  `rho_afs = 0.3`, while TLARS, TLARS_STAG and TOMP take `0` (unused).
- **TLARS_STAG, TLARS with the stagnation stop**: `default_solvers()` runs TLARS without the T-loop stagnation stop,
  because its monotone path needs none, and in correlated designs its T-loop then often runs far, up to the cap of
  $T = 150$ (Demo 08). The fourth pool entry TLARS_STAG is the same TLARS with the stop on (window 7), on the same data.
  In every demo it matches TLARS within Monte Carlo (MC) noise (averaged over a demo's cells, the true positive rate
  (TPR) changes by at most $0.010$, and the FDR rises by at most $0.005$ and falls by at most $0.002$). It ends above
  the target in about as many cells as TLARS (63 against 64 DA cells over all demos), and the cells where only one of
  the two crosses the target lie within $0.10$ of it. Its T-loop stops after at most $8.1$ steps on average in the DA
  rows. The `TREX: TLARS_STAG` base
  rows of Demos 01, 07 and 08 match `TREX: TLARS` in the same way. The figures draw TLARS_STAG dashed in TLARS' colour.

---

## Demo descriptions

Each row lists the DA method, the DGP generator and the key parameters, including the sweeps over the signal-to-noise
ratio (SNR) and, in Demos 04–05, over the target FDR (tFDR):

| # | Name | DA Method | DGP | Key parameters |
| --- | --- | --- | --- | --- |
| **01** | [AR(1)](demo_trex_da_01_mc_sim_ar1/) | `AR1` | `dgp_ar1_snr` | n=300, p=1,000, s=10, rho=0.7, with SNR & rho sweeps + 2D gap x rho |
| **02** | [BT + white noise](demo_trex_da_02_mc_sim_ar1_blocks_plus_white/) | `BT` | `dgp_ar1_block_white_snr` | n=300, p_total=1,000, M=5, Q=5 (p_ar=25), rho=0.7, with linkage x {SNR, rho, Q, M} sweeps |
| **03** | [BT](demo_trex_da_03_mc_sim_ar1_blocks/) | `BT` | `dgp_ar1_block_snr` | n=150, M=5, Q=5 (p=25, s=5), rho=0.7, with linkage x {SNR, rho, Q, M} sweeps |
| **04** | [BT, heavy-tailed](demo_trex_da_04_mc_sim_ht_blocks/) | `BT` | `dgp_block_toeplitz_hvt_snr` | n=150, M=5, Q=5, rho=0.8, nu=3, with Gauss/Heavy x linkage x {SNR, rho, Q, M, tFDR} |
| **05** | [BT, heavy-tailed + white](demo_trex_da_05_mc_sim_ht_blocks_plus_white/) | `BT` | `dgp_ht_block_white_snr` | n=150, p_total=500, M=5, Q=5, rho=0.8, nu=3, with Gauss/Heavy x linkage x {SNR, rho, Q, M, tFDR} |
| **06** | [Prior groups, AKG](demo_trex_da_06_mc_sim_groups/) | `PRIOR_GROUPS` | `dgp_groups_toeplitz_leaf` | n=300, p=1,000, s=10, with 3-level groups {10, 50, 250}, rho={0.55, 0.25, 0.10}, phi=0.5 |
| **07** | [NN + mismatch test](demo_trex_da_07_mc_sim_nn/) | `NN` | `dgp_nn_snr`, `dgp_ar1_snr` | n=300, p=1,000, kappa=3, rho=0.7, with SNR sweep + 2D kappa x rho + 2D SNR x rho on AR(1) data (NN misspecified) |
| **08** | [Equi](demo_trex_da_08_mc_sim_equi_and_bt/) | `EQUI` | `dgp_equi_snr` | n=300, p=1,000, s=10, with rho sweep x SNR in {0.5, 1, 2, 5} |
| **09** | [Thread speed-up](demo_trex_da_09_thread_speedup/) | `BT` | `dgp_ar1_block_white_snr` | n=300, p_total=1,000, M=5, Q=5, rho=0.7, SNR=2, one selection serially and with each thread option at 4 and 8 threads, 24 trials on 1, 4 and 8 workers |

---

## Folder contents

```txt
trex_da/
  ├── README.md
  ├── dgp_generators.py       ┐  suite-level shared modules
  ├── da_sim_common.py        ┘  (imported by every demo)
  ├── trex_da_plt_utils.py       <- shared plotting module (all DA demos)
  ├── generate_corr_plots.sh     <- renders dgp_corr_plots/ (one per DGP)
  ├── dgp_corr_plots/            <- design-correlation heatmaps per DGP
  ├── run_overnight.sh           <- runs the whole suite unattended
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

Each demo subfolder holds its `.py` script (named after the folder), a `README.md`, a `generate_plots.sh` and a
`simulation_results/` folder, split like the C++ suite:

- `data/` holds the `.txt` (pretty-printed tables) and `.csv` (tidy long format) files the demo writes, named
  `da_trex_mc_{scenario_tag}.{txt,csv}` as in C++,
- `plots/` holds the figures rendered from those comma-separated values (CSV) files.

Demo 09 has no `generate_plots.sh` and no `plots/`.

Shared infrastructure:

- [dgp_generators.py](dgp_generators.py) — the DA data-generating processes, all SNR-calibrated with 0-based support.
  Each generator mirrors one DGP of `cpp/.../dgp_generators.hpp`. They cover AR(1), equicorrelated, NN or
  moving-average (MA(kappa)), AR(1) blocks with and without a white block, heavy-tailed blocks with and without a
  heavy-tailed white block, and prior groups with Toeplitz leaves.
- [da_sim_common.py](da_sim_common.py) — support generators, the default solver set (TLARS/TAFS/TOMP/TLARS_STAG with
  per-solver `exch_tie_alpha` / `rho_afs` / stagnation), parallel MC runners for DA-TRex and base
  T-Rex, generic parameter sweeps, and the console / `.txt` / `.csv` writers, mirroring
  `cpp/.../trex_da_sim_common.hpp`.
- [trex_da_plt_utils.py](trex_da_plt_utils.py) — the shared results plotter (identical to
  `cpp/.../trex_da_plt_utils.py`), driven by each demo's `generate_plots.sh`.
- [generate_corr_plots.sh](generate_corr_plots.sh) — renders one design-correlation heatmap per DGP into
  [dgp_corr_plots/](dgp_corr_plots/) via the category-level plotter
  [../../corr_plt_utils.py](../../corr_plt_utils.py), and the demo READMEs embed these heatmaps alongside the DGP
  description.

---

## Running

```bash
python Python/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1/demo_trex_da_01_mc_sim_ar1.py
```

- **Parts**: Demos 01–08 expose `RUN_PART_*` flags at the top. All parts are enabled by default (mirroring the C++
  `if (true)` toggles), and each runs `NUM_MC = 200` MC trials per grid point. Reduce `NUM_MC` to preview.
  Demo 09 runs 24 trials in Part 2, and `TREX_NUM_MC` sets another count.
- **Imports**: each demo inserts its own directory and the parent suite directory into `sys.path`. The shared
  `dgp_generators` / `da_sim_common` modules then resolve from the nested location and are importable by the spawned
  workers. Run the demos as files, not piped via `python -`.
- **Workers**: MC trials run in parallel via `concurrent.futures.ProcessPoolExecutor`, with one persistent
  pool per demo run of `TREX_NUM_WORKERS` worker processes (8 by default, every available core for `0`).
- **Seeds** mirror the C++ suite: DGP seed = base + grid offset + trial, random support seed = trial seed + 500000,
  selector seed = -1 (hardware entropy, required for valid MC FDR estimates).
- **Indices** are **0-based** (Python convention), while the R counterparts are 1-based.

[run_overnight.sh](run_overnight.sh) runs Demos 01–08 back to back (`SKIP_HEAVY=1` skips Demos 04 and 05) and then
renders the correlation heatmaps.

---

## Plotting the results

Demos 01–08 have a `generate_plots.sh` that renders its figures from the committed
`simulation_results/data/*.csv` into `simulation_results/plots/` (as `png` /
`pdf`, plus interactive `html` with `--plotly`), via the suite-level plotting module
[trex_da_plt_utils.py](trex_da_plt_utils.py). The scripts use the repo-root
`.venv` (`pip install matplotlib pandas plotly`) and are byte-identical to
their cpp counterparts, so both suites render the same figure set from their
own data:

```bash
cd TRexSelector_Examples/Python/trex_selector_methods/ad/trex_da
./demo_trex_da_01_mc_sim_ar1/generate_plots.sh          # this demo's full figure set
./demo_trex_da_03_mc_sim_ar1_blocks/generate_plots.sh
# ... one per demo; pass a single CSV to plot just that file, or extra flags
# (e.g. --formats png, --bands) which pass straight through to the plotter.
```

All the tidy demos share the CSV schema `solver,metric,<SWEEP>,value`, where
`<SWEEP>` is whatever that scenario sweeps (`SNR`, `Rho`, `M`, `Q`, `tFDR`, or a
`Linkage` index) — the plotter auto-detects the sweep column and picks the
matching x-axis. It offers four figure patterns:

- **per-CSV FDR and TPR overview** — side-by-side FDR | TPR vs the swept quantity,
  one line per method (`TREX-DA:` TLARS/TAFS/TOMP/TLARS_STAG with TLARS_STAG dashed, and the classical `TREX:`
  baseline in Demos 01, 07 and 08), with the `tFDR` target drawn as a reference
  (a horizontal line, or the identity line for a `tFDR` sweep),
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

## What to expect

Demos 01–08 ship with committed data and figures, and the pattern matches the C++ reference throughout. The
random number generator (RNG) streams are independent, so cells agree up to MC noise. The numbers below come from
reduced runs of demos 01–08 with 25 MC trials per grid point, on library commit `f4424a5f` for demos 01, 03–06 and 08
and on `a4c623c8` for demos 02 and 07 (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of these demos is
200. Of their 9,344 FDR and TPR cells, 23 (0.25 %) lie more than three combined MC standard errors from C++, about the
rate noise alone produces, and the mean gap $|P - C|$ is $0.032$. The timings of Demo 09 come from a run on library
commit `a4c623c8` on an idle machine with 8 performance cores.

- DA-TRex keeps the FDR far closer to the target than the classical (no-DA) T-Rex selector on the same correlated
  data. In Demo 01 at $\mathrm{SNR}=2$, DA-TRex realizes $\mathrm{FDR}\approx 0.01\text{–}0.04$ against
  $\approx 0.25\text{–}0.26$ for base T-Rex TLARS. The cost in TPR is largest around $\mathrm{SNR} = 1$ and under
  `Random` support.
- The greedy DA solvers (TAFS/TOMP) keep the FDR at or below the target across the full $\rho$ grid and both support
  placements, through the exchangeable tie-breaking, and they generally outperform DA-TLARS on block designs.
- TLARS_STAG tracks DA-TLARS in FDR and TPR in every demo while cutting its long T-loops short.
- With $975$ white-noise columns, Demo 02 keeps the FDR far below its stricter target of $0.1$ outside the $M$
  stress sweep (at most $0.058$), while Single linkage costs power where the block structure is weak or large.
- In Demo 09 `max_inner_threads` speeds one selection up $2.80$ times at 8 threads, and $3.68$ times together with
  `max_outer_threads`, while `max_outer_threads` alone gives $1.11$. The selection stays the same.

The demo READMEs document the known rough edges.

- TLARS, and TLARS_STAG with it, does not keep the FDR at the target at $\rho = 0.9$ on block designs (Demos 03/04)
  and on the multi-level prior-groups DGP (Demo 06, flat in SNR). This is consistent with a structural property of
  the symmetric nearest-partner deflation under least-angle regression (LARS) type occurrence profiles.
- Heavy-tailed noise raises the FDR in Demo 05 (mean over the DA cells $0.108$ against $0.070$ with Gaussian noise)
  without costing power, while in Demo 04 the two noise models give about the same averages.
- Against the Gaussian Demo 03, the heavy-tailed predictors of Demo 04 cost some power, not FDR control.
- The NN correction does not keep the FDR at the target when applied to AR(1) data at $\rho \geq 0.8$ (Demo 07, FDR
  up to $0.662$ for TLARS at $\rho = 0.9$).
- Equicorrelation suppresses the DA selector entirely from $\rho = 0.025$ on (Demo 08).

---

## Start here

1. **Demo 01 — AR(1)**: the foundational scenario, including a direct
   DA-TRex vs. base-T-Rex comparison and a "gap x rho" sweep showing when
   correlated neighbors start hurting the classical selector.
2. **Demo 03 — BT on block AR(1)**: introduces the `BT` method and HAC
   linkage sweep on a clean block-diagonal design.
3. **Demo 06 — Prior groups**: the most structurally rich DGP (three nested
   levels of correlation), driven through the constrained sub-clustering.

4. **Demo 09 — Thread speed-up**: which thread option to use for a large DA selection.

Cross-check against the C++ suite (committed reference data and figures) in
[cpp/trex_selector_methods/ad/trex_da/](../../../../cpp/trex_selector_methods/ad/trex_da/README.md)
and the R suite in [R/trex_selector_methods/ad/trex_da/](../../../../R/trex_selector_methods/ad/trex_da/README.md).
