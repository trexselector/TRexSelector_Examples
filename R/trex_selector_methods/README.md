# T-Rex Selector Methods — R Demos

This folder holds the R demos of the variants of the Terminating-Random Experiments (T-Rex) selector, mirroring
[cpp/trex_selector_methods/](../../cpp/trex_selector_methods/README.md). Each variant lives in its own sub-directory,
and the Monte Carlo (MC) demos write their results to a `simulation_results/` folder next to the demo file.

The folders follow the layout of the library, which sorts the selectors by the way they handle the dummies. [ad/](ad/)
holds the variants with augmented dummies (AD), which append an explicit dummy matrix to the predictors, and all current
demos. [sd/](sd/README.md) is reserved for the sparse-dummy (SD) selector and [vd/](vd/README.md) for the virtual-dummy
(VD) selector.

---

## Contents

| Folder | Selector | What it covers |
|---|---|---|
| [ad/trex_core/](ad/trex_core/README.md) | `trex_selector()` | Classical T-Rex: single runs, MC studies (fixed/variable support), L-loop strategies, dummy distributions, memory-mapped workflows, scalability benchmark, sweeps of the target false discovery rate (FDR) and of the sample size, thread speed-up, global null, fixed designs, noise types (demos 01–15) |
| [ad/trex_da/](ad/trex_da/README.md) | `trex_da_selector()` | Dependency-Aware T-Rex (DA-TRex) over first-order autoregressive (AR(1)), equicorrelated, nearest-neighbor, block-diagonal and heavy-tailed designs, thread speed-up (demos 01–09) |
| [ad/trex_gvs/](ad/trex_gvs/README.md) | `trex_gvs_selector()` | Grouped Variable Selection (GVS) T-Rex with the solver variants TENET (elastic net), TENET_AUG (elastic net in augmented-lasso form) and TIENET_AUG (informed elastic net) over Hastie, scattered, mixed, negative-trap, equi-block, t-distributed, AR(1) and autoregressive moving-average (ARMA) designs, thread speed-up (demos 01–09) |
| [ad/trex_spca/](ad/trex_spca/README.md) | `trex_spca_selector()` | T-Rex sparse principal component analysis (PCA) (2 solvers × 2 modes) vs. ordinary/oracle PCA on a sparse 3-factor model, sweeps of the proportion of explained variance, thread speed-up (demos 01–03) |
| [ad/trex_screening/](ad/trex_screening/README.md) | `trex_screening_selector()`, `trex_biobank_screening_selector()` | Screen-TRex: in-memory and memory-mapped screening, correlated designs, biobank-scale, solver comparison, thread speed-up of both selectors (demos 01–08) |

---

## Shared helpers

| File | Status | Description |
|---|---|---|
| [_overnight_lib.sh](_overnight_lib.sh) | Shared | Runner logic of the suites' `run_overnight.sh`: run tag, resume record, logs, `SKIP_HEAVY` and the worker budget `TREX_NUM_WORKERS`. |
| [corr_plt_utils.R](corr_plt_utils.R) | Shared | The ggplot2 correlation heatmaps of the designs, drawn by the suites' `generate_corr_plots.sh` and embedded in the MC demo READMEs. |
| [mc_runtime.R](mc_runtime.R) | Shared | Monte Carlo runtime of every MC demo: `mc_map()` runs the trials on a persistent parallel socket (PSOCK) cluster of spawned R worker processes (no fork) with single-threaded solvers, and `cell_cached()` / `cell_cache_done()` make each grid cell resumable (see [Running](#running)). |
| [support_generators.R](support_generators.R) | Shared | Support-index construction helpers, sourced by demos across all variants: `make_support_capped_spread()` (deterministic evenly-spaced support with capped gap), `make_support_random()` (uniformly random support, internally using `set.seed(seed + 500000L)`), `make_support_bt_one_per_block()` (one active predictor per Binary-Tree (BT) block). All return 1-based R indices and mirror the C++ helpers. |
| [simulation_utils.R](simulation_utils.R) | Shared | Shared MC engine for the trex_gvs demos plus generic output helpers: `plot_cormat()` (Plotly heatmap), table printers, and the GVS wrappers `.run_mc_hastie()` … `.run_mc_arma_blocks()` behind the TENET / TENET_AUG / TIENET_AUG rows, plus the `.gvs_select()` adapter, which builds one `trex_gvs_control()` and runs `trex_gvs_selector()`. (The DA-TRex MC engine lives in [ad/trex_da/da_sim_common.R](ad/trex_da/da_sim_common.R), sourced by the trex_da demos directly.) |

The trex_core demos additionally use their own utility file,
[ad/trex_core/trex_sim_utils.R](ad/trex_core/trex_sim_utils.R) (see the
[trex_core README](ad/trex_core/README.md)).

---

## Running

All demos run from any working directory, for example

```bash
Rscript R/trex_selector_methods/ad/trex_core/demo_trex_02_mc_sim_fixed_support/demo_trex_02_mc_sim_fixed_support.R
Rscript R/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1/demo_trex_da_01_mc_sim_ar1.R
```

To run the Monte Carlo demos back to back as an unattended job, use the batch runner. It runs the `run_overnight.sh`
of every suite, or of the suites named as arguments, with `TREX_NUM_WORKERS` workers per demo (default 8).

```bash
nohup R/trex_selector_methods/run_all_overnight.sh > /dev/null 2>&1 &
```

Both levels are resumable. A demo that finishes is recorded under the run tag, the pinned library commit of
`LIBRARY_TARGET.txt`, and the next run skips it. The demo in flight keeps every finished grid cell in
`simulation_results/cache/cells.tsv`, so a stopped batch continues where it stopped. `FRESH=1` reruns everything, and
`SKIP_HEAVY=1` skips the demos a suite marks as heavy. The scalability benchmark trex_core 08 and the thread speed-up
demos are not part of the batch.

All MC suites use base-R `parallel` for their worker processes.
