# T-Rex Selector Methods: Demos

## Overview

This folder holds the Python demos of all variants of the Terminating-Random Experiments (T-Rex) selector. They use
the `trexselector` package, the pybind11 binding layer over the C++ `tsolvers` and `ml_methods` stack.

Each variant addresses its own variable-selection scenario, which is the classical baseline, dependent or correlated
designs, grouped variables, ultra-high-dimensional screening or sparse principal component analysis (PCA). All of
them share the core idea of controlling the false discovery rate (FDR) with random experiments.

The demos mirror their C++ counterparts in [cpp/trex_selector_methods/](../../cpp/trex_selector_methods/README.md).
They share the data-generating processes, the control parameters, the result summaries and the **folder-per-demo**
layout, with one subfolder per demo (its own `README.md` and `simulation_results/`) and shared modules per suite.

The validation programs, which cross-check the C++ selectors against R reference outputs, live in the test suite of
the TRexSelector library. They are validation infrastructure rather than demos and have no Python port.

The folders follow the layout of the library, which sorts the selectors by the way they handle the dummies. [ad/](ad/)
holds the variants with augmented dummies (AD), which append an explicit dummy matrix to the predictors, and all current
demos. [sd/](sd/README.md) is reserved for the sparse-dummy (SD) selector and [vd/](vd/README.md) for the virtual-dummy
(VD) selector.

---

## Category overview

The table uses the short names of the variants. The T-Rex selector for Grouped Variable Selection (GVS) is T-Rex+GVS
in short, and the one for sparse PCA (SPCA) is T-Rex SPCA.

| Category | Folder | Purpose |
| --- | --- | --- |
| **Classical T-Rex** | [ad/trex_core/](ad/trex_core/README.md) | Baseline variable selection that aims to control the FDR in low- and high-dimensional Gaussian linear models (demos 01–15) |
| **Dependency-Aware T-Rex (DA-TRex)** | [ad/trex_da/](ad/trex_da/README.md) | Variable selection under correlated designs, namely first-order autoregressive (AR(1)) Toeplitz, equicorrelated, banded nearest-neighbor and hierarchical block-covariance designs (demos 01–09) |
| **Grouped Variable Selection (T-Rex+GVS)** | [ad/trex_gvs/](ad/trex_gvs/README.md) | Group-structured selection with the terminating elastic net (TENET), its augmented-lasso form TENET_AUG and the informed elastic net solver TIENET_AUG, with groups from hierarchical agglomerative clustering (HAC), across equicorrelated, scattered and block-covariance patterns (demos 01–09) |
| **Screening (Screen-TRex)** | [ad/trex_screening/](ad/trex_screening/README.md) | Ultra-high-dimensional pre-screening ahead of T-Rex selection, with in-memory, memory-mapped and biobank-scale variants (demos 01–08) |
| **Sparse PCA (T-Rex SPCA)** | [ad/trex_spca/](ad/trex_spca/README.md) | Sparse PCA via per-component T-Rex+GVS selection on plug-in principal components (PCs), benchmarked against ordinary PCA and oracle-thresholded baselines: Fig.-2/Fig.-3-style support-recovery and Definition-1 proportion of explained variance (PEV) studies, plus mechanism studies of the plug-in construction (plug-in vs. oracle response, union-support FDR per PC) (demos 01–03) |

---

## Architecture context

The demos exercise the selector layer of `trexselector`, which sits on top of the solver and preprocessing layers.

```txt
utils -> ml_methods -> tsolvers -> trex_selector_methods -> demos
```

In particular:

- each selector variant dispatches to one or more base solvers from `tsolvers` (for example TLARS, TLASSO or TENET)
  within its T-loop,
- variants that need preprocessing reuse components from `ml_methods`, for example HAC clustering for the groups of
  `trex_gvs` or the scaling utilities shared across variants,
- `trex_screening` and the memory-mapped demos in `trex_core` build on the memory-mapping utilities for large design
  matrices.

All selector-layer classes and enums are accessed through the package root (`import trexselector as tsn`).
See the [import conventions](../README.md#import-conventions) for details.

---

## Running

Each demo is a plain script, run directly with the Python interpreter:

```bash
python ad/trex_core/demo_trex_01_single_run/demo_trex_01_single_run.py
```

The README of each suite lists its demos and their parameters.

To run the Monte Carlo demos back to back as an unattended job, use the batch runner. It runs the `run_overnight.sh`
of every suite, or of the suites named as arguments, with the `.venv` of the repository.

```bash
nohup Python/trex_selector_methods/run_all_overnight.sh > /dev/null 2>&1 &
```

- **Queue.** Each suite runs its Monte Carlo demos, and trex_core also its single runs 01 and 06. The scalability
  benchmark trex_core 08 and the thread speed-up demos are not part of it. `SKIP_HEAVY=1` skips the demos a suite
  marks as heavy.
- **Resources.** Every demo gets `TREX_NUM_WORKERS` worker processes (default 8). Each suite writes a log per demo and
  a summary to `<suite>/_overnight_logs/`.
- **Resume.** Both levels are resumable. A demo that finishes is recorded under the run tag, the pinned library
  commit of `LIBRARY_TARGET.txt`, and the next run skips it. The demo in flight keeps every finished grid cell in
  `simulation_results/cache/cells.tsv` ([cell_cache.py](cell_cache.py)), so a stopped batch continues where it
  stopped. `FRESH=1` reruns everything.

---

## Folder contents

```txt
trex_selector_methods/
  ├── README.md
  ├── _overnight_lib.sh       # shared runner logic of the suites' run_overnight.sh
  ├── cell_cache.py           # resumable grid cells of the Monte Carlo demos
  ├── corr_plt_utils.py       # correlation heatmaps of the designs
  ├── solver_filter.py        # optional solver selection TREX_SOLVERS of the Monte Carlo demos
  ├── run_all_overnight.sh    # batch runner over the suites' run_overnight.sh
  ├── ad/   # augmented dummies (AD)
  │   ├── trex_core/
  │   ├── trex_screening/
  │   ├── trex_da/
  │   ├── trex_gvs/
  │   └── trex_spca/
  ├── sd/   # sparse dummies (SD), README only
  └── vd/   # virtual dummies (VD), README only
```
