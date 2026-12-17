# T-Rex Selector Methods: Demos

## Overview

This folder holds the C++ demos of all variants of the Terminating-Random Experiments (T-Rex) selector. The variants
build on the `tsolvers` and `ml_methods` layers of the library.

Each variant addresses its own variable-selection scenario, which is the classical baseline, dependent or correlated
designs, grouped variables, ultra-high-dimensional screening or sparse principal component analysis (PCA). All of
them share the core idea of controlling the false discovery rate (FDR) with random experiments. The demos show the
usage and typical results of each variant.

The validation programs, which cross-check the C++ selectors against R reference implementations, live in the test
suite of the TRexSelector library (`TRexSelector/cpp/tests/validation/trex_selector_methods/ad/`).

The folders follow the layout of the library, which sorts the selectors by the way they handle the dummies. [ad/](ad/)
holds the variants with augmented dummies (AD), which append an explicit dummy matrix to the predictors, and all current
demos. [sd/](sd/README.md) is reserved for the sparse-dummy (SD) selector and [vd/](vd/README.md) for the virtual-dummy
(VD) selector.

---

## Category overview

The table uses the short names of the variants. The T-Rex selector for Grouped Variable Selection (GVS) is T-Rex+GVS
in short, and the one for sparse PCA (SPCA) is T-Rex SPCA. Every suite ends with a thread speed-up demo.

| Category | Folder | Purpose |
| --- | --- | --- |
| **Classical T-Rex** | [ad/trex_core/](ad/trex_core/README.md) | Baseline variable selection that aims to control the FDR in low- and high-dimensional Gaussian linear models (demos 01–15) |
| **Dependency-Aware T-Rex (DA-TRex)** | [ad/trex_da/](ad/trex_da/README.md) | Variable selection under correlated designs, namely first-order autoregressive (AR(1)) Toeplitz, equicorrelated, banded nearest-neighbor and hierarchical block-covariance designs (demos 01–09) |
| **Grouped Variable Selection (T-Rex+GVS)** | [ad/trex_gvs/](ad/trex_gvs/README.md) | Group-structured selection with the terminating elastic net (TENET), its augmented-lasso form TENET_AUG and the informed elastic net solver TIENET_AUG, with groups from hierarchical agglomerative clustering (HAC), across equicorrelated, scattered and block-covariance patterns (demos 01–09) |
| **Screening (Screen-TRex)** | [ad/trex_screening/](ad/trex_screening/README.md) | Ultra-high-dimensional pre-screening ahead of T-Rex selection, with in-memory, memory-mapped and biobank-scale variants (demos 01–08) |
| **Sparse PCA (T-Rex SPCA)** | [ad/trex_spca/](ad/trex_spca/README.md) | Sparse PCA via per-component T-Rex+GVS selection on plug-in principal components (PCs), benchmarked against ordinary PCA and oracle-thresholded baselines: Fig.-2/Fig.-3-style support-recovery and Definition-1 proportion of explained variance (PEV) studies, plus mechanism studies of the plug-in construction (plug-in vs. oracle response, union-support FDR per PC) (demos 01–03) |

---

## Architecture context

These components form the `trex_selector_methods` layer of the project structure.

```txt
utils -> ml_methods -> tsolvers -> trex_selector_methods -> demos
```

In particular:

- each selector variant dispatches to one or more base solvers from `tsolvers` (for example TLARS, TLASSO or TENET)
  within its T-loop,
- variants that need preprocessing reuse components from `ml_methods`, for example HAC clustering for the groups of
  `trex_gvs` or the scaling utilities shared across variants,
- `trex_screening` and the memory-mapped demos in `trex_core` build on the memory-mapping utilities for large design
  matrices,
- the validation programs in the library test suite check the C++ selector output against trusted R reference
  pipelines.

---

## Building

```bash
cd TRexSelector_Examples/cpp
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_PREFIX_PATH="<path-to-TRexSelector>/cpp/install"
cmake --build build/debug
```

The presets of [cpp/README.md](../README.md) do the same with the default install path.

---

## Running

Run any demo executable from the build tree, for example

```bash
./build/debug/bin/trex_selector_methods/ad/trex_core/demo_trex_01_single_run/demo_trex_01_single_run
```

The README of each suite lists its demos and their parameters.

To run the Monte Carlo demos back to back as an unattended job, use the batch runner on the release build.

```bash
cpp/trex_selector_methods/run_all_overnight.sh --list                # show the queue
nohup cpp/trex_selector_methods/run_all_overnight.sh > /dev/null 2>&1 &
cpp/trex_selector_methods/run_all_overnight.sh --build trex_gvs      # one suite, rebuilt first
```

- **Queue.** The runner works through the suites trex_screening (demos 01–06), trex_spca (01–02), trex_core (02–05,
  07, 09, 10 and 12–15), trex_da (01–08) and trex_gvs (01–08). The single runs, the scalability benchmark trex_core 08
  and the thread speed-up demos are not part of it. `--from DEMO` skips the demos before the named one.
- **Resources.** It uses `TREX_NUM_WORKERS` threads (default 8), writes a log per demo to
  `cpp/trex_selector_methods/logs/overnight_<timestamp>/` and keeps the machine awake.
- **Resume.** A demo that finishes is recorded under the run tag, the pinned library commit of `LIBRARY_TARGET.txt`,
  and the next run skips it. The demos also cache their finished grid cells under the same tag, so a stopped batch
  restarts in the demo it was in. `FRESH=1` reruns everything.

The scalability benchmark runs for days, so [run_demo08_nightly.sh](run_demo08_nightly.sh) runs it in nightly
portions for C++, Python and R. Python and R have batch runners of the same name.

---

## Folder contents

```txt
trex_selector_methods/
  ├── README.md
  ├── CMakeLists.txt
  ├── cell_cache.hpp            # resumable grid cells of the Monte Carlo demos
  ├── mc_workers.hpp            # thread budget TREX_NUM_WORKERS of the Monte Carlo demos
  ├── solver_filter.hpp         # optional solver selection TREX_SOLVERS of the Monte Carlo demos
  ├── reformat_result_txt.py    # re-render saved .txt tables from CSVs (maintenance)
  ├── run_all_overnight.sh      # resumable batch runner of the Monte Carlo demos
  ├── run_demo08_nightly.sh     # trex_core demo 08 in nightly portions
  ├── ad/                       # augmented dummies (AD)
  │   ├── trex_core/
  │   ├── trex_screening/
  │   ├── trex_da/
  │   ├── trex_gvs/
  │   └── trex_spca/
  ├── sd/                       # sparse dummies (SD), README only
  └── vd/                       # virtual dummies (VD), README only
```
