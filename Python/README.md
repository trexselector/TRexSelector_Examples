# TRexSelector_Examples — Python Sources

## Overview

This directory is the standalone Python examples project. It uses the **trexselector** package (1.1.0), the pybind11
binding layer over the C++ TRexSelector backend, imported as

```python
import trexselector as tsn
```

The demos mirror their C++ counterparts in the sibling [cpp/](../cpp/) tree and the R demos in [R/](../R/). They share
the demo names, the folder-per-demo layout (one subfolder per demo, each with its own `README.md`), the
data-generating processes, the control parameters and the result summaries. All demos are plain scripts, so no build
step is needed. Monte Carlo demos write their output to a `simulation_results/` folder next to the demo script.

> **Indexing note**: All variable indices in the Python demos are **0-based**, as in C++. The R package is 1-based,
> so R support sets are shifted by one relative to the values printed here.

---

## Import Conventions

All demos follow one import scheme, so the origin of every symbol is visible where it is used.

```python
import os
import sys

import numpy as np
import pandas as pd

import trexselector as tsn
from trexselector import metrics
from trexselector.ml_methods import LpNormScaler, NormType
from trexselector.ml_methods.clustering import LinkageMethod, agglomerative_cluster
from trexselector.tsolvers.ad.lars_based import TSolverLARS
from trexselector.utils import MemoryMappedMatrix

from trex_sim_common import run_mc_trex  # local demo helpers last
```

The rules:

1. **Selector layer via the `tsn` alias.** Everything the package root exports — selector classes
   (`tsn.TRexSelector`, `tsn.TRexDASelector`, …), controls (`tsn.TRexControl`, …), and enums (`tsn.TSolverType`,
   `tsn.LLoopStrategy`, `tsn.DummyDistribution`, …) — is accessed through `import trexselector as tsn`, mirroring the
   C++ `namespace` qualification and R's `TRexSelector::`. Root symbols are never `from`-imported, and the alias is
   only introduced in files that use it.
2. **Subpackage symbols via explicit `from`-imports.** Solvers come from
   `trexselector.tsolvers.ad.{lars_based,omp_based,afs_based}`, machine learning (ML) building blocks from
   `trexselector.ml_methods` (clustering from `trexselector.ml_methods.clustering`), and the memory-mapping classes
   from `trexselector.utils`. Call sites use the bare names. The metrics come as `from trexselector import metrics` and
   keep their module name at the call, as in `metrics.fdp(...)`. Subpackages are never aliased and never accessed as
   `tsn.utils.…`.
3. **Only the public surface.** Demos take the selectors from the package root, not from
   `trexselector.trex_selector_methods.ad`, which exports the same classes under a longer path, and never import from
   the compiled module `trexselector._core`.
4. **Import order.** Standard library → third-party (`numpy`, `pandas`, `matplotlib`) → `trexselector` (root alias
   first, then subpackages alphabetically) → local demo helper modules.

---

## Prerequisites and Installation

- Python >= 3.10
- numpy >= 1.26 (installed automatically with trexselector)
- pandas (used by the demos to write comma-separated values (CSV) result files)
- matplotlib and plotly (used by the plotters behind each demo's
  `generate_plots.sh`)

trexselector is built with scikit-build-core and pybind11 from a checkout `<library>` of the
[TRexSelector](https://github.com/trexselector/TRexSelector) repository at the commit pinned in
[LIBRARY_TARGET.txt](../LIBRARY_TARGET.txt). Install it into a virtual environment at the repository root, because
the overnight runners and the `generate_plots.sh` scripts look for `.venv/bin/python` there.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install <library>/Python/trexselector
pip install pandas matplotlib plotly
```

---

## Running a Demo

Each demo runs directly with the Python interpreter, for example

```bash
python trex_selector_methods/ad/trex_core/demo_trex_01_single_run/demo_trex_01_single_run.py
```

Notes:

- Each demo inserts its own directory into `sys.path`, so sibling helper modules resolve from any working directory.
- The Monte Carlo simulation demos run their trials in worker processes, with
  `concurrent.futures.ProcessPoolExecutor` in the selector suites and `multiprocessing.Pool` in the T-solver
  benchmarks.
- They write their results, pandas CSV files and plain-text tables, to a `simulation_results/` folder next to the
  demo script.

---

## Contents

Each row below is one demo area.

- The ML rows cover hierarchical agglomerative clustering (HAC), principal component analysis (PCA) and singular value
  decomposition (SVD), among other building blocks.
- The selector rows cover the Terminating-Random Experiments (T-Rex) selector and its extensions for Grouped Variable
  Selection (GVS), for screening (Screen-TRex, with its Ordinary rule and its Bootstrap rule built on a confidence
  interval (CI)) and for sparse principal component analysis (SPCA).
- Every selector suite ends with a thread speed-up demo, which times one selection on 1, 4 and 8 threads and the
  Monte Carlo trials on 1, 4 and 8 workers.

| Area | Folder | What it covers | C++ counterpart |
|---|---|---|---|
| Memory mapping | [memory_mapping/](memory_mapping/) | Disk-backed matrices via `MemoryMappedMatrix` and `MemoryMappedMatrix.from_array`, out-of-core workflows | [cpp/memory_mapping/](../cpp/memory_mapping/) |
| ML methods — HAC | [ml_methods/hac_clustering/](ml_methods/hac_clustering/) | Sample/variable clustering, locality-sensitive hashing (LSH) linkage, linkage comparisons, out-of-core mmap workflow (`demo_mlm_hac_01`, `demo_mlm_hac_02_mmap`) | [cpp/ml_methods/hac_clustering/](../cpp/ml_methods/hac_clustering/) |
| ML methods — Scalers | [ml_methods/scaler_methods/](ml_methods/scaler_methods/) | Z-score and Lp-norm column scaling, inverse transform, serialization, mmap-backed (`demo_mlm_scaler_01`) | [cpp/ml_methods/scaler_methods/](../cpp/ml_methods/scaler_methods/) |
| ML methods — PCA | [ml_methods/pca/](ml_methods/pca/) | PCA fit, restore round-trip, out-of-sample transform (`demo_mlm_pca_01`) | [cpp/ml_methods/pca/](../cpp/ml_methods/pca/) |
| ML methods — SVD | [ml_methods/svd/](ml_methods/svd/) | Truncated SVD, direct and Gram paths (`demo_mlm_svd_01`) | [cpp/ml_methods/svd/](../cpp/ml_methods/svd/) |
| ML methods — Ridge | [ml_methods/ridge_regression/](ml_methods/ridge_regression/) | L2-penalized least squares, primal/dual, lambda sweep (`demo_mlm_ridge_01`) | [cpp/ml_methods/ridge_regression/](../cpp/ml_methods/ridge_regression/) |
| ML methods — Model selection | [ml_methods/model_selection/](ml_methods/model_selection/) | K-fold cross-validation (CV) for ridge via SVD and elastic net via cyclic coordinate descent (CCD), lambda.min / lambda.1se (`demo_mlm_ms_01_ridge_cv`, `demo_mlm_ms_02_elastic_net_cv`) | [cpp/ml_methods/model_selection/](../cpp/ml_methods/model_selection/) |
| T-Rex selector | [trex_selector_methods/ad/trex_core/](trex_selector_methods/ad/trex_core/) | Classical T-Rex selector: single runs, Monte Carlo simulations, L-loop strategies, dummy distributions, memory-mapped pipelines, scalability benchmark, sweeps of the target false discovery rate (FDR) and of $n/(s \log p)$, thread speed-up, global null, fixed designs, noise types (Demos 01–15) | [cpp/trex_selector_methods/ad/trex_core/](../cpp/trex_selector_methods/ad/trex_core/) |
| Dependency-Aware T-Rex | [trex_selector_methods/ad/trex_da/](trex_selector_methods/ad/trex_da/) | T-Rex+DA: first-order autoregressive (AR(1)), AR(1)/heavy-tailed blocks (± white noise), prior groups, nearest-neighbor, equicorrelated + Binary-Tree (BT), thread speed-up (Demos 01–09) | [cpp/trex_selector_methods/ad/trex_da/](../cpp/trex_selector_methods/ad/trex_da/) |
| Grouped Variable Selection T-Rex | [trex_selector_methods/ad/trex_gvs/](trex_selector_methods/ad/trex_gvs/) | T-Rex+GVS: Hastie, scattered, mixed/negative-trap, heavy-tailed, AR(1), autoregressive moving-average (ARMA), block benchmark, with the terminating elastic net (TENET), its augmented form TENET_AUG and the informed elastic net variant TIENET_AUG, thread speed-up (Demos 01–09) | [cpp/trex_selector_methods/ad/trex_gvs/](../cpp/trex_selector_methods/ad/trex_gvs/) |
| Screen-TRex | [trex_selector_methods/ad/trex_screening/](trex_selector_methods/ad/trex_screening/) | Ultra-high-dimensional screening: Ordinary/Bootstrap-CI, mmap, correlated designs, biobank routing, solver backends, thread speed-up of Screen-TRex and of the biobank selector (Demos 01–08) | [cpp/trex_selector_methods/ad/trex_screening/](../cpp/trex_selector_methods/ad/trex_screening/) |
| T-Rex Sparse PCA | [trex_selector_methods/ad/trex_spca/](trex_selector_methods/ad/trex_spca/) | T-Rex SPCA: Monte Carlo comparison vs. ordinary/oracle PCA on a sparse 3-factor model, plus Fig.-3-style proportion of explained variance (PEV) sweeps and the plugin-vs-oracle FDR / true positive rate (TPR) heatmap study, thread speed-up (Demos 01–03) | [cpp/trex_selector_methods/ad/trex_spca/](../cpp/trex_selector_methods/ad/trex_spca/) |
| T-Solvers | [tsolvers/](tsolvers/README.md) | 12 standalone terminating-solver demos (`demo_ts_01` … `demo_ts_12`: early stopping, external normalization, serialization, mmap, terminated solution paths) and five performance studies (`demo_ts_perf_01` … `demo_ts_perf_05`) | [cpp/tsolvers/](../cpp/tsolvers/) |

The `tsolvers/` and `trex_selector_methods/` folders follow the library layout by dummy type. `ad/` holds the
augmented-dummy (AD) demos, while `sd/` (sparse dummies) and `vd/` (virtual dummies) hold a README until the Python
bindings expose these methods.

---

## Coverage vs. cpp

Every C++ demo suite is ported, with matching demo names, folder layout and result-file schemas. The Python examples
cover the classical T-Rex selector, the Dependency-Aware T-Rex, the Grouped-Variable-Selection T-Rex, Screen-TRex,
T-Rex Sparse PCA, the standalone terminating solvers (`tsolvers/`, 12 solver demos and 5 performance studies),
memory mapping and the full `ml_methods` demo set (HAC clustering, scaler methods, PCA, SVD, ridge regression, model
selection).

The HAC cross-language reference programs live in the TRexSelector library test suite
(`TRexSelector/cpp/tests/validation/hac_clustering/`). As validation infrastructure rather than demos, they have no
Python port.
