# TRexSelector_Examples — R Sources

## Overview

This directory holds the standalone R examples of the **TRexSelector** project. It mirrors the sibling
[cpp/](../cpp/README.md) examples tree and covers the same library stack from the R side:

- memory-mapped (mmap) matrices,
- the data preprocessing and numerical building blocks (ml_methods),
- the terminating solvers (tsolvers),
- the variants of the Terminating-Random Experiments (T-Rex) selector.

The demos use the **TRexSelector** R package (2.1.0), the Rcpp/R6 package in `R/TRexSelector` of the
[TRexSelector](https://github.com/trexselector/TRexSelector) repository (requires R >= 4.3). Its application
programming interface (API) builds each object with a function.

- The selector: `trex_selector(X, y, trex_control(tFDR = 0.1))$select()`.
- A T-solver: `tsolver_lars()`. A building block: `ml_ridge_cv()` or `ml_agglomerative_cluster()`.
- The metrics `metric_fdp()` and `metric_tpp()`, and the memory-mapped matrices `mem_matrix()` and
  `mem_matrix_from()`.

---

## Prerequisites

Install **TRexSelector** from a checkout `<library>` of the TRexSelector repository at the commit pinned in
[LIBRARY_TARGET.txt](../LIBRARY_TARGET.txt). Remove `src/*.o` and `src/TRexSelector.so` of an earlier build first, so
no object file of an older build is linked in.

```bash
R CMD INSTALL --preclean <library>/R/TRexSelector
# or, from R:
# devtools::install("<library>/R/TRexSelector")
```

Additional packages of the Comprehensive R Archive Network (CRAN), depending on which demos you run:

| Package | Needed by |
|---|---|
| `ggplot2`, `patchwork` | The figures of the `generate_plots.sh` scripts and the correlation heatmaps of `generate_corr_plots.sh` |
| `plotly` | Optional, the interactive heatmap helper `plot_cormat()` of `trex_selector_methods/simulation_utils.R` |
| `parallel` | The Monte Carlo (MC) runners (shipped with base R) |

---

## Running the demos

Every demo is a standalone script and runs from **any** working directory.

```bash
Rscript R/trex_selector_methods/ad/trex_core/demo_trex_01_single_run/demo_trex_01_single_run.R
```

A script that sources helpers or writes results resolves its own location through `sys.frame(1)$ofile`, with a
`--file=` fallback. So relative `source()` calls and output paths work under both `Rscript` and an interactive
`source()`. Monte Carlo demos write their results into a `simulation_results/` folder next to the demo file.

All supports and selected variables are **1-based** in R, while the C++ and Python counterparts are 0-based. Demo
headers state the conversion where fixed supports are mirrored from C++.

---

## Contents

| Area | What it covers | cpp counterpart |
|---|---|---|
| [memory_mapping/](memory_mapping/README.md) | `mem_matrix` / `mem_matrix_from` walkthrough: basics, out-of-core streaming, per-column seeded fill, element access (folder-per-demo) | [cpp/memory_mapping/](../cpp/memory_mapping/) |
| [ml_methods/hac_clustering/](ml_methods/hac_clustering/README.md) | Agglomerative hierarchical clustering: six in-memory scenarios (`demo_mlm_hac_01`) plus the out-of-core locality-sensitive hashing (LSH) linkage comparison (`demo_mlm_hac_02_mmap`), adjusted Rand index (ARI) evaluation | [cpp/ml_methods/hac_clustering/](../cpp/ml_methods/hac_clustering/) |
| [ml_methods/scaler_methods/](ml_methods/scaler_methods/README.md) | `ml_zscore_scaler()` / `ml_lp_norm_scaler()`: center/scale switches, inverse transform, serialization, mmap-backed scaling | [cpp/ml_methods/scaler_methods/](../cpp/ml_methods/scaler_methods/) |
| [ml_methods/pca/](ml_methods/pca/README.md) | `ml_pca()`: fit, restore round-trip, out-of-sample transform | [cpp/ml_methods/pca/](../cpp/ml_methods/pca/) |
| [ml_methods/svd/](ml_methods/svd/README.md) | Truncated singular value decomposition (SVD) via `ml_svd()` | [cpp/ml_methods/svd/](../cpp/ml_methods/svd/) |
| [ml_methods/ridge_regression/](ml_methods/ridge_regression/README.md) | L2-penalized least squares via `ml_ridge()` | [cpp/ml_methods/ridge_regression/](../cpp/ml_methods/ridge_regression/) |
| [ml_methods/model_selection/](ml_methods/model_selection/README.md) | K-fold cross-validation (CV) ridge via `ml_ridge_cv()` incl. a memory-mapped design matrix, plus elastic-net path fitting and CV via `ml_elastic_net()` / `ml_elastic_net_cv()` | [cpp/ml_methods/model_selection/](../cpp/ml_methods/model_selection/) |
| [trex_selector_methods/ad/trex_core/](trex_selector_methods/ad/trex_core/README.md) | Classical T-Rex: single runs, MC studies, l-loop strategies, dummy distributions, mmap, scalability, target false discovery rate (FDR) and $n/(s \log p)$ sweeps, thread speed-up, global null, fixed designs, noise types (demos 01–15) | [cpp/trex_selector_methods/ad/trex_core/](../cpp/trex_selector_methods/ad/trex_core/) |
| [trex_selector_methods/ad/trex_da/](trex_selector_methods/ad/trex_da/README.md) | Dependency-Aware (DA) T-Rex: first-order autoregressive (AR(1)), equi, nearest-neighbor (NN), Binary-Tree (BT) block, heavy-tailed data-generating processes (DGPs), thread speed-up (demos 01–09) | [cpp/trex_selector_methods/ad/trex_da/](../cpp/trex_selector_methods/ad/trex_da/) |
| [trex_selector_methods/ad/trex_gvs/](trex_selector_methods/ad/trex_gvs/README.md) | Grouped Variable Selection T-Rex: the terminating elastic net (TENET), its augmented form TENET_AUG and the informed elastic net variant TIENET_AUG over grouped DGPs, thread speed-up (demos 01–09) | [cpp/trex_selector_methods/ad/trex_gvs/](../cpp/trex_selector_methods/ad/trex_gvs/) |
| [trex_selector_methods/ad/trex_spca/](trex_selector_methods/ad/trex_spca/README.md) | T-Rex sparse principal component analysis (PCA) MC comparison vs. ordinary/oracle PCA, sweeps of the proportion of explained variance, thread speed-up (`trex_spca_selector()`, demos 01–03) | [cpp/trex_selector_methods/ad/trex_spca/](../cpp/trex_selector_methods/ad/trex_spca/) |
| [trex_selector_methods/ad/trex_screening/](trex_selector_methods/ad/trex_screening/README.md) | Screen-TRex: in-memory / mmap screening, correlated designs, biobank-scale, solver comparison, thread speed-up of Screen-TRex and of the biobank selector (demos 01–08) | [cpp/trex_selector_methods/ad/trex_screening/](../cpp/trex_selector_methods/ad/trex_screening/) |
| [tsolvers/](tsolvers/README.md) | 12 standalone terminating-solver demos (`demo_ts_01` … `demo_ts_12`: early stopping, external normalization, serialization, mmap, terminated solution paths with ggplot2 figures) and five performance studies (`demo_ts_perf_01` … `demo_ts_perf_05`) | [cpp/tsolvers/](../cpp/tsolvers/) |

Shared helpers for the selector demos live in
[trex_selector_methods/](trex_selector_methods/README.md)
(`support_generators.R`, `simulation_utils.R`).

The `tsolvers/` and `trex_selector_methods/` folders follow the library layout by dummy type. `ad/` holds the
augmented-dummy (AD) demos, while `sd/` (sparse dummies) and `vd/` (virtual dummies) hold a README until the R bindings
expose these methods.

---

## Coverage relative to the C++ tree

The R tree mirrors every suite of [cpp/](../cpp/README.md) under the same demo names, the selector suites
`trex_core`, `trex_da`, `trex_gvs`, `trex_spca` and `trex_screening` on the R6 API of the package. The notes below
detail a few parts.

- **tsolvers** — all 12 per-solver demos and the five performance demos are mirrored
  (`demo_ts_01` … `demo_ts_12`, `demo_ts_perf_01` … `demo_ts_perf_05`). The validation programs
  (`validation_ts_01_tenet_aug_comparison` and the CRAN tlars cross-comparison
  generator `validation_ts_02_tlars_tlasso_rcompare`) live in the TRexSelector
  library test suite (`TRexSelector/cpp/tests/validation/tsolvers/`).
- **ml_methods** is fully mirrored, folder-per-demo, under the C++ demo names
  (`scaler_methods/demo_mlm_scaler_01`, `pca/demo_mlm_pca_01`,
  `svd/demo_mlm_svd_01`, `ridge_regression/demo_mlm_ridge_01`,
  `model_selection/demo_mlm_ms_01_ridge_cv` and `…_ms_02_elastic_net_cv`,
  `hac_clustering/demo_mlm_hac_01` and `…_hac_02_mmap`). Both parts of the C++
  elastic-net demo are covered, the standalone path fit via `ml_elastic_net()` and
  K-fold CV via `ml_elastic_net_cv()`. The memory-mapped subproblems bind the mapped
  buffer zero-copy exactly as in C++. The scalers and `ml_ridge_cv()` take
  `mmap_matrix` handles directly. The in-place scaler methods need `"READ_WRITE"`
  handles, while `$fit()` of the scalers and `ml_ridge_cv()` also take `"READ_ONLY"` ones.
