# TRexSelector_Examples — C++ Sources

## Overview

This directory is the standalone C++ examples project. It uses the installed **TRexSelector** library through CMake's
`find_package()` and covers the whole library stack:

- the numerical building blocks (`ml_methods/`) and memory-mapped matrices (`memory_mapping/`),
- the terminating solvers (T-solvers, `tsolvers/`),
- the variants of the Terminating-Random Experiments (T-Rex) selector (`trex_selector_methods/`).

Demos that produce output files write them to a `simulation_results/` folder next to their source, the tables to
`data/` and the figures to `plots/`. The `ml_methods` and `memory_mapping` demos print to the console only.

---

## Prerequisites

Build and install the TRexSelector library first. In `<library>/cpp`, a checkout of
[TRexSelector](https://github.com/trexselector/TRexSelector) at the commit pinned in
[LIBRARY_TARGET.txt](../LIBRARY_TARGET.txt), run

```bash
cmake --preset local-install && cmake --build --preset local-install-build
cmake --install build/release-portable
```

Move an old `cpp/install` of the library away first. The CMake presets in this directory expect the install tree at
`../../TRexSelector-beyond/cpp/install`, seen from this `cpp/` directory. Adjust `CMAKE_PREFIX_PATH` in
`CMakePresets.json` if the library is installed elsewhere.

---

## Build System

### Presets (`CMakePresets.json`)

| Configure preset | Build preset | Build type | Binary output directory |
| --- | --- | --- | --- |
| `debug` | `debug-build` | Debug (`-g -O0 -Wall -Wextra`) | `build/debug/bin/` |
| `release` | `release-build` | Release (`-O3 -DNDEBUG -march=native -funroll-loops`) | `build/release/bin/` |

Quick start, run from this `cpp/` directory:

```bash
# Full debug build
cmake --preset debug
cmake --build --preset debug-build

# Full release build
cmake --preset release
cmake --build --preset release-build
```

The VS Code tasks **CMake Full Build (Debug/Release)** in `.vscode/tasks.json` at the repository root run the same
two-step configure-then-build sequence.

### `add_demo_target` macro

All demo executables are registered through the macro
`add_demo_target(<target_name> <demo_file> <library_set> [additional_libraries...])` in
[CMakeLists.txt](CMakeLists.txt). It

- creates the executable and links Eigen3, Open Multi-Processing (OpenMP) and the chosen library set,
- routes each binary into a sub-tree of `build/<type>/bin/` that mirrors the sources, for example
  `tsolvers/ad/demo_ts_01_tlars/demo_ts_01_tlars`,
- defines `DEMO_OUTPUT_DIR` as a compile-time constant that points to the `simulation_results/data/` folder next to
  the demo source.

### Library sets

Every set also links the base libraries, which are the Boost headers, the Basic Linear Algebra Subprograms (BLAS) and
the Linear Algebra Package (LAPACK).

| Variable | Linked TRexSelector components |
| --- | --- |
| `DATA_PREPROCESSING_LIBS` | `trex_ml_methods` |
| `T_ALGORITHM_LIBS` | `trex_ml_methods`, `trex_tsolvers` |
| `T_REX_SELECTOR_LIBS` | `trex_selector_methods` (pulls in tsolvers, ml\_methods and utils transitively) |

---

## Module Structure

### `memory_mapping/`

[memory_mapping/](memory_mapping/README.md) shows disk-backed matrices through `Eigen::Map` over a Portable Operating
System Interface (POSIX) `mmap`: out-of-core creation, zero-copy read and write access, and parallel filling with
OpenMP.

| Demo | Description |
| --- | --- |
| `demo_memory_mapping` | Create, access, parallel-fill and clean up a memory-mapped matrix |

---

### `ml_methods/`

[ml_methods/](ml_methods/README.md) holds the data preprocessing and the numerical building blocks of the solver and
selector layers.

| Demo | Description |
| --- | --- |
| `demo_mlm_scaler_01` | Column normalization with the Z-score and Lp-norm scalers |
| `demo_mlm_pca_01` | Principal component analysis (PCA) |
| `demo_mlm_svd_01` | Singular value decomposition (SVD) |
| `demo_mlm_ridge_01` | Ridge regression (L2-penalized least squares) |
| `demo_mlm_ms_01_ridge_cv` | Cross-validated ridge regression via SVD |
| `demo_mlm_ms_02_elastic_net_cv` | Cross-validated elastic net via cyclic coordinate descent (CCD) |
| `demo_mlm_hac_01` | Hierarchical agglomerative clustering (HAC) |
| `demo_mlm_hac_02_mmap` | HAC on a memory-mapped design matrix |

The cross-language validation of the HAC output against R lives in the test suite of the TRexSelector library
(`TRexSelector/cpp/tests/validation/hac_clustering/`) and runs on demand through its `run_validations` target.

---

### `tsolvers/`

[tsolvers/](tsolvers/README.md) holds the terminating solvers for variable selection in high-dimensional linear
models. Each solver stops once $T$ dummies have entered its active set instead of computing the whole regularization
path. The demos live in `tsolvers/ad/` (augmented dummies), while `tsolvers/sd/` (sparse dummies) and `tsolvers/vd/`
(virtual dummies) are reserved for later demos.

| Demo | Solver or study |
| --- | --- |
| `demo_ts_01_tlars` | T-LARS (least-angle regression) |
| `demo_ts_02_tlasso` | T-LASSO (lasso path) |
| `demo_ts_03_tstepwise` | T-Stepwise (forward stepwise regression) |
| `demo_ts_04_tenet` | T-ENET (elastic net) |
| `demo_ts_05_tstagewise` | T-Stagewise (forward stagewise regression) |
| `demo_ts_06_tomp` | T-OMP (orthogonal matching pursuit) |
| `demo_ts_07_tgp` | T-GP (gradient pursuit) |
| `demo_ts_08_tacgp` | T-ACGP (approximate conjugate gradient pursuit) |
| `demo_ts_09_tmp` | T-MP (matching pursuit) |
| `demo_ts_10_tncgmp` | T-NCGMP (norm-corrective generalized matching pursuit) |
| `demo_ts_11_tools` | T-OLS (orthogonal least squares) |
| `demo_ts_12_tafs` | T-AFS (adaptive forward stepwise) |
| `demo_ts_perf_01_fdr_tpr_vs_T` | False discovery rate (FDR) and true positive rate (TPR) of all solvers vs. $T$ |
| `demo_ts_perf_02_runtime_vs_dummies` | Run time, steps and time per step vs. the number of dummies $L$ |
| `demo_ts_perf_03_memory_vs_np` | Solver memory vs. the ratio $n/p$ |
| `demo_ts_perf_04_recovery_vs_dt_ratio` | Exact support recovery vs. $n/(s \log p)$, and the Donoho–Tanner diagram |
| `demo_ts_perf_05_null_counts_vs_nhg` | Null variables vs. the negative hypergeometric distribution of the T-Rex theory |

The cross-language checks of solver equivalence (TLARS, TLASSO and TENET against R, plus the TENET/TENET_AUG probe)
live in the test suite of the TRexSelector library (`TRexSelector/cpp/tests/validation/tsolvers/`).

---

### `trex_selector_methods/`

[trex_selector_methods/](trex_selector_methods/README.md) holds five variants of the T-Rex selector, each in its own
sub-directory of `ad/` (augmented dummies), while `sd/` (sparse dummies) and `vd/` (virtual dummies) are reserved for
later demos. Most demos run Monte Carlo (MC) simulations and write their results
to the `simulation_results/` folder next to their source.

| Suite | Demos | What the demos cover |
| --- | --- | --- |
| [ad/trex_core/](trex_selector_methods/ad/trex_core/README.md) | 15 | The classical T-Rex selector: single runs, MC studies with fixed and variable support, L-loop strategies, dummy distributions, memory-mapped designs, scalability, target-FDR and sample-size sweeps, the global null, fixed designs, noise types and the thread speed-up |
| [ad/trex_da/](trex_selector_methods/ad/trex_da/README.md) | 9 | The dependency-aware T-Rex selector: first-order autoregressive (AR(1)), equicorrelated, nearest-neighbor, block-diagonal and group correlation structures, and the thread speed-up |
| [ad/trex_gvs/](trex_selector_methods/ad/trex_gvs/README.md) | 9 | The T-Rex selector for grouped variable selection with the terminating elastic net (TENET), its augmented form TENET_AUG and the informed elastic net variant TIENET_AUG on Hastie, scattered, mixed, negative-trap, t-distributed, AR(1), autoregressive moving-average (ARMA) and block-benchmark designs, and the thread speed-up |
| [ad/trex_screening/](trex_selector_methods/ad/trex_screening/README.md) | 8 | Ultra-high-dimensional screening with T-Rex: in-memory and memory-mapped screening, correlated designs, biobank-scale pipelines, solver backends and the thread speed-up of both screening selectors |
| [ad/trex_spca/](trex_selector_methods/ad/trex_spca/README.md) | 3 | Sparse PCA with T-Rex: two MC studies compare it with ordinary and oracle PCA and sweep the proportion of explained variance (PEV), and a third demo measures the thread speed-up |
