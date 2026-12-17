# ML Methods: Demos

## Overview

This folder contains the C++ demos for the `trex::ml_methods` layer of the TRexSelector library.

The layer provides the numerical and preprocessing components that support the higher-level workflows of the
Terminating-Random Experiments (T-Rex) selector, including column scaling, singular value decomposition (SVD),
principal component analysis (PCA), ridge regression, model parameter selection based on k-fold cross-validation, and
hierarchical agglomerative clustering (HAC).

Each method family has its own subfolder. Demo programs illustrate usage and interface behavior. Cross-language
correctness checks against R references live in the TRexSelector library's own test suite (`cpp/tests/validation/`),
run on demand via its `run_validations` target, rather than in this examples package.

---

## Category overview

| Category | Folder | Demos | Purpose |
| -------- | ------ | ----- | ------- |
| **Scaler Methods** | [scaler_methods/](scaler_methods/README.md) | `demo_mlm_scaler_01` | Column normalization utilities, including Z-score and Lp-norm scaling |
| **PCA** | [pca/](pca/README.md) | `demo_mlm_pca_01` | PCA |
| **SVD** | [svd/](svd/README.md) | `demo_mlm_svd_01` | SVD for stable matrix computations |
| **Ridge Regression** | [ridge_regression/](ridge_regression/README.md) | `demo_mlm_ridge_01` | L2-penalized least-squares regression |
| **Model Selection** | [model_selection/](model_selection/README.md) | `demo_mlm_ms_01_ridge_cv`, `demo_mlm_ms_02_elastic_net_cv` | Cross-validation workflows for regularized regression methods |
| **HAC Clustering** | [hac_clustering/](hac_clustering/README.md) | `demo_mlm_hac_01`, `demo_mlm_hac_02_mmap` | HAC, including large-scale memory-mapped workflows |

---

## Architecture context

These components form the `ml_methods` layer in the project structure:

```txt
utils -> ml_methods -> tsolvers -> trex_selector_methods -> demos
```

In particular:

- scaler methods support feature normalization before downstream modeling,
- SVD and ridge-related tools support stable regression and dimensionality-reduction workflows,
- HAC clustering supports grouped-variable workflows such as grouped variable selection (GVS).

---

## Building

```bash
cd TRexSelector_Examples/cpp
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="<path-to-TRexSelector>/cpp/install"
cmake --build build/release
```

The `release` preset (`cmake --preset release && cmake --build --preset release-build`) builds the same tree when
the library is installed next to the repository, as described in the [C++ README](../README.md).

---

## Running

Run any demo executable from the build tree. For example:

```bash
./build/release/bin/ml_methods/pca/demo_mlm_pca_01/demo_mlm_pca_01
```

---

## Folder contents

```txt
ml_methods/
  ├── README.md
  ├── CMakeLists.txt
  ├── scaler_methods/
  ├── pca/
  ├── svd/
  ├── ridge_regression/
  ├── model_selection/
  └── hac_clustering/
```
