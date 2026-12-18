# T-Rex Selector Demos and Simulations

This repository holds runnable examples, demos and Monte Carlo (MC) simulation studies for the
[TRexSelector](https://github.com/trexselector/TRexSelector) library, a C++20 implementation of the Terminating-Random
Experiments (T-Rex) selector family with R and Python bindings.

Each demo is a small, self-contained program or script. It generates its data, runs a selector or a building block
and explains the output. The C++, Python and R versions of a demo share its name, its data-generating process and its
control parameters.

---

## About the T-Rex Selector

The T-Rex selector performs fast variable selection with false discovery rate (FDR) control in high-dimensional
regression ([Machkour, Muma, and Palomar, 2025](https://doi.org/10.1016/j.sigpro.2025.109894)). It runs $K$ random
experiments. Each experiment appends computer-generated dummy variables to the design matrix, and a terminating
solver, such as terminating least-angle regression (T-LARS), stops early once enough dummies have entered its path. A
calibration then selects a voting threshold that aims to control the FDR at a user-chosen target level while it
maximizes the number of selected variables.

The library implements the classical T-Rex selector and several extensions, and the examples cover all of them.

---

## Demo Suites

The table links the C++ folders, the reference implementation. Python and R hold the same suites under the same paths
in [Python/](Python/) and [R/](R/), with the same demo names.

| Suite | What it shows | Demos |
| --- | --- | --- |
| [trex_core](cpp/trex_selector_methods/ad/trex_core/) | The classical T-Rex selector: single runs, FDR and true positive rate (TPR) over the signal-to-noise ratio (SNR), L-loop strategies, dummy distributions, memory-mapped designs, scalability, target-FDR and sample-size sweeps, the global null, fixed designs, noise types and the thread speed-up | 15 |
| [trex_da](cpp/trex_selector_methods/ad/trex_da/) | The dependency-aware (DA) T-Rex selector for correlated designs: first-order autoregressive (AR(1)), equicorrelated, nearest-neighbor (NN) and binary-tree (BT) corrections, block and heavy-tailed designs, prior groups and the thread speed-up | 9 |
| [trex_gvs](cpp/trex_selector_methods/ad/trex_gvs/) | The T-Rex selector for grouped variable selection (GVS) with the terminating elastic net (TENET), TENET_AUG and TIENET_AUG on grouped designs, a block benchmark and the thread speed-up | 9 |
| [trex_screening](cpp/trex_selector_methods/ad/trex_screening/) | Screen-TRex and biobank screening of ultra-high-dimensional data: in-memory and memory-mapped screening, correlated designs, biobank-scale data, solver backends and the thread speed-up of both selectors | 8 |
| [trex_spca](cpp/trex_selector_methods/ad/trex_spca/) | The T-Rex selector for sparse principal component analysis (SPCA): comparison with ordinary and oracle principal component analysis (PCA), sweeps of the proportion of explained variance (PEV) and the thread speed-up | 3 |
| [tsolvers](cpp/tsolvers/) | The twelve terminating solvers on their own, and five performance studies that compare them | 17 |
| [ml_methods](cpp/ml_methods/) | The numerical building blocks: scalers, PCA, singular value decomposition (SVD), ridge regression, cross-validation (CV) of ridge and elastic net, and hierarchical agglomerative clustering (HAC) | 8 |
| [memory_mapping](cpp/memory_mapping/) | Disk-backed memory-mapped matrices for problems larger than the random-access memory (RAM) | 1 |

Demo names follow the C++ convention `demo_<area>_NN_<topic>`, and every R and Python demo names its C++ counterpart
in its file header. Inside each language folder, `tsolvers/` and `trex_selector_methods/` follow the library layout by
dummy type. `ad/` holds the augmented-dummy (AD) demos, while `sd/` (sparse dummies) and `vd/` (virtual dummies) are
reserved for later demos.

---

## Languages

| Folder | Language | Status | Description |
| --- | --- | --- | --- |
| [cpp/](cpp/README.md) | C++20 | reference | One CMake project with all suites, built with the provided presets |
| [Python/](Python/README.md) | Python ≥ 3.10 | mirrors cpp | Demos for the `trexselector` package, imported as `import trexselector as tsn` |
| [R/](R/README.md) | R ≥ 4.3 | mirrors cpp | Demos for the `TRexSelector` package and its application programming interface (API) of R6 classes |

All three languages run the same C++ core. Their results agree up to the documented random number generator (RNG)
and indexing conventions, because C++ and Python count from 0 while R counts from 1.

Typical calls of the selector:

- C++: `TRexSelector trex(X_map, y_map, control); trex.select();` on `Eigen::Map` views of the data, with the
  classes from `trex::trex_selector_methods::ad::trex_core`
- Python: `tsn.TRexSelector(X, y, tsn.TRexControl(tFDR=0.1)).select()`
- R: `trex_selector(X, y, trex_control(tFDR = 0.1))$select()`

---

## Installation

The demos are built and checked against the library commit pinned in [LIBRARY_TARGET.txt](LIBRARY_TARGET.txt), the
release C++ 1.1.0, R 2.1.0 and Python 1.1.0. Install the library from a checkout `<library>` of
[TRexSelector](https://github.com/trexselector/TRexSelector).

- **C++**: build and install the library in `<library>/cpp`. Move an old `cpp/install` away first. The presets of
  [cpp/](cpp/README.md) expect the install at `../../TRexSelector-beyond/cpp/install`, seen from `cpp/`.

  ```bash
  cmake --preset local-install && cmake --build --preset local-install-build
  cmake --install build/release-portable
  ```

- **R**: remove `src/*.o` and `src/TRexSelector.so` of an earlier build first, then install the package and the
  plotting packages `ggplot2` and `patchwork`.

  ```bash
  R CMD INSTALL --preclean <library>/R/TRexSelector
  ```

  Alternatively, install the [TRexSelector](https://CRAN.R-project.org/package=TRexSelector) package and the plotting
  packages from the Comprehensive R Archive Network (CRAN).

  ```r
  install.packages("TRexSelector")
  install.packages(c("ggplot2", "patchwork"))
  ```

- **Python**: create a virtual environment at the repository root, where the runners and the `generate_plots.sh`
  scripts look for it.

  ```bash
  python3 -m venv .venv
  .venv/bin/pip install <library>/Python/trexselector pandas matplotlib plotly
  ```

  Alternatively, install the [trexselector](https://pypi.org/project/trexselector/) package and the plotting packages
  from the Python Package Index (PyPI).

  ```bash
  pip install trexselector pandas matplotlib plotly
  ```

---

## License

The examples are free software under the GNU General Public License (GPL), version 3 or any later version, the
same license as the TRexSelector library. See [LICENSE](LICENSE).
