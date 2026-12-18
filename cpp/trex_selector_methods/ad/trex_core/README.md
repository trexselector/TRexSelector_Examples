# Classical T-Rex Selector: Demonstration Suite

## Overview

This folder contains C++ example programs for the classical **Terminating-Random Experiments Selector
(T-Rex Selector)**.

The demos help first-time users understand three things:

1. how to generate synthetic regression data,
2. how to run the classical T-Rex Selector in different settings,
3. how to interpret the resulting variable selections and simulation summaries.

New users start with **Demo 01** for a basic single run and continue with **Demo 02** for a Monte Carlo (MC) study
across several signal-to-noise ratios.

---

## What this folder covers

The examples study sparse variable selection in Gaussian linear regression in both:

- **low-dimensional settings**, where $(n > p)$,
- **high-dimensional settings**, where $(p > n)$.

Across the demos, the following settings vary:

- the sparsity pattern of the true coefficient vector and the support construction,
- the signal strength, the target false discovery rate (FDR) and the sample size,
- the design (redrawn per trial or fixed) and the noise distribution,
- the base solver, the L-loop strategy and the dummy distribution,
- the computational strategy (in-memory or memory-mapped workflows, threads).

The main statistical goal is to recover the active variables while controlling the FDR.

---

## Statistical model and notation

The demos work with the classical Gaussian linear model

```math
\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon},
\qquad
\boldsymbol{\varepsilon} \sim \mathcal{N}(0, \sigma^2 \boldsymbol{I}_n).
```

### Notation

- $n$: Number of observations.
- $p$: Number of variables.
- $\boldsymbol{y} \in \mathbb{R}^n$: Response vector.
- $\boldsymbol{X} \in \mathbb{R}^{n \times p}$: Design matrix.
- $\boldsymbol{\beta} \in \mathbb{R}^p$: Regression coefficient vector, $\beta_{j}$ denotes the $j$-th coefficient.
- $\boldsymbol{\varepsilon} \in \mathbb{R}^n$: Gaussian noise vector. Demo 15 also uses Student t(3) noise and
  first-order autoregressive (AR(1)) noise of the same variance.
- $s = |\mathcal{A}|$: Number of truly active variables.
- $\mathcal{A} = \lbrace j : \beta_j \neq 0\rbrace$: True support set.
- $\widehat{\mathcal{A}}$: Estimated support set returned by the selector.

### Data-generating variations

Depending on the demo, the simulation setup may use:

- **fixed or random support indices**,
- **deterministic nonzero coefficients** such as $\beta_j = 1$,
- **random nonzero coefficients**, for example drawn from $\mathcal{N}(0,1)$.

### Signal-to-noise ratio

The linear signal-to-noise ratio (SNR) is defined as

```math
\mathrm{SNR} = \frac{\mathrm{Var}(\boldsymbol{X}\boldsymbol{\beta})}{\mathrm{Var}(\boldsymbol{\varepsilon})}.
```

For a fixed design matrix $\boldsymbol{X}$ and coefficient vector $\boldsymbol{\beta}$, the noise variance
$\sigma^2$ is adjusted to match a desired target SNR.

Typical SNR values used in the demos are

```math
\left\lbrace 0.1, 0.5, 1, 2, 5 \right\rbrace,
```

which range from weak to strong signal settings.

---

## Statistical targets

The selector aims to identify relevant variables while controlling false discoveries.

### False Discovery Rate

```math
\mathrm{FDR}
=
\mathbb{E}
\left[
\frac{|\widehat{\mathcal{A}} \setminus \mathcal{A}|}
{\max\{1, |\widehat{\mathcal{A}}|\}}
\right].
```

In the simulations, the target level is called the **target FDR (tFDR)**, typically

```math
\alpha = 0.1.
```

### True Positive Rate

```math
\mathrm{TPR}
=
\mathbb{E}
\left[
\frac{|\mathcal{A} \cap \widehat{\mathcal{A}}|}
{\max\{1, |\mathcal{A}|\}}
\right].
```

Informally:

- the **FDR** is the expected proportion of false discoveries among all discoveries,
- the **true positive rate (TPR)** is the expected proportion of true positives among all true signals.

A good procedure keeps FDR below the target level while achieving high TPR.

---

## Start here

For first use, the following order is recommended:

1. **Demo 01 — Single Run**
   Best starting point. Shows the basic workflow in one low-dimensional and one high-dimensional example.

2. **Demo 02 — Monte Carlo, Fixed Support**
   Shows how performance changes across SNR values and provides aggregated FDR/TPR output.

3. **Demo 06 — Memory-Mapped Single Run**
   Useful for large-data workflows or settings with limited random-access memory (RAM). A solid-state drive (SSD)
   shows its full power.

---

## Demonstration structure

Each demo subfolder typically contains:

- **`demo_*.cpp`**: the source file for the demo.
- **`README.md`**: a description of the scenario and the main interpretation.
- **`generate_plots.sh`** (MC demos 02–05, 07–10, 12–15): thin wrapper that renders the
  demo's figures via the suite-level [trex_plt_utils.py](trex_plt_utils.py).
- **`simulation_results/`**: generated artifacts only, split into
  - **`data/`** — text summaries and comma-separated values (CSV) tables written by the demo binary,
  - **`plots/`** — figures (png/pdf, html on request) written by the plotting scripts.

Everything under `simulation_results/` is machine-generated and can be
regenerated. Source files (demo code, plot scripts) never live there. This makes
each demo self-contained and easier to inspect independently.

---

## Demo descriptions

| # | Name | Purpose | Setting | Main parameters |
|---|------|---------|---------|-----------------|
| **01** | Single Run | Demonstrates basic T-Rex usage | One low-dimensional and one high-dimensional scenario | $n \in \lbrace150, 5{,}000\rbrace$, $p \in \lbrace300, 1{,}000\rbrace$, $s = 6$, SNR = 1.0, tFDR = 0.1 |
| **02** | MC: Fixed Support | Studies FDR/TPR over an SNR range for 14 base solvers | Moderate dimension, fixed random support | $n = 300$, $p = 1{,}000$, $s = 10$ (fixed, random indices, seed 24), SNR $\in \lbrace0.1, 0.5, 1, 2, 5\rbrace$, tFDR = 0.1, MC = 200 |
| **03** | MC: Variable Support | Studies FDR/TPR/L/T when support indices are redrawn per trial | Moderate dimension, variable support indices | $n = 300$, $p = 1{,}000$, $s = 10$ (cardinality fixed, indices vary per trial), 21-point SNR grid $\lbrace0.1,\ldots,2.0, 5.0\rbrace$, tFDR = 0.1, MC = 200 |
| **04** | MC: L-loop Strategies | Compares the 6 L-loop strategy types across 4 base solvers (TLARS/TOMP/TAFS and TLARS_STAG, TLARS with the stagnation stop) | Moderate dimension, random support | $n = 300$, $p = 1{,}000$, $s = 10$, 21-point SNR grid, tFDR = 0.1, MC = 200, 8 strategy rows (incl. SKIPL 5p/10p/20p) × 4 solvers (one file pair each) |
| **05** | MC: Dummy Distributions | Compares dummy distribution shapes across 3 base solvers (TLARS/TOMP/TAFS, STANDARD L-loop fixed) | Moderate dimension, random support | $n = 300$, $p = 1{,}000$, $s = 10$, SNR $\in \lbrace0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$, tFDR = 0.1, MC = 200, 12 distribution rows (Normal … UnifSphere_d5) × 3 solvers (one file pair each) |
| **06** | Memory-Mapped Single Run | Demonstrates memory-mapped (mmap) workflows | Larger data and reduced RAM usage | Two scenarios ($n=5{,}000,p=1{,}000$ and $n=1{,}000,p=5{,}000$): in-memory X + D mmap, and full X+D mmap pipeline |
| **07** | MC: Memory-Mapped | Studies FDR/TPR of TLARS under memory-mapped execution | Moderate dimension, mmap pipeline | $n = 300$, $p = 1{,}000$, $s = 10$, SNR $\in \lbrace0.1,0.5,1,2,5\rbrace$, MC = 200 (Demo C and Demo D), mmap storage on disk |
| **08** | MC: Scalability | Measures runtime and memory as $n$ and $p$ grow, up to designs larger than RAM (TLARS/TOMP/TAFS) | Fully memory-mapped pipeline, out-of-core | Base block $n \in \lbrace300, \ldots, 5{,}000\rbrace$, $p \in \lbrace1{,}000, \ldots, 150{,}000\rbrace$ (dummy cap 10) and large-p block $n = 300$, $p \in \lbrace100{,}000, 1{,}000{,}000\rbrace$ (dummy cap 5), $s = 10$, SNR = 1, tFDR = 0.1, MC = 10 sequential trials per grid point |
| **09** | MC: Target FDR | Measures the achieved FDR and TPR as the target FDR is swept (TLARS/TOMP/TAFS) | Moderate dimension, variable support indices, paired data along tFDR | $n = 300$, $p = 1{,}000$, $s = 10$, SNR $\in \lbrace0.5, 1, 2, 5\rbrace$, tFDR $\in \lbrace0.01, \ldots, 0.5\rbrace$ (11 values), MC = 200 |
| **10** | MC: Sample-Size Ratio | Measures FDR and TPR against $n / (s \ln p)$ at tFDR = 0.1 (TLARS/TOMP/TAFS) | Varying $n$ for two $p$, variable support indices | $p \in \lbrace1{,}000, 10{,}000\rbrace$, $n = \operatorname{round}(c \, s \ln p)$ with $c \in \lbrace1, \ldots, 10\rbrace$ (10 values), $s = 10$, SNR $\in \lbrace0.5, 1, 2\rbrace$, MC = 200 |
| **11** | Thread Speed-up | Times one selection serially and with each thread option at 4 and 8 threads, and 24 MC trials on 1, 4 and 8 workers, with TLARS | Moderate dimension, fixed random support | $n = 300$, $p = 1{,}000$, $s = 10$ (fixed, random indices, seed 24), SNR = 0.5, tFDR = 0.1, MC = 24 |
| **12** | MC: Global Null | Measures the FDR, here the share of trials with any selection, and the mean number of selected variables when $\boldsymbol{y}$ is pure noise (TLARS/TOMP/TAFS) | Moderate dimension, no active variable, paired data along tFDR | $n = 300$, $p = 1{,}000$, $s = 0$, $\boldsymbol{y} \sim \mathcal{N}(0, I_n)$ independent of $\boldsymbol{X}$, tFDR $\in \lbrace0.01, \ldots, 0.5\rbrace$ (11 values), MC = 200 |
| **13** | MC: Fixed Design | Studies FDR/TPR over an SNR range on one design matrix that stays fixed while only the noise varies (TLARS/TOMP/TAFS) | Moderate dimension, one fixed design, fixed random support | $n = 300$, $p = 1{,}000$, $s = 10$ (fixed, random indices, seed 24, as in demo 02), design seed `700024`, SNR $\in \lbrace0.1, 0.5, 1, 2, 5\rbrace$, tFDR = 0.1, MC = 200 |
| **14** | MC: Ten Fixed Designs | Studies FDR/TPR per design over an SNR range on ten fixed designs and reports the mean and the min-max over the designs (TLARS/TOMP/TAFS) | Moderate dimension, ten fixed designs, fixed random support | $n = 300$, $p = 1{,}000$, $s = 10$ (fixed, random indices, seed 24, as in demo 02), design seeds `700024` to `700033`, SNR $\in \lbrace0.1, 0.5, 1, 2, 5\rbrace$, tFDR = 0.1, 10 designs × 100 noise draws |
| **15** | MC: Noise Types | Studies FDR/TPR over an SNR range under Gaussian, Student t(3) and AR(1) noise of equal variance (TLARS/TOMP/TAFS) | Moderate dimension, fixed random support, new design per trial | $n = 300$, $p = 1{,}000$, $s = 10$ (fixed, random indices, seed 24, as in demo 02), SNR $\in \lbrace0.1, 0.5, 1, 2, 5\rbrace$, AR(1) coefficient 0.5, tFDR = 0.1, MC = 200 |

---

## Folder contents

```txt
trex_core/
  ├── README.md
  ├── CMakeLists.txt
  ├── trex_sim_utils.hpp                <- shared MC / output helpers (C++)
  ├── trex_plt_utils.py                 <- shared plotting module (all tidy-CSV demos)
  ├── merge_result_files.py             <- merges the tables of a TREX_SOLVERS run into the full tables
  │
  ├── demo_trex_01_single_run/
  │   ├── demo_trex_01_single_run.cpp
  │   ├── README.md
  │   └── simulation_results/
  │       └── data/
  │           ├── d01_trex_basic_n150_p300.txt
  │           └── d01_trex_basic_n5000_p1000.txt
  │
  ├── demo_trex_02_mc_sim_fixed_support/
  │   ├── demo_trex_02_mc_sim_fixed_support.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/
  │       ├── data/
  │       │   ├── demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7.txt
  │       │   └── demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7.csv
  │       └── plots/
  │           ├── ..._fdr_tpr_vs_snr.{png,pdf}
  │           └── ..._fdr_tpr_vs_snr_grouped.{png,pdf}
  │
  ├── demo_trex_03_mc_sim_variable_support/
  │   ├── demo_trex_03_mc_sim_variable_support.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  │
  ├── demo_trex_04_mc_sim_lloop_strategies/
  │   ├── demo_trex_04_mc_sim_lloop_strategies.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  │
  ├── demo_trex_05_mc_sim_dummy_distributions/
  │   ├── demo_trex_05_mc_sim_dummy_distributions.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  │
  ├── demo_trex_06_mmap/
  │   ├── demo_trex_06_mmap.cpp
  │   ├── README.md
  │   └── simulation_results/          <- data/
  │
  ├── demo_trex_07_mc_sim_mmap/
  │   ├── demo_trex_07_mc_sim_mmap.cpp
  │   ├── generate_plots.sh
  │   ├── README.md
  │   └── simulation_results/          <- data/ + plots/
  │
  ├── demo_trex_08_mc_sim_scalability/
  │   ├── demo_trex_08_mc_sim_scalability.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  │
  ├── demo_trex_09_mc_sim_target_fdr/
  │   ├── demo_trex_09_mc_sim_target_fdr.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  │
  ├── demo_trex_10_mc_sim_dt_ratio/
  │   ├── demo_trex_10_mc_sim_dt_ratio.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  │
  ├── demo_trex_11_thread_speedup/
  │   ├── demo_trex_11_thread_speedup.cpp
  │   ├── README.md
  │   └── simulation_results/          <- data/
  │
  ├── demo_trex_12_mc_sim_global_null/
  │   ├── demo_trex_12_mc_sim_global_null.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  │
  ├── demo_trex_13_mc_sim_fixed_design/
  │   ├── demo_trex_13_mc_sim_fixed_design.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  │
  ├── demo_trex_14_mc_sim_fixed_designs/
  │   ├── demo_trex_14_mc_sim_fixed_designs.cpp
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  │
  └── demo_trex_15_mc_sim_noise_types/
      ├── demo_trex_15_mc_sim_noise_types.cpp
      ├── README.md
      ├── generate_plots.sh
      └── simulation_results/          <- data/ + plots/
```

---

## Example results

The following comes from **Demo 02**, which evaluates performance across several SNR levels for multiple base
solvers within the T-Rex framework. The table quotes the TLARS results, and the demo's `simulation_results/` files
hold all 14 solvers. The recorded numbers come from a reduced run with 25 Monte Carlo trials per SNR level on library
commit f4424a5f (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

| SNR | FDR (TLARS) | TPR (TLARS) |
| ----- | ------------- | ------------- |
| 0.1 | 0.0400      | 0.0000      |
| 0.5 | 0.0000      | 0.1840      |
| 1.0 | 0.0319      | 0.7400      |
| 2.0 | 0.0382      | 0.9800      |
| 5.0 | 0.0109      | 1.0000      |

### Interpretation

- FDR remains below the target level $\text{tFDR} = 0.1$ across all listed SNR values.
- TPR increases strongly as the signal becomes easier to detect.
- At very low SNR, recovery is difficult.
- At moderate to high SNR, the procedure recovers most or all active variables.

This is the expected pattern for a method that aims to control the FDR while gaining power as signal strength
increases.

### Demos 05 and 11–15

Demos 12–15 come from reduced runs on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) with 25 Monte Carlo
trials per cell (25 noise draws per design in demo 14), while their full settings are 200 trials (100 draws per
design). Demo 05 comes from a reduced run with 25 trials per cell on library commit f4424a5f, and the timings of
demo 11 from a run on library commit a4c623c8 on an idle machine with 8 performance cores.

- **Demo 05.** TLARS, TOMP and TAFS keep the FDR at or below the target with all twelve dummy distributions at every
  SNR (at most 0.080), and the TPR curves of the distributions overlap.
- **Demo 11.** `max_inner_threads` speeds one selection up 6.5 times on 8 threads with the same selection, while
  `max_outer_threads` alone gives no speed-up (1.0).
- **Demo 12.** Under the global null the three solvers keep the FDR, the share of trials with any selection, at or
  below the target at all 11 targets, and TOMP and TAFS select nothing up to tFDR 0.4.
- **Demo 13.** On one fixed design the solvers keep the FDR at or below the target at every SNR (at most 0.055), and
  this design gives the highest TPR at SNR 0.5 among the ten designs of demo 14.
- **Demo 14.** The solvers keep the FDR at or below the target on all ten fixed designs at every SNR (at most 0.074 on
  a single design), while the TLARS TPR at SNR 0.5 ranges from 0.19 to 0.37 between the designs.
- **Demo 15.** The solvers keep the FDR at or below the target under Gaussian, Student t(3) and AR(1) noise (at most
  0.089), and at SNR 0.5 the t(3) noise gives a higher TPR than the Gaussian noise (0.27 to 0.33 against 0.14 to
  0.21).

---

## Building the demos

From the C++ workspace root, or with the presets of [cpp/README.md](../../../README.md):

```bash
cd TRexSelector_Examples/cpp
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_PREFIX_PATH="<path-to-TRexSelector>/cpp/install"
cmake --build build/debug
```

The executables are written under `build/debug/bin/`, mirroring the source-tree layout:

```txt
build/debug/bin/trex_selector_methods/ad/trex_core/<demo_folder>/<demo_name>
```

---

## Running a demo

For example, to run Demo 02:

```bash
./build/debug/bin/trex_selector_methods/ad/trex_core/demo_trex_02_mc_sim_fixed_support/demo_trex_02_mc_sim_fixed_support
```

The program writes its output to the console and stores result files in its demo folder. Any graphics library can
plot them, such as Python's `matplotlib`, R's `ggplot2` or C++'s `matplot++`.

Two environment variables control the Monte Carlo demos.

- `TREX_NUM_WORKERS` sets the number of Open Multi-Processing (OpenMP) threads of the trial loops (default 8, `0`
  uses every processor).
- `TREX_NUM_MC` replaces the number of trials of demos 02, 03 and 11–15 for a short smoke run. It enters the cache
  fingerprint, so a smoke run never restores the cells of a full run. Demos 09 and 10 take the number of trials as
  their first command-line argument instead, and demo 08 has its own command-line interface (see its README).

Example output location:

```txt
demo_trex_02_mc_sim_fixed_support/simulation_results/data/
  ├── demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7.txt
  └── demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7.csv
```

### Output files

Each demo's `simulation_results/` folder holds machine-generated artifacts only:

- **`data/`** — `.txt` files (human-readable summaries) and `.csv` files
  (tidy tables for plotting and post-processing), written by the demo binary.
- **`plots/`** — figures (`.png`/`.pdf`) rendered from the `data/` CSVs by each
  demo's `generate_plots.sh` via the shared
  [trex_plt_utils.py](trex_plt_utils.py). With `--plotly` the same script also writes
  interactive Plotly `.html` twins, which are **not committed** (each embeds a full copy
  of plotly.js).

---

## Notes for new users

- Start with **Demo 01** if you only want to verify that the pipeline works.
- Use **Demo 02** and **Demo 03** to study statistical behavior across repeated simulations.
- Use **Demo 06** and **Demo 07** if you are interested in larger problem sizes or disk-backed workflows.
- Check the local `README.md` inside each demo folder for scenario-specific details.

---

## References

- The main T-Rex Selector implementation and its methodological background are documented in the
  [TRexSelector](https://github.com/trexselector/TRexSelector) library, whose README covers the architecture, the
  dependencies and the packages.
- The [repository README](../../../../README.md) gives an overview of all demo suites.
