# Classical T-Rex Selector: R Demonstration Suite

## Purpose

R example programs for the classical **Terminating-Random Experiments Selector (T-Rex Selector)**, built on the
**TRexSelector** R package.

```r
library(TRexSelector)

ctrl     <- trex_control(tFDR = 0.1, solver_type = "TLARS", K = 20L)
selector <- trex_selector(X, y, ctrl)
selector$select()
selector$selected_indices          # 1-based selected support
metric_fdp(selector$selected_indices, true_support)
metric_tpp(selector$selected_indices, true_support)
```

The suite mirrors the C++ demos in
[cpp/trex_selector_methods/ad/trex_core/](../../../../cpp/trex_selector_methods/ad/trex_core/README.md). That README
gives the statistical model, the notation and the definitions of the false discovery rate (FDR) and the true positive
rate (TPR). The demos cover

- single runs and memory-mapped (mmap) workflows,
- Monte Carlo (MC) studies with fixed and variable support, L-loop strategy and dummy distribution comparisons,
- a scalability benchmark and a thread speed-up demo,
- sweeps of the target FDR and of the sample size, the global null, fixed designs and noise types.

The folder layout mirrors the C++ suite, with one subfolder per demo (each with its own `README.md` and
`simulation_results/`) plus the suite-level helpers and scripts.

```txt
trex_core/
  ├── README.md
  ├── trex_sim_utils.R                 <- suite-level MC / DGP helpers
  ├── trex_plt_utils.R                 <- plotter behind each demo's generate_plots.sh
  ├── generate_corr_plots.sh           <- correlation heatmaps of the designs (dgp_corr_plots/)
  ├── run_overnight.sh                 <- the suite's Monte Carlo demos as a batch
  ├── demo_trex_01_single_run/
  │   ├── demo_trex_01_single_run.R
  │   ├── README.md
  │   └── simulation_results/          <- data/
  ├── demo_trex_02_mc_sim_fixed_support/
  │   ├── demo_trex_02_mc_sim_fixed_support.R
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/          <- data/ + plots/
  ├── demo_trex_03_mc_sim_variable_support/     <- as demo 02
  ├── demo_trex_04_mc_sim_lloop_strategies/     <- as demo 02
  ├── demo_trex_05_mc_sim_dummy_distributions/  <- as demo 02
  ├── demo_trex_06_mmap/                        <- as demo 01
  ├── demo_trex_07_mc_sim_mmap/                 <- as demo 02
  ├── demo_trex_08_mc_sim_scalability/          <- as demo 02
  ├── demo_trex_09_mc_sim_target_fdr/           <- as demo 02
  ├── demo_trex_10_mc_sim_dt_ratio/             <- as demo 02
  ├── demo_trex_11_thread_speedup/              <- as demo 01
  ├── demo_trex_12_mc_sim_global_null/          <- as demo 02
  ├── demo_trex_13_mc_sim_fixed_design/         <- as demo 02
  ├── demo_trex_14_mc_sim_fixed_designs/        <- as demo 02
  └── demo_trex_15_mc_sim_noise_types/          <- as demo 02
```

---

## Demos

| # | Folder | Description | cpp counterpart |
|---|---|---|---|
| 01 | [demo_trex_01_single_run](demo_trex_01_single_run/) | Single run in a low- and a high-dimensional setting with a fixed true support (TLARS), illustrating the reporting of the internal statistics `Phi_prime`, `Phi_mat`, `FDP_hat_mat`, `R_mat`, `voting_grid` | `demo_trex_01_single_run` |
| 02 | [demo_trex_02_mc_sim_fixed_support](demo_trex_02_mc_sim_fixed_support/) | MC simulation with fixed support (drawn once with seed 24): 14 solvers x signal-to-noise ratio (SNR) sweep {0.1, 0.5, 1.0, 2.0, 5.0}, with averaged FDR/TPR per solver x SNR | `demo_trex_02_mc_sim_fixed_support` |
| 03 | [demo_trex_03_mc_sim_variable_support](demo_trex_03_mc_sim_variable_support/) | MC simulation with support (and optionally coefficients) redrawn each trial: 14 solvers x 21 SNR values {0.1, 0.2, …, 2.0, 5.0}, with averaged FDR / TPR / Avg L / Avg T | `demo_trex_03_mc_sim_variable_support` |
| 04 | [demo_trex_04_mc_sim_lloop_strategies](demo_trex_04_mc_sim_lloop_strategies/) | MC comparison of the six L-loop strategies (STANDARD, HCONCAT, PERMUTATION, PERMUTATION_SEEDED, SEEDED, SKIPL at 5p/10p/20p) across 4 base solvers (TLARS/TOMP/TAFS rho_afs=0.3 and TLARS_STAG, TLARS with the stagnation stop). The setting is n=300, p=1,000, s=10 with 21 SNR values and random support (a block-support call is available), and each solver writes one result file pair. The fixed-budget SKIPL FDR overshoot under TLARS comes from the missing stagnation stop, not from the least-angle regression (LARS) path | `demo_trex_04_mc_sim_lloop_strategies` |
| 05 | [demo_trex_05_mc_sim_dummy_distributions](demo_trex_05_mc_sim_dummy_distributions/) | MC comparison of 12 dummy distribution variants (Normal, Uniform, Rademacher, Student t with df 3/5, Laplace, Gumbel, Triangle, Logistic, Mammen, constrained sparse Rademacher s=0.1, uniform on the sphere with dim=5) across 3 base solvers (TLARS/TOMP/TAFS rho_afs=0.3) with the STANDARD L-loop strategy held fixed. The setting is n=300, p=1,000, s=10 with 7 SNR values, and each solver writes one result file pair | `demo_trex_05_mc_sim_dummy_distributions` |
| 06 | [demo_trex_06_mmap](demo_trex_06_mmap/) | Memory-mapped usage patterns. Part A runs in-memory X with `use_memory_mapping = TRUE` (internal D-mmap and solver serialization), Part B a fully memory-mapped X via `mem_matrix_from()` / `mem_matrix()` | `demo_trex_06_mmap` |
| 07 | [demo_trex_07_mc_sim_mmap](demo_trex_07_mc_sim_mmap/) | MC verification of the D-mmap + solver-serialization pipeline (TLARS only, fixed support seed 24, SNR {0.1, 0.5, 1.0, 2.0, 5.0}, `tloop_max_stagnant_steps = 7`, `opt_thresh = 0.75`). Part A (C++ Part C) runs in-memory X, Part B (C++ Part D) a per-trial temporary mmap-backed X/y with exception-safe cleanup | `demo_trex_07_mc_sim_mmap` |
| 08 | [demo_trex_08_mc_sim_scalability](demo_trex_08_mc_sim_scalability/) | Scalability benchmark on the fully memory-mapped pipeline in two blocks. The base block crosses n in {300, 1,000, 2,000, 5,000} with p in {1,000, 10,000, 100,000, 150,000} (dummy cap 10), and the large-p block runs n = 300 with p in {100,000, 1,000,000} (dummy cap 5). It runs 3 base solvers (TLARS/TOMP/TAFS rho_afs=0.3) with num_MC=10 sequential trials per cell, a resumable per-trial cache and a disk pre-flight per point, and it records timing, memory, and FDR/TPR | `demo_trex_08_mc_sim_scalability` |
| 09 | [demo_trex_09_mc_sim_target_fdr](demo_trex_09_mc_sim_target_fdr/) | Achieved FDR and TPR vs. the target FDR (tFDR) for 3 base solvers (TLARS/TOMP/TAFS rho_afs=0.3) on the demo-03 data (n = 300, p = 1,000, s = 10), SNR in {0.5, 1, 2, 5} x tFDR in {0.01, ..., 0.5} (11 levels), num_MC=200 and a seeded selector (`seeded_selector = TRUE`). | `demo_trex_09_mc_sim_target_fdr` |
| 10 | [demo_trex_10_mc_sim_dt_ratio](demo_trex_10_mc_sim_dt_ratio/) | FDR and TPR at tFDR = 0.1 vs. the sample-size ratio c = n / (s ln p) for 3 base solvers, p in {1,000, 10,000} x c in {1, ..., 10} (10 values) x SNR in {0.5, 1, 2}, num_MC=200 and a seeded selector. | `demo_trex_10_mc_sim_dt_ratio` |
| 11 | [demo_trex_11_thread_speedup](demo_trex_11_thread_speedup/) | Wall time of one selection, serially and with each thread option of `trex_control()` at 4 and 8 threads, and of 24 MC trials on 1, 4 and 8 worker processes (TLARS, n = 300, p = 1,000, s = 10, SNR = 0.5). | `demo_trex_11_thread_speedup` |
| 12 | [demo_trex_12_mc_sim_global_null](demo_trex_12_mc_sim_global_null/) | FDR, here the share of trials with any selection, and the mean number of selected variables vs. the target FDR for 3 base solvers (TLARS/TOMP/TAFS rho_afs=0.3) when y is pure noise independent of X (n = 300, p = 1,000, s = 0), tFDR in {0.01, ..., 0.5} (11 levels), num_MC=200 and a seeded selector. | `demo_trex_12_mc_sim_global_null` |
| 13 | [demo_trex_13_mc_sim_fixed_design](demo_trex_13_mc_sim_fixed_design/) | FDR and TPR on one fixed design (X drawn from seed `700024` in every trial, so only the noise varies) for 3 base solvers (TLARS/TOMP/TAFS rho_afs=0.3) with the support and control of demo 02 (n = 300, p = 1,000, s = 10), SNR in {0.1, 0.5, 1, 2, 5}, num_MC=200 and a seeded selector. | `demo_trex_13_mc_sim_fixed_design` |
| 14 | [demo_trex_14_mc_sim_fixed_designs](demo_trex_14_mc_sim_fixed_designs/) | FDR and TPR on ten fixed designs (X seeds `700024` to `700033`, num_MC=100 noise draws per design), reported as the mean and the min-max over the designs, for 3 base solvers (TLARS/TOMP/TAFS rho_afs=0.3) with the support and control of demo 02 (n = 300, p = 1,000, s = 10), SNR in {0.1, 0.5, 1, 2, 5} and a seeded selector. | `demo_trex_14_mc_sim_fixed_designs` |
| 15 | [demo_trex_15_mc_sim_noise_types](demo_trex_15_mc_sim_noise_types/) | FDR and TPR of 3 base solvers (TLARS/TOMP/TAFS rho_afs=0.3) on the demo-02 data (n = 300, p = 1,000, s = 10) under Gaussian, Student t(3) and AR(1) noise (coefficient 0.5) of equal marginal variance, SNR in {0.1, 0.5, 1, 2, 5}, num_MC=200 and a seeded selector. | `demo_trex_15_mc_sim_noise_types` |

Each demo folder has its own `README.md`.

---

## Recorded results of demos 05 and 11–15

Demos 12–15 come from reduced runs on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) with 25 Monte Carlo
trials per cell (25 noise draws per design in demo 14), while their full settings are 200 trials (100 draws per
design). Demo 05 comes from a reduced run with 25 trials per cell on library commit f4424a5f, and the timings of
demo 11 from a run on library commit a4c623c8 on an idle machine with 8 performance cores.

- **Demo 05.** TLARS, TOMP and TAFS keep the FDR at or below the target with all twelve dummy distributions at every
  SNR (at most 0.065), and the TPR curves of the distributions overlap.
- **Demo 11.** `max_inner_threads` speeds one selection up 6.4 times on 8 threads with the same selection, while
  `max_outer_threads` alone gives no speed-up (1.0).
- **Demo 12.** Under the global null the three solvers keep the FDR, the share of trials with any selection, at or
  below the target at all 11 targets. They select from tFDR 0.05 on, in one of the 25 trials at tFDR 0.05.
- **Demo 13.** On one fixed design the solvers keep the FDR at or below the target at every SNR (at most 0.068), and
  the TPR of this design lies inside the range of the ten designs of demo 14 at every SNR.
- **Demo 14.** The solvers keep the FDR at or below the target on all ten fixed designs at every SNR (at most 0.068 on
  a single design), while the TLARS TPR at SNR 0.5 ranges from 0.14 to 0.37 between the designs.
- **Demo 15.** The solvers keep the FDR at or below the target under Gaussian, Student t(3) and AR(1) noise (at most
  0.060), and at SNR 0.5 the t(3) noise gives a higher TPR than the Gaussian noise (0.24 to 0.29 against 0.19 to
  0.20).

---

## Shared utilities: `trex_sim_utils.R`

[trex_sim_utils.R](trex_sim_utils.R) holds the suite-level MC and data-generating process (DGP) helpers. It mirrors the
C++ `trex_sim_utils.hpp` and is sourced by every demo in this folder.

- **Section 1 — DGP (in-memory)**: `dgp_gauss_snr()` — independent and identically distributed (i.i.d.) N(0,1)
  predictors with SNR-calibrated noise.
- **Section 2 — DGP (out-of-core / mmap)**: `dgp_chunked_gauss_snr()` —
  chunked out-of-core DGP for massive datasets.
- **Section 3 — print helpers**: `.print_single_run()`.
- **Section 4 — MC infrastructure**:
  - `SOLVERS_DEFAULT` — 14 solver descriptors (TLARS, TLASSO, TENET,
    TSTAGEWISE, TSTEPWISE, TOMP, TGP, TACGP, TMP, TAFS with rho_afs 0.3 and
    1.0, TNCGMP variants v0/v1, TOOLS), mirroring
    `make_default_solvers_to_test()` in C++.
  - `make_mmap_trex_ctrl()` — `trex_control` builder for memory-mapped scenarios.
  - `execute_with_temp_mmap()` — lifecycle manager for temporary mmap files, in the style of Resource Acquisition Is
    Initialization (RAII).
  - `.make_trex_ctrl()` — builds a `trex_control()` from a solver descriptor.
  - `.run_mc_trex()` — parallel MC runner of `trex_selector()` on parallel socket (PSOCK) workers (`mc_map()` of
    `../../mc_runtime.R`), resumable per grid cell, and `.run_mc_trex_full_mmap()`, its fully memory-mapped twin.
  - `.resolve_num_mc()` — the number of trials, `TREX_NUM_MC` when set (smoke runs), else the demo's default.
  - `.print_solver_table()`, `.save_mc_csv()`, `.save_and_print_mc()` —
    console table plus combined `.txt` / `.csv` output.

Each demo lives in its own subfolder, so the suite-level helper is sourced as `../trex_sim_utils.R`. Most demos
also source the cross-suite helpers [../../support_generators.R](../../support_generators.R) and
[../../simulation_utils.R](../../simulation_utils.R) at the `trex_selector_methods/` level.

---

## Control parameters

All selector configuration goes through `trex_control()`. The demos use these parameters.

- `tFDR` (the target FDR),
- `solver_type` (e.g. `"TLARS"`), plus solver-specific `lambda2`, `rho_afs`,
  `ncgmp_variant`,
- `K` (number of random experiments) and `max_dummy_multiplier`,
- `lloop_strategy` (`"STANDARD"`, `"HCONCAT"`, `"PERMUTATION"`,
  `"PERMUTATION_SEEDED"`, `"SEEDED"`, `"SKIPL"`),
- `dummy_distribution` (built with `trex_dummy_distribution()`, e.g.
  `trex_dummy_distribution("STUDENT_T", df = 3)` — see demo 05),
- `use_max_T_stop`, `tloop_stagnation_stop`, `tloop_max_stagnant_steps`,
  `opt_thresh`,
- `use_memory_mapping` (activates D-mmap + solver serialization),
- `parallel_rnd_experiments`, `seed`, `verbose`.

`trex_selector(X, y, ctrl)` takes the data and this one control.

---

## Seed conventions

- **Per-trial DGP seed**: `.run_mc_trex()` derives `trial_seed = base_seed + mc - 1` and hands it to the
  data-generating factory, so trials are reproducible and independent.
- **Dummy generation**: the MC runner sets the control field `seed` to `-1L` (hardware entropy per trial), or to the
  trial seed in demos 09, 10 and 12–15 (`seeded_selector = TRUE`, demo 12 in its own trial function).
- **Random supports**: `make_support_random()` seeds with
  `seed + 500000L` (as the C++ demos, which draw with `std::mt19937(seed + 500000)`).
- **Fixed supports**: demos 02, 07 and 13–15 draw the support once with seed 24,
  while demo 01 uses the fixed C++ support {27, 149, 43, 128, 42, 4} (0-based),
  converted to 1-based R indices {28, 150, 44, 129, 43, 5}.

---

## Running and outputs

```bash
Rscript R/trex_selector_methods/ad/trex_core/demo_trex_02_mc_sim_fixed_support/demo_trex_02_mc_sim_fixed_support.R
```

Demos run from any working directory.

- **Workers.** As in the `trex_da` / `trex_gvs` demos, the optional first command-line argument sets the number of
  worker processes, else `TREX_NUM_WORKERS`, else 8 (`0` uses every core).
- **Trials.** Demos 02, 03 and 11–15 read `TREX_NUM_MC` for a short smoke run (`.resolve_num_mc()`). Demos 09 and 10
  take the number of trials as their second command-line argument, and demo 08 has its own command-line interface
  (see its README).
- **Outputs.** The MC demos write into the `simulation_results/data/` subfolder of their demo. The
  `simulation_results/` umbrella holds generated artifacts only, `data/` for tables and `plots/` for figures, as in
  the C++ suite.

The result files are

- `.txt` files with human-readable summaries,
- comma-separated values (CSV) files with tidy long-format tables for plotting and post-processing, for example
  `demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7.csv` in
  `demo_trex_02_mc_sim_fixed_support/simulation_results/data/`,
- for demo 01 (single run), one `.txt` result block per dimension setting (dual console and file output).
