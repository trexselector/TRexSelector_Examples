# Screen-TRex Selector: R Demonstration Suite

## Purpose

R example programs for **Screen-TRex**, the Terminating-Random Experiments (T-Rex) selector extended with a
variable-**screening** step for ultra-high-dimensional data. Screen-TRex is built for the regime where `p` is so large
that running the classical T-Rex selector directly is impractical (genome- or biobank-scale designs). It first
thresholds a dummy-based voting statistic `Phi_j` to screen down to a small candidate set, using either the
**Ordinary** majority-vote rule (`Phi_j > 0.5`) or a **Bootstrap-CI** rule built on a bootstrap confidence interval
(CI), plus **dependency-aware (DA)** variants meant for correlated designs. Unlike the classical T-Rex selector,
screening has no target for the false discovery rate (FDR). It reports its own *estimated FDR* alongside the
selection.

Demos 01–06 are **Monte Carlo (MC) studies** with 200 repetitions per grid point. They run their trials on spawned
R worker processes and write per-method tables (`.txt` + tidy `.csv`) into each demo's own
`simulation_results/data/` folder, with figures in `simulation_results/plots/`. Demos 07 and 08 measure the thread
speed-up of one selection and of 24 MC trials.

```r
library(TRexSelector)

# Ordinary / DA screening
ctrl <- trex_screening_control(screening_method = "TREX",  # or a DA variant
                               solver_type = "TLARS", K = 20L, seed = -1L, verbose = FALSE)
sel <- trex_screening_selector(X, y, ctrl)
sel$select()
sel$selected_indices        # 1-based screened support
sel$estimated_FDR           # procedure's self-reported FDR
sel$corr_coef_used          # estimated rho (DA variants)
metric_fdp(sel$selected_indices, true_support)
metric_tpp(sel$selected_indices, true_support)

# Biobank / Algorithm 1 (many phenotypes, one shared X)
bio_ctrl <- trex_biobank_screening_control(tFDR = 0.10, lower_bound_FDR = 0.05, upper_bound_FDR = 0.15,
                                           R_boot = 1000L, seed = -1L, verbose = FALSE)
bio <- trex_biobank_screening_selector(X, Y, bio_ctrl)
res <- bio$select()     # vector Y -> one record, matrix Y -> list of records
res[[1]]$method_used         # routing decision for phenotype 1
res[[1]]$selected_indices    # phenotype 1's 1-based selected indices
res[[1]]$estimated_FDR
```

The suite mirrors the C++ demos in
[cpp/trex_selector_methods/ad/trex_screening/](../../../../cpp/trex_selector_methods/ad/trex_screening/README.md)
one-to-one, with the same data-generating process (DGP) per demo, grids, MC counts, output file names and
comma-separated values (CSV) schemas. That README explains the statistical model, the notation, `Phi_j`, DA screening
and Algorithm 1. Support sets and selected indices are **1-based** in R, while the C++ and Python sources are 0-based.

The `screening_method` strings accepted by `trex_screening_control()` are `"TREX"` (ordinary voting-based screening)
and the DA variants `"TREX_DA_AR1"`, `"TREX_DA_EQUI"`, `"TREX_DA_BLOCK_EQUI"` and `"TREX_DA_NN"`. An
unknown string stops `trex_screening_control()` with an error that lists the accepted values.

---

## What is actually measured

Screen-TRex returns a set of variable indices, so every rate is evaluated on individual variables. A false discovery
is a selected variable that is not truly active. The figures plot the estimated FDR (dashed) against the realized FDR
(solid), because the two can diverge. The estimate lies above the realized FDR on independent designs once signal is
present and is far too optimistic under equicorrelation (demo 03).

In the biobank demos 04 and 05, the FDR and the true positive rate (TPR) of each rule are averaged **only over the
cases routed to that rule**, next to the unconditional **Usage** share. A rule that handled few cases at a
signal-to-noise ratio (SNR) point therefore gives a noisy average, and a rule that handled none gives an average over
an empty set.

---

## Folder contents

```txt
trex_screening/
  ├── README.md
  ├── trex_scr_sim_utils.R            <- DGPs, control factories, MC runners, table output
  ├── trex_scr_plt_utils.R            <- shared plotting module (sweep / biobank figures)
  ├── generate_corr_plots.sh          <- one design-correlation heatmap per DGP
  ├── run_overnight.sh                <- unattended batch runner for demos 01–06
  ├── dgp_corr_plots/                 <- scr_iid / scr_ar1 / scr_equi / scr_block_equi .png
  ├── demo_trex_scr_01_mc_sim_screen_trex/
  │   ├── demo_trex_scr_01_mc_sim_screen_trex.R
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/
  │       ├── data/                   # .txt summaries + .csv tables
  │       └── plots/                  # .png + .pdf figures
  │
  │   ... demos 02–06 follow the same layout ...
  │
  ├── demo_trex_scr_06_mc_sim_solvers/
  ├── demo_trex_scr_07_thread_speedup/
  └── demo_trex_scr_08_biobank_thread_speedup/
```

---

## Demos

Each demo folder has its own `README.md` with its DGP, control parameters, recorded results and figures.

| # | Folder | Description | Key functions |
| --- | --- | --- | --- |
| 01 | [demo_trex_scr_01_mc_sim_screen_trex/](demo_trex_scr_01_mc_sim_screen_trex/) | Ordinary vs. Bootstrap-CI screening in memory, an 8-point SNR sweep reporting FDR, TPR and estimated FDR | `trex_screening_selector()`, `trex_screening_control(use_bootstrap_ci = )` |
| 02 | [demo_trex_scr_02_mc_sim_screen_trex_mmap/](demo_trex_scr_02_mc_sim_screen_trex_mmap/) | The same SNR sweep with `use_memory_mapping = TRUE`, which keeps the dummy matrices in files on disk | `trex_screening_control(use_memory_mapping = )` |
| 03 | [demo_trex_scr_03_mc_sim_correlated/](demo_trex_scr_03_mc_sim_correlated/) | Ordinary/Bootstrap-CI vs. DA screening on correlated designs in 5 sweeps (SNR sweeps on first-order autoregressive (AR(1)) and equicorrelated data, rho sweeps on AR(1), equicorrelated and block-equicorrelated data) | `screening_method = "TREX_DA_*"`, `corr_coef_used` |
| 04 | [demo_trex_scr_04_mc_sim_biobank/](demo_trex_scr_04_mc_sim_biobank/) | Biobank Algorithm 1 in memory, SNR sweeps for one phenotype and for 5 phenotypes sharing one design, reporting Usage, FDR, TPR and estimated FDR per rule | `trex_biobank_screening_selector()`, `trex_biobank_screening_control()` |
| 05 | [demo_trex_scr_05_mc_sim_biobank_mmap/](demo_trex_scr_05_mc_sim_biobank_mmap/) | The same biobank sweeps with `use_memory_mapping = TRUE` | `trex_biobank_screening_selector()` + memory mapping |
| 06 | [demo_trex_scr_06_mc_sim_solvers/](demo_trex_scr_06_mc_sim_solvers/) | Solver backends under screening, an SNR sweep for terminating least-angle regression (TLARS), terminating adaptive forward stepwise (TAFS, shrinkage step `rho_afs = 0.3`) and terminating orthogonal matching pursuit (TOMP), Part 1 Ordinary only (3 series), Part 2 Ordinary and Bootstrap-CI (6 series) | `trex_screening_control(solver_type = , rho_afs = )` |
| 07 | [demo_trex_scr_07_thread_speedup/](demo_trex_scr_07_thread_speedup/) | Thread speed-up of Ordinary screening on the demo 01 design at SNR 1, one selection serially and with each thread option at 4 and 8 threads, and 24 MC trials on 1, 4 and 8 workers | `trex_screening_control(max_inner_threads = , parallel_rnd_experiments = , max_outer_threads = )` |
| 08 | [demo_trex_scr_08_biobank_thread_speedup/](demo_trex_scr_08_biobank_thread_speedup/) | Thread speed-up of biobank Algorithm 1 on 5 phenotypes sharing one design at SNR 1, one selection serially and with each thread option at 4 and 8 threads, and 24 MC trials on 1, 4 and 8 workers | `trex_biobank_screening_control(max_inner_threads = , parallel_rnd_experiments = , max_outer_threads = )` |

The C++ counterpart of each demo lives in the folder of the same name under
[cpp/trex_selector_methods/ad/trex_screening/](../../../../cpp/trex_selector_methods/ad/trex_screening/).

---

## Shared utilities

[trex_scr_sim_utils.R](trex_scr_sim_utils.R) mirrors the Python modules `trex_scr_common.py` and
`trex_scr_bb_common.py` and, through them, the C++ headers `trex_screening_dgps.hpp` and
`trex_screening_simulation_utils.hpp`. Every demo sources it after the family-level
[../../mc_runtime.R](../../mc_runtime.R).

- **Section 1, DGP functions.** `dgp_iid_snr()` (independent and identically distributed (i.i.d.) Gaussian),
  `dgp_ar1()`, `dgp_equi()`, `dgp_block_equi()` and `make_beta()` (evenly spaced sparse coefficients). All use
  SNR-calibrated noise, `sigma = sqrt(||X beta||^2 / (n * SNR))`.
- **Section 2, control factories.** `make_scr_trex_args()` (the base settings TLARS, K = 20, `use_max_T_stop = TRUE`)
  and `default_scr_methods()`.
- **Section 3, MC.** `run_mc_screen()` runs the trials of one grid point on parallel socket (PSOCK) workers
  via `mc_map()` and is a resumable cell of the cell cache. `save_and_print_scr_mc()` writes the console table, the
  `.txt` and the tidy `.csv`.
- **Section 4, biobank.** `biobank_single_trial()`, `biobank_multi_trial()`, `run_mc_biobank()`,
  `run_biobank_snr_cell()`, `accumulate_snr()` (Usage share plus conditional FDR and TPR per rule) and
  `save_and_print_biobank_mc()`.

[trex_scr_plt_utils.R](trex_scr_plt_utils.R) renders the figures with ggplot2 and writes the same file names as the
Python suite.

---

## Control parameters

- `trex_screening_control(use_bootstrap_ci, R_boot, ci_grid_step, screening_method, rho_thresh_da, n_blocks, ...)`
  sets the screening rule and variant. Demo 03 sets `rho_thresh_da = 0.02` and `n_blocks = 5`, the values the C++
  and Python demos set, so it screens with the same settings in all three ports.
- The same control takes the settings of `trex_control()` behind its own (`solver_type`, `K`, `rho_afs`,
  `use_memory_mapping`, `seed`, `verbose`, ...), which configure the underlying T-Rex runs as in the classical
  `trex_core/` demos.
- `trex_biobank_screening_control(tFDR, lower_bound_FDR, upper_bound_FDR, ...)` sets the target of the fallback, the
  acceptable-FDR window for Algorithm 1, the screening settings and the base settings in one control. Per
  phenotype, one Screen-TRex run yields an Ordinary and a Bootstrap-CI estimated FDR. A rule whose estimate lies in
  the window is used, and if both do, the larger estimate wins (a tie goes to Bootstrap-CI). If neither does, the
  classical T-Rex selector runs as the fallback, at the target FDR `tFDR` of the control, and so it does when the
  accepted rule selected nothing.

The biobank `select()` returns **one record for a vector `Y`** (single phenotype) or **a plain list of records for a
matrix `Y`** (one per phenotype). Each record is a named list with the fields `phenotype_index`,
`selected_indices` (1-based), `estimated_FDR`, `method_used` (`"Screen-TRex (ordinary)"`,
`"Screen-TRex (bootstrap-CI)"`, `"T-Rex (fallback)"`), `estimated_FDR_ordinary`, `estimated_FDR_bootstrap`,
`selected_indices_ordinary` / `selected_indices_bootstrap` and `fallback_used`. This matches the Python binding. A
summary table takes one line:

```r
do.call(rbind, lapply(res, function(r) {
  as.data.frame(r[c("phenotype_index", "estimated_FDR", "method_used", "fallback_used")])
}))
```

---

## Monte Carlo counts

Demos 01–06 use `num_MC = 200`, matching the C++ and Python references, and the biobank demos 04 and 05 add
`num_MC_multi = 200` and `R_boot = 1000`. Each trial builds its selector with `seed = -1L`, so the dummies come from
hardware entropy, as a valid MC FDR estimate requires. The three ports use different random number
generator (RNG) streams and mirror the seeds as labels only, so results are statistically comparable but not
bit-identical.

---

## Recorded results

The committed results of demos 01–06 come from a reduced run with 25 trials per grid point on library commit
a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demos is 200 (8 workers, 13 minutes in
total). R draws its own data from the mirrored seeds, so its cells agree with C++ and Python up to MC noise, not
exactly.

The result tables carry no standard deviations, so the comparison with C++ measures the size of the gaps and sets it
against the gaps between Python and C++. Over the 552 FDR and TPR cells of demos 01–03 and 06, the mean gap is 0.034
between R and C++ and 0.028 between Python and C++. Over the 94 FDR and TPR cells of the biobank demos in which every
port routed at least one case, it is 0.021 against 0.031. The 26 cells left out are the screening rules at SNR 0.1,
where no port routes a case, the single-phenotype fallback at SNR 2 and 5, where no port routes a case either, and
the fallback at SNR 1 in demo 04, where R and Python route no case and C++ two. Five of the 60 Usage
cells reach a binomial z above 2 against C++, at two grid points of demo 05 and one of demo 04. At SNR 1 in the
single-phenotype table of demo 05 the C++ run routes 84.0% to Ordinary and 12.0% to Bootstrap-CI, against 48.0% and
44.0% in R and 52.0% and 40.0% in C++ demo 04 on the same datasets. At SNR 0.5 in the multi-phenotype tables R routes
a single case to Ordinary in both demos (0.8% against 5.6% and 6.4% in C++), and demo 05 sends 92.8% to the
fallback against 82.4%.

Within one port, all series of a sweep share the same 25 datasets per grid point, so a gap at one grid point repeats
in every series. R's FDR at SNR 0.1 and below in demos 01, 02 and 06 is such a case. It lies above C++ in every series,
by up to 0.20. With almost no true selections the false discovery proportion of a trial is close to 0 or 1, so a
mean over 25 trials moves by about 0.1 from one set of datasets to the next. The gap is of the size the draw of R's
datasets alone produces, so it is no evidence of a difference between the ports.

The timings of demos 07 and 08 come from a run on library commit a4c623c8 on an idle machine with 8 performance
cores. On 8 threads `max_inner_threads` together with `max_outer_threads` speeds one screening up 4.69 times and one
biobank selection 5.55 times, and 8 workers run the trials 6.56 and 6.52 times as fast as one.

---

## Running and outputs

```bash
# Optional first argument = worker processes (default TREX_NUM_WORKERS, else 8, 0 = all cores)
Rscript R/trex_selector_methods/ad/trex_screening/demo_trex_scr_01_mc_sim_screen_trex/demo_trex_scr_01_mc_sim_screen_trex.R
Rscript R/trex_selector_methods/ad/trex_screening/demo_trex_scr_02_mc_sim_screen_trex_mmap/demo_trex_scr_02_mc_sim_screen_trex_mmap.R
Rscript R/trex_selector_methods/ad/trex_screening/demo_trex_scr_03_mc_sim_correlated/demo_trex_scr_03_mc_sim_correlated.R
Rscript R/trex_selector_methods/ad/trex_screening/demo_trex_scr_04_mc_sim_biobank/demo_trex_scr_04_mc_sim_biobank.R
Rscript R/trex_selector_methods/ad/trex_screening/demo_trex_scr_05_mc_sim_biobank_mmap/demo_trex_scr_05_mc_sim_biobank_mmap.R
Rscript R/trex_selector_methods/ad/trex_screening/demo_trex_scr_06_mc_sim_solvers/demo_trex_scr_06_mc_sim_solvers.R 8
Rscript R/trex_selector_methods/ad/trex_screening/demo_trex_scr_07_thread_speedup/demo_trex_scr_07_thread_speedup.R
Rscript R/trex_selector_methods/ad/trex_screening/demo_trex_scr_08_biobank_thread_speedup/demo_trex_scr_08_biobank_thread_speedup.R
R/trex_selector_methods/ad/trex_screening/run_overnight.sh               # demos 01–06
SKIP_HEAVY=1 R/trex_selector_methods/ad/trex_screening/run_overnight.sh  # without the biobank demos 04 and 05
```

Demos run from any working directory, because each resolves the shared files relative to its own location. Every
finished grid point is stored in the demo's cell cache (`simulation_results/cache/`, gitignored), so a restarted demo
resumes where it stopped. `TREX_FRESH=1` starts from scratch, and a finished demo removes its cache.

Runtimes of the recorded reduced run (25 trials per grid point) at 8 workers:

| Demo | 01 | 02 | 03 | 04 | 05 | 06 | total |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Runtime | 18 s | 19 s | 3 min 33 s | 3 min 27 s | 3 min 40 s | 1 min 16 s | 12 min 33 s |

Each demo writes into its own `simulation_results/` subfolder:

- `data/*.txt` with human-readable summary tables,
- `data/*.csv` with tidy long-format tables (`method, metric, SNR|rho, value` for the screening demos and
  `method, metric, snr, value` with a `Usage` metric for the biobank demos),
- `plots/*.png` / `*.pdf` with the figures embedded in the demo READMEs.

### Figures

Demos 01–06 have a `generate_plots.sh` that renders its figures from the saved CSVs into
`simulation_results/plots/` via the shared [trex_scr_plt_utils.R](trex_scr_plt_utils.R). Sweep results render as a
TPR panel and an FDR panel (realized solid, estimated dashed), while the biobank results add a Usage panel and shade
the routing window. The design-correlation heatmaps are suite-wide:

```bash
cd R/trex_selector_methods/ad/trex_screening/demo_trex_scr_01_mc_sim_screen_trex && ./generate_plots.sh
R/trex_selector_methods/ad/trex_screening/generate_corr_plots.sh   # -> dgp_corr_plots/*.png
```

---

## References

1. Machkour, J., Muma, M., & Palomar, D. P., "False Discovery Rate Control for Fast Screening of
   Large-Scale Genomics Biobanks.", IEEE Statistical Signal Processing Workshop (SSP), 2023,
   pp. 666–670, IEEE.
   [DOI-Link](https://doi.org/10.1109/SSP53291.2023.10207957)
