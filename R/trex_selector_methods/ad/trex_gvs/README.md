# T-Rex+GVS: Grouped Variable Selection — R Demonstration Suite

> Every demo calls `trex_gvs_selector(X, y, trex_gvs_control(...))$select()` and evaluates the selection with
> `metric_fdp()` / `metric_tpp()`.

## Purpose

R demos and Monte Carlo (MC) simulations for the **Terminating-Random Experiments (T-Rex) selector with Grouped
Variable Selection (GVS)**, in short T-Rex+GVS, on designs where the active variables cluster into groups. The folder
layout mirrors the C++/Python suites one-to-one, with one subfolder per demo plus a single consolidated
data-generating process (DGP) file and a shared simulation-common file.

```txt
trex_gvs/
  ├── README.md
  ├── trex_gvs_dgps.R                 <- all scenario DGPs (one file)
  ├── trex_gvs_sim_common.R           <- shared sweep driver + result writers
  ├── trex_gvs_plt_utils.R            <- shared plotting module (heatmaps / bars / line plots)
  ├── generate_corr_plots.sh          <- renders dgp_corr_plots/ (one figure per DGP)
  ├── dgp_corr_plots/                 <- design-correlation heatmaps per DGP
  ├── run_overnight.sh                <- batch runner: demos 01–08, then the correlation heatmaps
  ├── demo_trex_gvs_01_mc_sim_hastie_en_blocks/
  │   ├── demo_trex_gvs_01_mc_sim_hastie_en_blocks.R
  │   ├── README.md
  │   ├── generate_plots.sh
  │   └── simulation_results/
  ├── demo_trex_gvs_02_mc_sim_scattered_blocks/
  │   └── ...
  ├── demo_trex_gvs_08_mc_sim_block_bench/
  └── demo_trex_gvs_09_thread_speedup/  <- tables only, no generate_plots.sh
```

Demos 01–07 each run a single MC **2-D signal-to-noise ratio (SNR) × correlation sweep** comparing the three
solver variants **TENET** (elastic net (EN)), **TENET_AUG** (EN, row-augmented solver) and **TIENET_AUG** (informed
elastic net (IEN), augmented solver). Demo 01 adds three fixed-operating-point comparisons, `lambda2_method`,
`hc_linkage` and the clustering cut (Part 4). The typical fixed settings are n = 200, p = 500, a target false
discovery rate (FDR) of $\mathrm{tFDR} = 0.1$, K = 20, `corr_max = 0.98` and 200 MC runs.

The shared `.gvs_select()` adapter sets the solver and the $\lambda_2$ rule explicitly, as the C++ and Python
suites do. The IEN rows run TIENET_AUG. The EN rows choose $\lambda_2$ by `CV_1SE_CCD`, and the IEN rows by
`CV_1SE_IEN_CCD`, the rule built for the IEN geometry, to which the library maps `CV_1SE_CCD` on the IEN track anyway.
Demos 01–07 raise its $\lambda_1$ support cap to `cv_dfmax_ratio = 1.0` ($n_{\mathrm{train}} = 180$ variables),
because six of them have a true support of $s = 150$, above the default cap of $0.8\, n_{\mathrm{train}} = 144$.
Demo 08 keeps the default. Demo 01's `lambda2_method` comparison adds the second IEN rule `CV_1SE_TIK_SVD`, which
the library refuses once the groups hold $n_{\mathrm{train}}$ or more within-group contrasts.

Dependencies are `TRexSelector` and `parallel`. Each demo sources:

- [trex_gvs_dgps.R](trex_gvs_dgps.R), all scenario generators in one file (mirrors the C++ `trex_gvs_dgps.hpp`),
- [trex_gvs_sim_common.R](trex_gvs_sim_common.R), the 2-D sweep driver, the matrix and table renderers and the
  `.txt`/`.csv` result writers (mirrors the Python `gvs_sim_common.py`),
- [../../mc_runtime.R](../../mc_runtime.R), the parallel socket (PSOCK) workers and the cell cache,
- in demos 01–07, [../../support_generators.R](../../support_generators.R) and
  [../../simulation_utils.R](../../simulation_utils.R), which provide the `.run_mc_*()` TENET/TENET_AUG/TIENET_AUG
  wrappers and the `.gvs_select()` selector adapter.

The block runner and metrics of demo 08 and the timing loops of demo 09 live in the demo files. Each demo writes its
result tables to `simulation_results/data/` as `.txt` + `.csv`.

---

## Demos

| # | Scenario | Sweeps | DGP (in `trex_gvs_dgps.R`) | cpp counterpart |
|---|---|---|---|---|
| [01](demo_trex_gvs_01_mc_sim_hastie_en_blocks/) | Hastie: 3 equicorrelated active groups of 50 (all active, s = 150) | 2-D SNR × rho, **lambda2_method**, **hc_linkage**, **cut** | `dgp_hastie_snr` | `demo_trex_gvs_01_mc_sim_hastie_en_blocks` |
| [02](demo_trex_gvs_02_mc_sim_scattered_blocks/) | Scattered-grouped: same 3 groups, members permuted across columns | 2-D SNR × rho | `dgp_scattered_grouped_snr` | `demo_trex_gvs_02_mc_sim_scattered_blocks` |
| [03](demo_trex_gvs_03_mc_sim_mixed_blocks/) | Mixed blocks: 3 active blocks (20/50/80) + 1 trap (65), random order, noise gaps | 2-D SNR × rho (5 × 7 union grid) | `dgp_mixed_blocks_snr` | `demo_trex_gvs_03_mc_sim_mixed_blocks` |
| [04](demo_trex_gvs_04_mc_sim_neg_traps/) | Negative traps: active +Z/−Z group + two inactive +Z/−Z traps (s = 100) | 2-D SNR × rho | `dgp_neg_traps_snr` | `demo_trex_gvs_04_mc_sim_neg_traps` |
| [05](demo_trex_gvs_05_mc_sim_t3_blocks/) | Heavy-tailed blocks: demo-03 geometry with Student-t(3) factors/noise | 2-D SNR × rho | `dgp_t3_equi_blocks_snr` | `demo_trex_gvs_05_mc_sim_t3_blocks` |
| [06](demo_trex_gvs_06_mc_sim_ar1_blocks/) | First-order autoregressive (AR(1)) blocks: demo-03 geometry with within-block Cor = rho^\|j−k\| | 2-D SNR × rho | `dgp_ar1_blocks_snr` | `demo_trex_gvs_06_mc_sim_ar1_blocks` |
| [07](demo_trex_gvs_07_mc_sim_arma_blocks/) | Autoregressive moving-average (ARMA) blocks: AR(1) / moving-average (MA(3)) / ARMA(2,1) active blocks + AR(1) trap | 2-D SNR × **ar_coef** | `dgp_arma_blocks_snr` | `demo_trex_gvs_07_mc_sim_arma_blocks` |
| [08](demo_trex_gvs_08_mc_sim_block_bench/) | Block benchmark: 100 blocks × 5 with 10 active, groups discovered by hierarchical agglomerative clustering (HAC) vs oracle groups | 4 methods (M1–M4) × 2 truth scenarios over a (rho × snr) grid | `dgp_block_equicorr` | `demo_trex_gvs_08_mc_sim_block_bench` |
| [09](demo_trex_gvs_09_thread_speedup/) | Thread speed-up on the Hastie design of demo 01 at SNR 2 and rho 0.99 | One selection serially and with each thread option at 4 and 8 threads, 24 trials on 1, 4 and 8 workers | `dgp_hastie_snr` | `demo_trex_gvs_09_thread_speedup` |

Each demo folder has its own `README.md`. Demo 01 runs its four parts by default, and the environment variable
`TREX_GVS_PARTS` selects a subset (`TREX_GVS_PARTS=4` runs only the clustering-cut comparison).

### Demo 08 notes (block benchmark)

Demo 08 compares four variants across two within-block truth scenarios:

- **M1** = EN + HAC-discovered groups, **M2** = EN + oracle groups, **M3** = IEN + HAC, **M4** = IEN + oracle,
- **WHOLE** (all 5 variables of a block active) is the headline scenario, and **INDIVIDUAL** (one active variable
  per block) is the cautionary appendix.

Oracle groups are supplied via `trex_gvs_control(prior_groups = ...)` with contiguous 1..G labels, while the HAC
variants discover groups from the data (`corr_max = 0.5`, single linkage). The demo reports:

- the coordinate true positive rate (TPR) and FDR,
- the block-level FDR and a scenario-specific block metric (`blk_hit` / `full_blk`),
- **purity**, computed from the per-variable cluster labels of the selector (its `assigned_groups` field),
- `T_stop` and `M_found` (number of clusters formed, its `num_groups` field).

### Group-level rates (demos 01 and 08)

Every FDR and TPR in these demos is computed over individual variables (see
[What is actually
measured](../../../../cpp/trex_selector_methods/ad/trex_gvs/README.md#what-is-actually-measured-in-these-demos)). Demo
01 Part 4 (group hit, group full, group FDR, groups formed under three clustering cuts) and demo 08 (block hit rate,
block FDR, full-block rate, purity) additionally report group-level rates.

> **T-Rex+GVS as implemented is not designed to control a group-level FDR.** It aims to control the FDR of the selected
> variables, and $\mathrm{tFDR}$ is the target for that rate only. The group- and block-level rates are descriptive,
> carry no target, and a value above $\mathrm{tFDR}$ does not indicate a loss of FDR control. With many
> singleton background groups next to a few active groups, the group FDR can be large (Demo 01 Part 4) while the
> variable-level FDR stays below the target.

---

## DGPs

All scenario generators live in the single [trex_gvs_dgps.R](trex_gvs_dgps.R)
(mirroring the C++ `trex_gvs_dgps.hpp`): `dgp_hastie_snr`,
`dgp_scattered_grouped_snr`, `dgp_mixed_blocks_snr`, `dgp_neg_traps_snr`,
`dgp_t3_equi_blocks_snr`, `dgp_ar1_blocks_snr`, `dgp_arma_blocks_snr`
(+ the `.sim_arma()` helper), and `dgp_block_equicorr`.

---

## Recorded results

Result tables are written to each demo's `simulation_results/data/` folder (`<stem>.txt` + `<stem>.csv`), with the
same stems and comma-separated values (CSV) schemas as the C++ and Python suites. Each demo's `./generate_plots.sh`
renders the figures from these tables into `simulation_results/plots/` via the shared
[trex_gvs_plt_utils.R](trex_gvs_plt_utils.R), with the same file names as the Python suite.

The recorded results of demos 01–07 come from a reduced run with 25 MC trials per grid point on library commit
f4424a5f (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting is 200. The seven demos took about 2.9 hours in
total on 8 workers. The results of demo 08 come from a full run with 200 MC trials per cell. R draws its own random
numbers, so its cells agree with C++ and Python up to MC noise, not exactly. Of the 1,326 cells of demos 01–07
compared with C++, none lies more than three MC standard errors away (largest $|z| = 2.71$). The block benchmark of
demo 08 agrees in all 384 compared cells (largest $|z| = 2.82$), and its IEN rows pick $\lambda_2$ with the IEN rule
at the same order of magnitude as in C++ and Python.

The timings of demo 09 come from a run on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) on an idle
machine with 8 performance cores. On 8 threads `max_outer_threads` speeds one selection up 1.40 times, and 8 workers
run the trials 4.17 times as fast as one.

---

## Running

```bash
Rscript R/trex_selector_methods/ad/trex_gvs/demo_trex_gvs_01_mc_sim_hastie_en_blocks/demo_trex_gvs_01_mc_sim_hastie_en_blocks.R      # all parts
Rscript R/trex_selector_methods/ad/trex_gvs/demo_trex_gvs_08_mc_sim_block_bench/demo_trex_gvs_08_mc_sim_block_bench.R 8              # 8 worker cores
```

Scripts resolve their own directory, so they run from any working directory. The optional first argument sets the
number of parallel worker cores (default `TREX_NUM_WORKERS`, else 8). These are full MC simulations (200
trials per grid point on n = 200, p = 500). For a shorter run of demos 01–07, set `TREX_NUM_MC` (for example
`TREX_NUM_MC=25`), and `TREX_SOLVERS` selects the methods. Demo 09 reads `TREX_NUM_MC` as the trial count of its
Part 2 (default 24) and sets its worker counts itself.
