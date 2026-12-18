# DA-TRex: Dependency-Aware T-Rex — R Demonstration Suite

> Every demo calls `trex_da_selector(X, y, trex_da_control(...))$select()` and evaluates the selection with
> `metric_fdp()` / `metric_tpp()`.

## Purpose

R demos and Monte Carlo (MC) simulations for the dependency-aware Terminating-Random Experiments (T-Rex) selector
(DA-TRex) across correlated designs:

- first-order autoregressive (AR(1)) Toeplitz correlation,
- equicorrelation,
- nearest-neighbor (NN) correlation with a banded moving-average (MA) structure,
- block-diagonal AR(1), with and without white-noise augmentation,
- heavy-tailed Student-t blocks,
- multi-level prior groups.

Demo 09 times the thread options of the selector. The folder layout mirrors the C++ / Python suites, with one
subfolder per demo, plus a single consolidated data-generating process (DGP) file and the shared MC / writer
infrastructure.

```txt
trex_da/
  ├── README.md
  ├── da_sim_common.R                  <- solver set, MC runners, sweeps, writers
  ├── trex_da_dgps.R                   <- all scenario DGPs (one file)
  ├── trex_da_plt_utils.R              <- shared plotter (figures of every demo)
  ├── generate_corr_plots.sh           <- renders dgp_corr_plots/ (one per DGP)
  ├── dgp_corr_plots/                  <- design-correlation heatmaps per DGP
  ├── run_overnight.sh                 <- runs Demos 01–08 unattended
  ├── demo_trex_da_01_mc_sim_ar1/
  │   ├── demo_trex_da_01_mc_sim_ar1.R
  │   ├── README.md
  │   ├── generate_plots.sh            <- renders this demo's figures
  │   └── simulation_results/
  │       ├── data/                    <- da_trex_mc_*.{txt,csv}
  │       └── plots/                   <- *.{png,pdf}
  ├── demo_trex_da_02_mc_sim_ar1_blocks_plus_white/
  │   └── ...
  ├── demo_trex_da_08_mc_sim_equi_and_bt/
  └── demo_trex_da_09_thread_speedup/
```

Dependencies: `TRexSelector`, `parallel` (MC loops). Each demo sources

- the consolidated [trex_da_dgps.R](trex_da_dgps.R), all scenario generators in one file, mirroring the C++
  `dgp_generators.hpp` / Python `dgp_generators.py`,
- the shared [da_sim_common.R](da_sim_common.R), with the default solver set, parallel MC runners, parameter sweeps
  and the `.txt`/`.csv` result writers, mirroring the Python `da_sim_common.py` / C++ `trex_da_sim_common.hpp`,
- [../../support_generators.R](../../support_generators.R) and [../../mc_runtime.R](../../mc_runtime.R), the support
  generators and the worker pool with its cell cache.

---

## Demos

| File | Description | cpp counterpart |
| --- | --- | --- |
| [demo_trex_da_01_mc_sim_ar1](demo_trex_da_01_mc_sim_ar1/) | AR(1) Toeplitz DGP: signal-to-noise ratio (SNR) sweep and rho sweep (CappedSpread and Random support, dependency-aware (DA) + base T-Rex rows), plus a 2D gap x rho sweep exploring the kappa boundary | `cpp/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1` |
| [demo_trex_da_02_mc_sim_ar1_blocks_plus_white](demo_trex_da_02_mc_sim_ar1_blocks_plus_white/) | AR(1)-block + white-noise DGP (fixed p_total = 1,000, p_white = p_total − M*Q): SNR, rho, Q, and M sweeps, each with an outer linkage loop | `cpp/trex_selector_methods/ad/trex_da/demo_trex_da_02_mc_sim_ar1_blocks_plus_white` |
| [demo_trex_da_03_mc_sim_ar1_blocks](demo_trex_da_03_mc_sim_ar1_blocks/) | Pure AR(1)-block DGP (p = M*Q): SNR, rho, Q, and M sweeps, each with an outer linkage loop | `cpp/trex_selector_methods/ad/trex_da/demo_trex_da_03_mc_sim_ar1_blocks` |
| [demo_trex_da_04_mc_sim_ht_blocks](demo_trex_da_04_mc_sim_ht_blocks/) | Heavy-tailed Student-t(3) AR(1)-block data, Gaussian vs Student-t noise scenarios: SNR, rho, Q, M, target false discovery rate (tFDR), and linkage sweeps | `cpp/trex_selector_methods/ad/trex_da/demo_trex_da_04_mc_sim_ht_blocks` |
| [demo_trex_da_05_mc_sim_ht_blocks_plus_white](demo_trex_da_05_mc_sim_ht_blocks_plus_white/) | Heavy-tailed blocks + heavy-tailed white augmentation, Gaussian vs heavy-tailed noise: SNR, rho, Q, M, and tFDR sweeps | `cpp/trex_selector_methods/ad/trex_da/demo_trex_da_05_mc_sim_ht_blocks_plus_white` |
| [demo_trex_da_06_mc_sim_groups](demo_trex_da_06_mc_sim_groups/) | Prior-groups method: 3-level hierarchy (groups of 10 / 50 / 250) over a multi-level latent-factor DGP with Toeplitz leaf blocks, SNR sweep. The method is selected by supplying a non-empty `prior_groups` to `trex_da_control()` | `cpp/trex_selector_methods/ad/trex_da/demo_trex_da_06_mc_sim_groups` |
| [demo_trex_da_07_mc_sim_nn](demo_trex_da_07_mc_sim_nn/) | NN / MA(kappa) banded DGP: SNR sweep (DA + base T-Rex rows), a 2D kappa x rho sweep, plus TREX+DA+NN applied to AR(1) data (method-mismatch test) as a 2D SNR x rho sweep | `cpp/trex_selector_methods/ad/trex_da/demo_trex_da_07_mc_sim_nn` |
| [demo_trex_da_08_mc_sim_equi_and_bt](demo_trex_da_08_mc_sim_equi_and_bt/) | Equicorrelated DGP (single latent factor): one 2D SNR x rho sweep with a rho grid dense near 0, one `.txt`/`.csv` pair per SNR column, DA + base T-Rex rows | `cpp/trex_selector_methods/ad/trex_da/demo_trex_da_08_mc_sim_equi_and_bt` |
| [demo_trex_da_09_thread_speedup](demo_trex_da_09_thread_speedup/) | Thread speed-up of DA-TRex with the binary tree (BT) method on the demo 02 design at SNR 2, one selection serially and with each thread option at 4 and 8 threads, and 24 trials on 1, 4 and 8 worker processes | `cpp/trex_selector_methods/ad/trex_da/demo_trex_da_09_thread_speedup` |

Notes:

- Every MC part runs four DA solver rows — `TREX-DA[+variant]: TLARS / TAFS / TOMP / TLARS_STAG` (variant tags
  `+AR1`, `+BT`, `+NN`, `+EQUI`, while the prior-groups demo 06 uses plain `TREX-DA:`). The greedy TAFS and TOMP use
  exchangeable tie-breaking (`exch_tie_alpha = 0.25`) and the T-loop stagnation stop, and TAFS runs with
  `rho_afs = 0.3`. TLARS runs without the stagnation stop, and TLARS_STAG is the same TLARS with the stop on
  (window 7). Demos 01, 07, and 08 additionally run the base (no-DA) `TREX: TLARS / TAFS / TOMP / TLARS_STAG`
  comparison rows.
- Hierarchical agglomerative clustering (HAC) linkage labels are capitalized (`Single`, `Complete`, `Average`) and also
  appear as filename tokens in the block demos' result stems.
- The prior-groups method (demo 06) is driven by passing `prior_groups` to `trex_da_control()`. The C++ core routes on
  `prior_groups` being non-empty, so `da_method` is then irrelevant.

---

## DGPs

All scenario generators live in the single [trex_da_dgps.R](trex_da_dgps.R)
(mirroring the C++ `dgp_generators.hpp` / Python `dgp_generators.py`):

- `dgp_ar1_snr` — AR(1) Toeplitz design, SNR-calibrated noise (demos 01, 07).
- `dgp_ar1_block_white_snr` / `dgp_ar1_block_snr` — AR(1)-block covariance with
  and without white augmentation (demos 02, 03).
- `dgp_block_toeplitz_hvt_snr` / `dgp_ht_block_white_snr` — heavy-tailed
  Student-t AR(1) blocks via Gaussian scale mixture, with and without t(nu)
  white augmentation (demos 04, 05).
- `dgp_groups_toeplitz_leaf` — multi-level latent-factor design with Toeplitz
  leaf blocks (prior-groups demo 06).
- `dgp_nn_snr` — banded MA(kappa) covariance via causal convolution of a shared
  innovation sheet (demo 07).
- `dgp_equi_snr` — pure equicorrelation via a single latent factor (demo 08).

All generators calibrate the noise variance to a target SNR = Var(signal)/Var(noise)
and take the true support as 1-based R indices. The file also holds `dgp_bt_snr` and
`dgp_nn_block_snr`, which no demo uses.

---

## Results

Each demo writes its result tables to its own `simulation_results/data/` folder as `da_trex_mc_<scenario_tag>.{txt,csv}`
— the same stems and tidy comma-separated values (CSV) schemas as the C++ / Python suites. Each demo's
`./generate_plots.sh` renders the figures from these tables into `simulation_results/plots/` via the shared
[trex_da_plt_utils.R](trex_da_plt_utils.R), with the same file names as the Python suite.

The numbers below come from reduced R runs of demos 01–08 with 25 MC trials per grid point, on library commit
`f4424a5f` for demos 01 and 03–08 and on `a4c623c8` for demo 02 (C++ 1.1.0, R 2.1.0, Python 1.1.0, 8 workers),
while the full setting of these demos is 200. The timings of Demo 09 come from a run on library commit `a4c623c8` on
an idle machine with 8 performance cores. R draws its own random numbers, so its cells agree with C++ and Python up
to MC noise, not exactly. Of their 9,344 cells compared with C++, 21 (0.22 %) lie more than three combined MC
standard errors away, no more than noise alone produces, and the mean gap $|R - C|$ is $0.031$. The largest single
differences are 0.253 in the false discovery rate (FDR) (Demo 07, DA-TAFS at $\mathrm{SNR} = 0.2$ and $\rho = 0.8$
on AR(1) data with CappedSpread support, where the R run makes no false discovery) and 0.36 in the true positive rate
(TPR) (Demo 03, DA-TLARS and DA-TLARS_STAG at $M = 1$, a single active variable).

## What to expect

DA-TRex keeps the FDR far closer to the target than the classical (no-DA) T-Rex selector on the same correlated
data. In Demo 01 at $\mathrm{SNR} = 2$ and $\rho = 0.7$ the DA rows realize an FDR of $0.02\text{–}0.05$, while base
T-Rex TLARS reaches $0.23\text{–}0.26$. The greedy DA solvers stay below the target of $0.2$ across the whole $\rho$
grid of Demo 01 for both support placements (at most $0.14$).

TLARS_STAG matches TLARS within MC noise in every demo. Averaged over a demo's DA cells, the TPR changes by at most
$0.004$ and the FDR by at most $+0.003$. TLARS ends above the target in 84 DA cells over all demos and TLARS_STAG in
83. The cells where only one of the two crosses it lie within $0.074$ of the target, and the T-loop of TLARS_STAG
stops after at most $8.0$ steps on average.

The demo READMEs document the known rough edges.

- TLARS, and TLARS_STAG with it, does not keep the FDR at the target at $\rho = 0.9$ on the heavy-tailed block design
  of Demo 04 (FDR $0.20\text{–}0.30$, while the Gaussian Demo 03 stays below it in this run), and on the multi-level
  prior-groups design of Demo 06, where its FDR stays at $0.35\text{–}0.40$ from $\mathrm{SNR} = 0.5$ on while TAFS
  and TOMP stay at or below $0.2$.
- Heavy-tailed noise raises the FDR in Demo 05 (mean over the DA cells $0.117$ against $0.067$ with Gaussian noise)
  without costing power, while in Demo 04 the two noise models give about the same averages.
- Single linkage costs power where the block structure is weak or large (Demo 02, TPR $0.66\text{–}0.69$ at
  $\rho \leq 0.1$ against $0.98\text{–}1.00$ for Complete and Average linkage), while the white-noise columns keep
  the FDR far below the stricter target of $0.1$ outside the $M$ stress sweep (at most $0.060$).
- The NN correction does not keep the FDR at the target when applied to AR(1) data at $\rho \geq 0.8$ (Demo 07, FDR
  up to $0.54$ for TLARS at $\rho = 0.9$).
- Equicorrelation suppresses the DA selector from $\rho = 0.025$ on (Demo 08, TPR at most $0.012$).

In Demo 09 `max_inner_threads` speeds one selection up $2.61$ times at 8 threads, and $3.56$ times together with
`max_outer_threads`, while `max_outer_threads` alone gives $1.13$. The selection stays the same.

---

## Running

```bash
Rscript R/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1/demo_trex_da_01_mc_sim_ar1.R      # full run
Rscript R/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1/demo_trex_da_01_mc_sim_ar1.R 8    # 8 worker cores
```

- The optional first command-line argument sets the number of parallel worker cores (default `TREX_NUM_WORKERS`,
  else 8, and `0` uses every core).
- Scripts resolve their own directory, so they run from any working directory.
- Individual parts of Demos 01–08 are gated behind `RUN_PART_*` flags at the top of each file. Demo 09 runs 24
  trials in Part 2, and `TREX_NUM_MC` sets another count.
- Each demo folder has its own `README.md`, and [run_overnight.sh](run_overnight.sh) regenerates the result data of
  Demos 01–08 (`SKIP_HEAVY=1` skips Demos 04 and 05).
