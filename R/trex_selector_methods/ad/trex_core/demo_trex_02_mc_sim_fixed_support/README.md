# Demo 02: Monte Carlo Simulation with Fixed Support

## Purpose

The demo evaluates the false discovery rate (FDR) and the true positive rate (TPR) of the classical Terminating-Random
Experiments (T-Rex) selector across a signal-to-noise ratio (SNR) sweep with a **fixed** true support. It
benchmarks all base solvers under a shared data-generating process (DGP) and FDR target and is the foundational
empirical validation demo, the R port of
[the C++ demo 02](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_02_mc_sim_fixed_support/README.md).

---

## Data Generation Parameters

`dgp_gauss_snr` draws an independent and identically distributed (i.i.d.) Gaussian design and `y = X beta + eps`
calibrated to the SNR.

- High-dimensional configuration: `n = 300`, `p = 1000`, `s = 10`, `tFDR = 0.1`.
- The true support is drawn **once** before the loop via `make_support_random(s, p, seed = 24)` and reused across
  every solver, SNR level, and Monte Carlo (MC) trial. It is not the first 10 features.
- The coefficients are fixed at `beta_j = 1`.
- SNR sweep `{0.1, 0.5, 1.0, 2.0, 5.0}`, `num_MC = 200` per solver x SNR.

The design columns are drawn independently, so the design carries no correlation structure, and its empirical
column-correlation matrix is essentially the identity.

![Design-matrix correlation of the shared i.i.d. Gaussian DGP (natural order, no clustering)](../dgp_corr_plots/trex_gauss.png)

---

## What It Computes

- `trx_02_mc_sim_fixed_support()`, switched by `run_trex_02`, runs the MC over `SOLVERS_DEFAULT` (the 14 shared base
  solvers: TLARS, TLASSO, TENET, TSTAGEWISE, TSTEPWISE, TOMP, TGP, TACGP, TMP, TAFS_rho_0.3, TAFS_rho_1.0, TNCGMP_v1,
  TNCGMP_v0, TOOLS) then over SNR.
- Base control: `K = 20`, `max_dummy_multiplier = 10`, `use_max_T_stop = TRUE`,
  `lloop_strategy = "STANDARD"`, `tloop_stagnation_stop = TRUE`,
  `tloop_max_stagnant_steps = 7`, `opt_thresh = 0.75`. Per-solver params are
  added by `.make_trex_ctrl`.
- Reports averaged FDR and TPR per solver x SNR (`track_L_T = FALSE`, so Avg L / Avg T
  are not computed here).

MC trials run in parallel over `num_cores` workers (first command-line argument, else
`TREX_NUM_WORKERS`, else 8).

---

## Results

`./generate_plots.sh` renders the tidy comma-separated values (CSV) file through the shared ggplot2 plotter
[`../trex_plt_utils.R`](../trex_plt_utils.R) into `simulation_results/plots/` as Portable Network Graphics (PNG) and
Portable Document Format (PDF) files. This port has no interactive `.html` output.

The recorded numbers come from a reduced run with 25 Monte Carlo trials on library commit f4424a5f (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

### Overview (all 14 solvers)

FDR and TPR versus SNR on a linear x-axis, every solver on one pair of panels:

![FDR and TPR versus SNR for all 14 solvers](simulation_results/plots/demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7_fdr_tpr_vs_snr.png)

*Left:* FDR stays below the target `tFDR = 0.1` (black dotted line) at every SNR level for every solver. The
maximum over the whole table is 0.0695 (TENET at SNR 1.0), where the least-angle regression (LARS) path solvers
peak, and the greedy family never exceeds 0.0423 (TMP at SNR 1.0). At SNR 0.1 every solver has an FDR of 0.0400,
the weight of one trial out of 25 with only false selections. *Right:* TPR climbs from essentially zero at SNR 0.1
(0.0040 at best) to full recovery (1.0000) at SNR 5.0 for all 14 solvers. At SNR 0.5 the two families are level,
with 0.184–0.204 for the LARS-path solvers (TLARS/TLASSO/TENET/TSTAGEWISE) and 0.168–0.196 for the greedy family.
By SNR 1.0 the greedy solvers lead with 0.812–0.864 against 0.684–0.716 for the LARS path. At SNR 2.0 every greedy
solver is already at 1.0000 while the LARS-path solvers sit at 0.968–0.980.

### Grouped 2x2 view (de-cluttered)

The same data with the solvers split into two halves (columns) and FDR/TPR on the
two rows, so each panel carries only ~7 curves. Both FDR panels share a y-scale:

![FDR and TPR versus SNR, solvers split across a 2x2 grid](simulation_results/plots/demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7_fdr_tpr_vs_snr_grouped.png)

---

## Running the Demo

```bash
Rscript R/trex_selector_methods/ad/trex_core/demo_trex_02_mc_sim_fixed_support/demo_trex_02_mc_sim_fixed_support.R
```

Results are written to the `simulation_results/data/` folder of this demo as a `.txt` table and a tidy `.csv`
(header `solver,metric,snr,value`), stem
`demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7`. Both files are re-saved after each
completed solver (growing file), so an abort mid-run keeps the solvers already finished. The script sources
`../../../support_generators.R`, `../../../simulation_utils.R`, and `../trex_sim_utils.R`.
