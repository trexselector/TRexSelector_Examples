# Demo 12: The Global Null, a Response of Pure Noise

## Purpose

The Terminating-Random Experiments (T-Rex) selector aims to control the false discovery rate (FDR) at a target FDR
(tFDR) that the user chooses. This demo runs it on data without any signal. The response is pure noise, drawn
independently of the predictors, so no variable is active and every selected variable is a false discovery. The false
discovery proportion (FDP) of a trial is then 1 when the selector selects anything and 0 when it selects nothing. The
FDR, the mean FDP over the trials, therefore equals the share of trials with a non-empty selection, which is the
family-wise error rate (FWER). Under the global null, FDR control at $\mathrm{tFDR}$ means an FWER of at most
$\mathrm{tFDR}$.

The demo sweeps $\mathrm{tFDR}$ over the grid of [demo 09](../demo_trex_09_mc_sim_target_fdr/README.md) for the base
solvers terminating least-angle regression (TLARS), terminating orthogonal matching pursuit (TOMP) and terminating
adaptive forward stepwise (TAFS). It records two numbers per cell, the FDR (equal to the FWER) and the mean number
of selected variables (NSEL). If the selector holds the target, the FDR curve stays on or below the diagonal
$\mathrm{FDR} = \mathrm{tFDR}$, and NSEL shows how many variables a false alarm brings along.

The demo mirrors the
[C++ demo 12](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_12_mc_sim_global_null/README.md).

---

## Data Generation Parameters

- $n = 300$ observations and $p = 1{,}000$ predictors with independent standard normal entries, redrawn in every trial,
  as in [demo 02](../demo_trex_02_mc_sim_fixed_support/README.md).
- No active variable ($s = 0$). The response is $\mathbf{y} \sim N(\mathbf{0}, I_n)$, drawn independently of
  $\mathbf{X}$, so there is no signal-to-noise ratio (SNR) to sweep.
- `np.random.default_rng(seed)` draws $\mathbf{X}$ and then $\mathbf{y}$, in the order of `dgp_gauss_snr()` with a
  noise standard deviation of 1. The helper itself scales the noise to the signal, which is zero here, so the demo
  draws the data in its own trial function `_null_trial()`.
- $\mathrm{tFDR} \in \lbrace0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5\rbrace$, the grid of demo 09.

---

## Selector

The selector runs with the control of demo 09.

```text
K                        = 20         # random experiments
max_dummy_multiplier     = 10         # cap on L
dummy_distribution       = normal()
lloop_strategy           = STANDARD   # fresh dummies in every L-loop iteration
use_max_T_stop           = True
opt_thresh               = 0.75
stagnation stop          = AUTO       # off for TLARS, on for TOMP and TAFS
tloop_max_stagnant_steps = 5
rho_afs                  = 0.3        # TAFS only
```

The base solvers are TLARS, TOMP and TAFS with $\rho = 0.3$. They carry the row names of demo 02, `TLARS`, `TOMP` and
`TAFS_rho_0.3`.

---

## Monte Carlo Design

Each (solver, tFDR) cell runs 200 Monte Carlo (MC) trials, so the full run has 33 cells and 6,600 selector runs. Trial
$m = 0, \ldots, 199$ uses the data seed $24 + m$ for every tFDR and every solver, so the curves along tFDR compare the
same data sets and differ only through the target level. The selector is seeded with the same number, so every cell is
reproducible. The trials run in `_null_trial()` on the worker pool of [`../trex_sim_common.py`](../trex_sim_common.py),
because `run_mc_trex()` draws its own data and reports no selection size. Every finished cell is cached in
`simulation_results/cache/`, and a stopped run resumes at the first missing cell. A completed run removes the cache.

The Python and C++ random number generators differ, so the two languages draw different data sets from the same
seeds and agree statistically, not bit for bit.

### Why This Size

The dimensions and the tFDR grid are those of demos 02 and 09, so the numbers compare directly with the runs that
carry a signal. With 200 trials the standard error of an FWER near the target is
$\sqrt{\mathrm{tFDR}(1 - \mathrm{tFDR})/200}$, which is 0.021 at $\mathrm{tFDR} = 0.1$, 0.015 at 0.05 and 0.007 at
0.01. That is small enough to tell an FWER at the target from one well below it for $\mathrm{tFDR} \ge 0.05$, while
the lowest targets allow only a few false alarms in 200 trials.

Without a signal the L-loop usually stops at $L \le 2$. A data set with a strong chance correlation can drive $L$ up
to its cap of 10 at the smallest targets. Each L-loop step reruns the $K$ random experiments with $L p$ fresh dummies,
so such a trial takes many times longer. The `.txt` table reports the measured seconds per trial of every cell.

---

## Output Files

Written to `simulation_results/data/`:

- `demo_trex_12_mc_sim_global_null.txt` holds one table with a column per tFDR and, per solver, the rows FDR, NSEL,
  Avg L (mean calibrated dummy multiplier), Avg T (mean stopping time) and sec/trial (mean wall-clock seconds of a
  trial, which depend on the machine and its load).
- `demo_trex_12_mc_sim_global_null.csv` is a tidy long table with the columns `solver,tfdr,metric,mean,sd` and the
  metrics `FDR` and `NSEL`. The column `sd` is the standard deviation over the trials, for the FDR that of the 0/1
  indicator of a non-empty selection.

`./generate_plots.sh` draws the FDR and NSEL against tFDR, with the diagonal in the FDR panel, into
`simulation_results/plots/`.

---

## Running the Demo

```bash
demo=Python/trex_selector_methods/ad/trex_core/demo_trex_12_mc_sim_global_null/demo_trex_12_mc_sim_global_null.py
python "$demo"                       # full run, 200 trials per cell
TREX_NUM_MC=2 python "$demo"         # smoke run, 2 trials per cell
TREX_SOLVERS=TLARS python "$demo"    # TLARS only, tables with the suffix _tlars
Python/trex_selector_methods/ad/trex_core/demo_trex_12_mc_sim_global_null/generate_plots.sh
```

`TREX_SOLVERS` takes a comma-separated list of row names, and the
[`merge_result_files.py`](../../../../../cpp/trex_selector_methods/ad/trex_core/merge_result_files.py) of the C++
suite adds the tables of such a run to the full ones. The MC loop runs on `TREX_NUM_WORKERS` spawned worker
processes (default 8, see `resolve_workers()` in [`../trex_sim_common.py`](../trex_sim_common.py)).

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit a4c623c8
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 45 s on
8 workers.

![FDR and NSEL against the target FDR under the global null](simulation_results/plots/demo_trex_12_mc_sim_global_null.png)

- No solver selects a variable in any of the 25 trials at any target, so the FDR and NSEL are 0 in all 33 cells. One
  false alarm in 25 trials would give an FDR of 0.04.
- The mean calibrated $L$ is 1.24 at every target. The mean stopping time is 4.16 for TLARS, 5.52 for TOMP and 4.88
  for TAFS, and a trial took 0.36 to 0.37 s.

### Agreement with C++

The [C++ run](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_12_mc_sim_global_null/README.md) selects
in 4 of the 33 cells, TLARS at tFDR 0.4 and 0.5 and TOMP and TAFS at 0.5, with one or two false alarms in 25 trials.
The FDR of the two languages therefore differs by at most 0.08 and NSEL by at most 0.60 (TLARS at tFDR 0.5), and both
keep the FDR at or below the target. The mean $L$ is 1.28 to 1.32 in C++ against 1.24 here. The two languages draw
different data sets from the same seeds.
