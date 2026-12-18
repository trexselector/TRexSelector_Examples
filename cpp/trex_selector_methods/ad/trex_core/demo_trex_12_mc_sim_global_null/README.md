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

---

## Data Generation Parameters

- $n = 300$ observations and $p = 1{,}000$ predictors with independent standard normal entries, redrawn in every trial,
  as in [demo 02](../demo_trex_02_mc_sim_fixed_support/README.md).
- No active variable ($s = 0$). The response is $\mathbf{y} \sim N(\mathbf{0}, I_n)$, drawn independently of
  $\mathbf{X}$, so there is no signal-to-noise ratio (SNR) to sweep.
- $\mathbf{X}$ comes from `datagen::SyntheticData` with an empty support, which returns $\mathbf{y} = \mathbf{0}$
  because the library generator scales the noise to the signal. The demo then draws $\mathbf{y}$ itself with
  `noisegen::add_noise` (Normal policy, standard deviation 1) from the seed `seed + 700000`.
- $\mathrm{tFDR} \in \lbrace0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5\rbrace$, the grid of demo 09.

---

## Selector

The selector runs with the control of demo 09.

```text
K                        = 20         # random experiments
max_dummy_multiplier     = 10         # cap on L
dummy_distribution       = normal()
lloop_strategy           = STANDARD   # fresh dummies in every L-loop iteration
use_max_T_stop           = true
opt_thresh               = 0.75
stagnation stop          = AUTO       # off for TLARS, on for TOMP and TAFS
tloop_max_stagnant_steps = 5
rho_afs                  = 0.3        # TAFS only
```

The base solvers are TLARS, TOMP and TAFS with $\rho = 0.3$. They carry the row names of demo 02, `TLARS`, `TOMP` and
`TAFS_rho_0.3`.

---

## Monte Carlo Design

Each (solver, tFDR) cell runs 200 Monte Carlo (MC) trials, so the full run has 33 cells and 6,600 selector runs.
Trial $m = 0, \ldots, 199$ uses the data seed $24 + m$ for every tFDR and every solver, so the curves along tFDR
compare the same data sets and differ only through the target level. The selector is seeded with the same number, so
every cell is reproducible. Every finished cell is cached in `simulation_results/cache/`, and a stopped run resumes at
the first missing cell. A completed run removes the cache.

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
cd TRexSelector_Examples/cpp
cmake --build build/release --target demo_trex_12_mc_sim_global_null

bin=build/release/bin/trex_selector_methods/ad/trex_core/demo_trex_12_mc_sim_global_null/demo_trex_12_mc_sim_global_null
"$bin"                       # full run, 200 trials per cell
TREX_NUM_MC=2 "$bin"         # smoke run, 2 trials per cell
TREX_SOLVERS=TLARS "$bin"    # TLARS only, tables with the suffix _tlars
trex_selector_methods/ad/trex_core/demo_trex_12_mc_sim_global_null/generate_plots.sh
```

The trials of a cell run in parallel on `TREX_NUM_WORKERS` Open Multi-Processing (OpenMP) threads (default 8).
`TREX_SOLVERS` takes a comma-separated list of row names, and [`../merge_result_files.py`](../merge_result_files.py)
adds the tables of such a run to the full ones.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit a4c623c8
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 1 min on
8 threads.

![FDR and NSEL against the target FDR under the global null](simulation_results/plots/demo_trex_12_mc_sim_global_null.png)

- All three solvers keep the FDR, here the share of the 25 trials with a non-empty selection, at or below the target
  in all 33 cells. One false alarm in 25 trials gives an FDR of 0.04, so at the targets 0.01 and 0.025 a single false
  alarm would already exceed the target.
- TOMP and TAFS select nothing up to tFDR 0.4. At tFDR 0.5 one trial selects one variable (FDR 0.04, NSEL 0.04).
- TLARS selects nothing up to tFDR 0.3. At tFDR 0.4 one trial selects three variables (FDR 0.04, NSEL 0.12), and at
  tFDR 0.5 two trials select 15 variables together (FDR 0.08, NSEL 0.60).
- The mean calibrated $L$ is 1.32 at every target up to 0.4 and 1.28 at 0.5. The mean stopping time is 4.16 to 4.68
  for TLARS, 5.64 to 5.72 for TOMP and 4.76 to 4.92 for TAFS, and a trial took 0.40 to 0.43 s.
