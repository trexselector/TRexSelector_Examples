# Demo 11: Thread Speed-up of the T-Rex Selector

## Purpose

The Terminating-Random Experiments (T-Rex) selector can split one selection over several threads, and a Monte Carlo
(MC) study can spread its trials over worker processes. This demo shows which option parallelizes what and what it
gains. It mirrors the C++ demo
[cpp/trex_selector_methods/ad/trex_core/demo_trex_11_thread_speedup](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_11_thread_speedup/)
with the same parts, sizes, seeds, options and table columns.

- **Part 1** times one selection with each thread option of `trex_control()` at 1, 4 and 8 threads. One untimed
  warm-up run comes first, then every setting runs 3 times and the table reports the median wall time $T(t)$, the
  speed-up $T(1)/T(t)$ and whether the selected set equals the one of the serial run.
- **Part 2** runs 24 MC trials on 1, 4 and 8 worker processes with the selector single-threaded inside each worker.
  The table reports the wall time, the speed-up and the mean false discovery proportion (FDP) and true positive
  proportion (TPP), which must not change with the worker count.

---

## Thread Options

| Option | Setting | What runs in parallel |
| --- | --- | --- |
| Inner | `max_inner_threads = t` | Dummy draws, standardization of X, solver passes over $10^6$ entries or more |
| Outer | `parallel_rnd_experiments = TRUE`, `max_outer_threads = t` | The $K = 20$ experiments, each solver serial |
| Outer + inner | both settings | Dummy draws, then the experiments, at most $t$ threads at a time |
| Trial workers | `mc_map()` on parallel socket (PSOCK) workers | Whole trials, the selector serial inside |

The default L-loop (`STANDARD`) draws the dummy matrices of all $K$ experiments before the experiments start, on the
inner budget. The outer option alone therefore splits only the solver paths. The lean L-loop strategies (`SEEDED`,
`PERMUTATION`, `PERMUTATION_SEEDED`) run their experiments in sequence, so only the inner option applies to them. The
selector does not read the package budget `trex_set_num_threads()`, which stays at one thread.

The cluster of 4 or 8 workers starts before the clock, and every worker has loaded the package by then. One worker
runs the trials in the main R process, as `mc_map()` in [`../../../mc_runtime.R`](../../../mc_runtime.R) does.
Workers times inner threads stay within the cores (8 performance cores on the reference machine), and the demo prints
this rule.

---

## Scenario and Size

The data follow [Demo 02](../demo_trex_02_mc_sim_fixed_support/README.md).

- $n = 300$ observations and $p = 1{,}000$ Normal predictors with Normal noise from `dgp_gauss_snr()` in
  [`../trex_sim_utils.R`](../trex_sim_utils.R).
- A fixed true support of $s = 10$ variables from `make_support_random(10, 1000, seed = 24)` in
  [`../../../support_generators.R`](../../../support_generators.R), with unit coefficients.
- A signal-to-noise ratio (SNR) of 0.5, a grid point of Demo 02.
- Terminating least-angle regression (TLARS) as the solver, $K = 20$, the `STANDARD` L-loop and a target false
  discovery rate (FDR) of 0.1, the defaults of `trex_control()`.
- Part 1 uses the data seed 24 and the selector seed 42. Trial $m = 1, \ldots, 24$ of Part 2 uses the seed
  $23 + m$ for its data and its selector, the same seeds 24 to 47 as the C++ demo.

The data come from R's random number generator, so the numbers differ from the C++ demo while the scenario and the
seeds are the same. At SNR 0.5 the L-loop raises the dummy multiplier to about $L = 9$, and every step draws fresh
dummies for all 20 experiments. One serial selection then takes several seconds, which gives 8 threads enough work. At
SNR 1 and above the L-loop stops at $L \le 2$ and a selection takes less than a second, too short to time the threads
reliably.

---

## Output Files

Written to `simulation_results/data/`:

- `demo_trex_11_thread_speedup_n300_p1000.txt` with the two console tables.
- `demo_trex_11_thread_speedup_n300_p1000.csv` with one row per table line and the columns `part`, `option`,
  `threads`, `time_s`, `speedup`, `selection`, `mean_fdp` and `mean_tpp`. A field stays empty where the column does
  not apply to the part.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_core/demo_trex_11_thread_speedup/demo_trex_11_thread_speedup.R
Rscript "$demo"                  # full run, 24 trials in Part 2
TREX_NUM_MC=2 Rscript "$demo"    # smoke run, 2 trials in Part 2
```

`TREX_NUM_MC` sets the number of trials of Part 2. Part 1 does not depend on it. Run the demo on an otherwise idle
machine, because other processes on the cores distort the timings. The script sources `../../../mc_runtime.R`,
`../../../support_generators.R` and `../trex_sim_utils.R`.

---

## Simulation Results

The timings come from a run on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) on an idle machine with 8
performance cores.

### Part 1 — One Selection

| Option | Threads | Time [s] | Speed-up | Selection |
| --- | ---: | ---: | ---: | --- |
| serial | 1 | 11.94 | 1.00 | reference |
| `max_inner_threads` | 4 | 3.44 | 3.47 | same selection |
| `max_inner_threads` | 8 | 1.87 | 6.39 | same selection |
| `max_outer_threads` | 4 | 11.56 | 1.03 | same selection |
| `max_outer_threads` | 8 | 11.53 | 1.04 | same selection |
| outer + inner | 4 | 3.28 | 3.65 | same selection |
| outer + inner | 8 | 1.81 | 6.59 | same selection |

- `max_inner_threads` speeds the selection up 3.47 times on 4 threads and 6.39 times on 8 threads.
- `max_outer_threads` alone gains 3 to 4 % (1.03 on 4 and 1.04 on 8 threads), because it splits only the solver
  paths while the dummy draws of the `STANDARD` L-loop stay on the inner budget.
- Both options together are the fastest setting, with 3.65 on 4 threads and 6.59 on 8 threads.
- Every threaded run selects the same variables as the serial run.

### Part 2 — Trial Workers

| Workers | Time [s] | Speed-up | Mean FDP | Mean TPP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 150.48 | 1.00 | 0.043 | 0.217 |
| 4 | 46.05 | 3.27 | 0.043 | 0.217 |
| 8 | 26.93 | 5.59 | 0.043 | 0.217 |

- 4 worker processes run the 24 trials 3.27 times and 8 workers 5.59 times as fast as one worker.
- The mean FDP of 0.043 and the mean TPP of 0.217 are the same on every worker count.

### Across the Languages

- The Python and R speed-ups of Part 1 differ from the C++ ones by 0.15 at most. On 8 threads both options together
  reach 6.66 in C++, 6.51 in Python and 6.59 in R.
- 8 trial workers reach 6.49 in C++, 5.72 in Python and 5.59 in R.
