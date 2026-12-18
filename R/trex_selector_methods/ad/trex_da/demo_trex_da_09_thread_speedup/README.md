# Demo 09: Thread Speed-up of the DA-TRex+BT Selector

## Purpose

The dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector with the binary tree (BT) method can split
one selection over several threads, and a Monte Carlo (MC) study can spread its trials over worker processes. This
demo shows which option parallelizes what and what it gains. It mirrors the C++ demo
[cpp/trex_selector_methods/ad/trex_da/demo_trex_da_09_thread_speedup](../../../../../cpp/trex_selector_methods/ad/trex_da/demo_trex_da_09_thread_speedup/)
with the same parts, sizes, seeds, options and table columns.

- **Part 1** times one selection serially and with each thread option of `trex_da_control()` at 4 and 8 threads.
  One untimed warm-up run comes first, then every setting runs 3 times and the table reports the median wall
  time $T(t)$, the speed-up $T(1)/T(t)$ over the serial run and whether the selected set equals the serial one.
- **Part 2** runs 24 MC trials on 1, 4 and 8 worker processes with the selector single-threaded inside each worker.
  The table reports the wall time, the speed-up and the mean false discovery proportion (FDP) and true positive
  proportion (TPP), which must not change with the worker count.

---

## Thread Options

| Row | Setting | What runs in parallel |
| --- | --- | --- |
| `serial` | all thread options at 1 | Nothing, the reference for speed-up and selection |
| `max_inner_threads` | `max_inner_threads = t` | Dummy draws, scaling of X, solver passes over $10^6$ entries |
| `max_outer_threads` | `parallel_rnd_experiments = TRUE`, `max_outer_threads = t` | Experiments, solvers serial |
| `outer + inner` | both settings | Dummy draws, then the experiments, at most $t$ threads at a time |
| Trial workers | `mc_map()` on parallel socket (PSOCK) workers | Whole trials, the selector serial inside |

The DA selector runs its random experiments through the base T-Rex selector, so the options act as in
[Demo 11 of trex_core](../../trex_core/demo_trex_11_thread_speedup/README.md). The `max_outer_threads` row
gains little, because the default L-loop (`STANDARD`) draws the dummy matrices of all $K$ experiments on the
inner budget before the experiments start, and these draws take most of a selection.

The dependency step of BT, a hierarchical clustering of the columns, runs once per selection on the package budget
`trex_set_num_threads()` and not on a selector option. It takes about 0.03 s here (measured in C++), a few percent of a
selection, so the demo leaves the budget at one thread. The deflation and the calibration over the correlation levels of
BT run serially at every T step.

The cluster of 4 or 8 workers starts before the clock, and every worker has loaded the package by then. One worker
runs the trials in the main R process, as `mc_map()` in [`../../../mc_runtime.R`](../../../mc_runtime.R) does.
Workers times inner threads stay within the cores (8 performance cores on the reference machine), and the demo prints
this rule.

---

## Scenario and Size

The data follow [Demo 02](../demo_trex_da_02_mc_sim_ar1_blocks_plus_white/README.md) at its base point, drawn by
`dgp_ar1_block_white_snr()` in [`../trex_da_dgps.R`](../trex_da_dgps.R).

- $n = 300$ observations and $p = 1{,}000$ predictors, made of $M = 5$ first-order autoregressive (AR(1)) blocks of
  $Q = 5$ columns with $\rho = 0.7$ and 975 white-noise columns.
- One active variable at the first column of each block ($s = 5$), amplitude 1 and a signal-to-noise ratio (SNR) of 2.
- Terminating least-angle regression (TLARS) with the stagnation stop off (the TLARS row of the suite), $K = 20$,
  the `STANDARD` L-loop, a target false discovery rate (FDR) of 0.1 and BT with average linkage.
- Trial $m = 1, \ldots, 24$ of Part 2 uses the seed $2025 + m$ for its data and its selector, the same seeds 2026 to
  2049 as the C++ demo, and Part 1 runs trial 1.

The data come from R's random number generator, so the numbers differ from the C++ demo while the scenario and the
seeds are the same. The size is the largest one of the suite, and the demo does not grow it. One serial selection
takes 0.80 s (Part 1 of the results), most of it in the dummy draws, and the gain of 4 and 8 threads already shows at
this size.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_da/demo_trex_da_09_thread_speedup/demo_trex_da_09_thread_speedup.R
Rscript "$demo"                  # full run, 24 trials in Part 2
TREX_NUM_MC=2 Rscript "$demo"    # smoke run, 2 trials in Part 2
```

`TREX_NUM_MC` sets the number of trials of Part 2. Part 1 does not depend on it. Run the demo on an otherwise idle
machine, because other processes on the cores distort the timings. The script sources `../../../mc_runtime.R`,
`../trex_da_dgps.R` and `../da_sim_common.R`.

---

## Output Files

Written to `simulation_results/data/`:

- `da_trex_thread_speedup_n300_p1000.txt` with the two console tables.
- `da_trex_thread_speedup_n300_p1000.csv` with one row per table line and the columns `part`, `option`, `threads`,
  `time_s`, `speedup`, `selection`, `mean_fdp` and `mean_tpp`. A field stays empty where the column does not apply
  to the part.

---

## Simulation Results

The timings come from a run on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) on an idle machine with 8
performance cores.

### Part 1 — One Selection

| Option | Threads | Time [s] | Speed-up | Selection |
| --- | ---: | ---: | ---: | --- |
| serial | 1 | 0.80 | 1.00 | reference |
| `max_inner_threads` | 4 | 0.36 | 2.24 | same selection |
| `max_inner_threads` | 8 | 0.31 | 2.61 | same selection |
| `max_outer_threads` | 4 | 0.71 | 1.12 | same selection |
| `max_outer_threads` | 8 | 0.71 | 1.13 | same selection |
| outer + inner | 4 | 0.27 | 2.96 | same selection |
| outer + inner | 8 | 0.22 | 3.56 | same selection |

- `max_inner_threads` speeds the selection up 2.24 times on 4 threads and 2.61 times on 8 threads.
- `max_outer_threads` alone gains 12 to 13 % (1.12 on 4 and 1.13 on 8 threads), because the dummy draws before the
  experiments stay on the inner budget.
- Both options together are the fastest setting, with 2.96 on 4 threads and 3.56 on 8 threads.
- Every threaded run selects the same variables as the serial run.

### Part 2 — Trial Workers

| Workers | Time [s] | Speed-up | Mean FDP | Mean TPP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 29.90 | 1.00 | 0.007 | 0.908 |
| 4 | 8.04 | 3.72 | 0.007 | 0.908 |
| 8 | 5.17 | 5.79 | 0.007 | 0.908 |

- 4 worker processes run the 24 trials 3.72 times and 8 workers 5.79 times as fast as one worker.
- The mean FDP of 0.007 and the mean TPP of 0.908 are the same on every worker count.

### Across the Languages

- In Part 1 Python and R gain less than C++ from the inner budget. On 8 threads `max_inner_threads` reaches 3.57 in
  C++, 2.80 in Python and 2.61 in R, and both options together reach 4.12, 3.68 and 3.56. `max_outer_threads` alone
  stays between 1.07 and 1.13 in all three.
- In Part 2 Python and R gain more. 8 trial workers reach 4.24 in C++, 5.81 in Python and 5.79 in R.
