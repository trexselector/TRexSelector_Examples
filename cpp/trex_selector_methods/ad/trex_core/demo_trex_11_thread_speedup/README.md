# Demo 11: Thread Speed-up of the T-Rex Selector

## Purpose

The Terminating-Random Experiments (T-Rex) selector can split one selection over several threads, and a Monte Carlo
(MC) study can spread its trials over workers. This demo shows which option parallelizes what and what it gains.

- **Part 1** times one selection with each thread option of `TRexControl` at 1, 4 and 8 threads. One untimed warm-up
  run comes first, then every setting runs 3 times and the table reports the median wall time $T(t)$, the speed-up
  $T(1)/T(t)$ and whether the selected set equals the one of the serial run.
- **Part 2** runs 24 MC trials on 1, 4 and 8 Open Multi-Processing (OpenMP) workers with the selector
  single-threaded inside each worker. The table reports the wall time, the speed-up and the mean false discovery
  proportion (FDP) and true positive proportion (TPP), which must not change with the worker count.

---

## Thread Options

| Option | Setting | What runs in parallel |
| --- | --- | --- |
| Inner | `max_inner_threads = t` | Dummy draws, standardization of X, solver passes over $10^6$ entries or more |
| Outer | `parallel_rnd_experiments = true`, `max_outer_threads = t` | The $K = 20$ experiments, each solver serial |
| Outer + inner | both settings | Dummy draws, then the experiments, at most $t$ threads at a time |
| Trial workers | OpenMP loop over the trials | Whole trials, the selector serial inside |

The default L-loop (`STANDARD`) draws the dummy matrices of all $K$ experiments before the experiments start, on the
inner budget. The outer option alone therefore splits only the solver paths. The lean L-loop strategies (`SEEDED`,
`PERMUTATION`, `PERMUTATION_SEEDED`) run their experiments in sequence, so only the inner option applies to them. The
selector does not read the library budget `trex::utils::openmp::set_num_threads()`, which stays at one thread.

Workers times inner threads stay within the cores (8 performance cores on the reference machine), and the demo
prints this rule.

---

## Scenario and Size

The data follow [Demo 02](../demo_trex_02_mc_sim_fixed_support/README.md).

- $n = 300$ observations and $p = 1{,}000$ Normal predictors with Normal noise.
- A fixed true support of $s = 10$ variables drawn once with seed 24, with unit coefficients.
- A signal-to-noise ratio (SNR) of 0.5, a grid point of Demo 02.
- Terminating least-angle regression (TLARS) as the solver, $K = 20$, the `STANDARD` L-loop and a target false
  discovery rate (FDR) of 0.1, the defaults of `TRexControl`.
- Part 1 uses the data seed 24 and the selector seed 42. Trial $m = 0, \ldots, 23$ of Part 2 uses the seed $24 + m$
  for its data and its selector.

At SNR 0.5 the L-loop raises the dummy multiplier to about $L = 9$, and every step draws fresh dummies for all 20
experiments. One serial selection then takes several seconds, which gives 8 threads enough work. At SNR 1 and above
the L-loop stops at $L \le 2$ and a selection takes less than a second, too short to time the threads reliably.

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
cd TRexSelector_Examples/cpp
cmake --build build/release --target demo_trex_11_thread_speedup

bin=build/release/bin/trex_selector_methods/ad/trex_core/demo_trex_11_thread_speedup/demo_trex_11_thread_speedup
"$bin"                  # full run, 24 trials in Part 2
TREX_NUM_MC=2 "$bin"    # smoke run, 2 trials in Part 2
```

`TREX_NUM_MC` sets the number of trials of Part 2. Part 1 does not depend on it. Run the demo on an otherwise idle
machine, because other processes on the cores distort the timings.

---

## Simulation Results

The timings come from a run on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) on an idle machine with 8
performance cores.

### Part 1 — One Selection

| Option | Threads | Time [s] | Speed-up | Selection |
| --- | ---: | ---: | ---: | --- |
| serial | 1 | 9.73 | 1.00 | reference |
| `max_inner_threads` | 4 | 2.75 | 3.53 | same selection |
| `max_inner_threads` | 8 | 1.49 | 6.53 | same selection |
| `max_outer_threads` | 4 | 9.57 | 1.02 | same selection |
| `max_outer_threads` | 8 | 9.53 | 1.02 | same selection |
| outer + inner | 4 | 2.66 | 3.66 | same selection |
| outer + inner | 8 | 1.46 | 6.66 | same selection |

- `max_inner_threads` speeds the selection up 3.53 times on 4 threads and 6.53 times on 8 threads.
- `max_outer_threads` alone gains about 2 % (1.02 on 4 and 8 threads), because it splits only the solver paths
  while the dummy draws of the `STANDARD` L-loop stay on the inner budget.
- Both options together are the fastest setting, with 3.66 on 4 threads and 6.66 on 8 threads.
- Every threaded run selects the same variables as the serial run.

### Part 2 — Trial Workers

| Workers | Time [s] | Speed-up | Mean FDP | Mean TPP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 124.42 | 1.00 | 0.039 | 0.225 |
| 4 | 33.90 | 3.67 | 0.039 | 0.225 |
| 8 | 19.17 | 6.49 | 0.039 | 0.225 |

- 4 workers run the 24 trials 3.67 times and 8 workers 6.49 times as fast as one worker.
- The mean FDP of 0.039 and the mean TPP of 0.225 are the same on every worker count.

### Across the Languages

- The Python and R speed-ups of Part 1 differ from the C++ ones by 0.15 at most. On 8 threads both options together
  reach 6.66 in C++, 6.51 in Python and 6.59 in R.
- 8 trial workers reach 6.49 in C++, 5.72 in Python and 5.59 in R.
