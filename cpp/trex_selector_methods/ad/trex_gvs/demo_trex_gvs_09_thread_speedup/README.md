# Demo 09: Thread Speed-up of T-Rex+GVS

## What the Demo Shows

The demo measures how threads speed up the Terminating-Random Experiments (T-Rex) selector with Grouped Variable
Selection (GVS), in short T-Rex+GVS. Part 1 times one selection serially and with each thread option of the selector at
4 and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and 8 workers with a single-threaded selector in every worker.

One selection spends its time in three places. The grouping by hierarchical agglomerative clustering of the
correlations takes about 10 ms at this size. The cross-validation (CV) of the ridge penalty $\lambda_2$ (rule
`CV_1SE_CCD`, 10 folds and 100 penalty values) takes about half of a single-threaded run, and it runs its folds in
sequence whatever the thread options say. The $K = 20$ random experiments take the other half. So the threads
shorten only the experiments of one selection, and the serial CV keeps its speed-up below 2 (Amdahl's
law). The trials of Part 2 are independent of each other, so there the workers share the whole run.

---

## Thread Options

| Option | Setting | What it parallelizes |
| --- | --- | --- |
| `max_inner_threads` | `max_inner_threads = t` | The passes of the terminating elastic net (TENET) solver over the design, split into $t$ threads once a pass touches a million entries. |
| `max_outer_threads` | `parallel_rnd_experiments = true`, `max_outer_threads = t` | The $K$ random experiments on $t$ threads (at most $K$), each solver serial. |
| `outer + inner` | both settings | The experiments on $t$ threads. The solvers inside them stay serial, so the inner budget adds nothing. |
| Trial workers | Open Multi-Processing (OpenMP) loop over the trials, $w$ threads | Whole trials in Part 2, each selector single-threaded. |

`max_inner_threads` gains nothing here, because a pass over 200 rows and 1,000 columns (500 variables and 500
dummies) touches 200,000 entries. The library budget `trex::utils::openmp::set_num_threads()` reaches only the
grouping, which takes about 10 ms, so the demo leaves it at its default of one thread. Workers times inner threads
stay within the cores (8 performance cores on the reference machine), and the demo prints this rule.

---

## Scenario and Size

The data come from the Hastie data-generating process of
[demo 01](../demo_trex_gvs_01_mc_sim_hastie_en_blocks/README.md) with $n = 200$, $p = 500$ and three active blocks of 50
variables. The demo takes the grid point of its Part 1 with signal-to-noise ratio (SNR) 2 and $\rho = 0.99$, where the
grouping finds the three blocks. The selector is TENET with $\lambda_2$ from `CV_1SE_CCD`, $K = 20$, target false
discovery rate (FDR) 0.1, `corr_max = 0.98` and single linkage, as in demo 01. Trial $i$ uses the seed $2026 + i$ for
the data, the selector and the CV folds, and Part 1 uses trial 0.

Every demo of the GVS suite runs at $n = 200$, $p = 500$ and $K = 20$, so the timings describe the ordinary runs of the
suite. One selection takes less than a second on one thread, and a larger design would only hide the serial
CV that sets the limit of this selector.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_gvs/demo_trex_gvs_09_thread_speedup/demo_trex_gvs_09_thread_speedup
TREX_NUM_MC=8 ./build/release/bin/trex_selector_methods/ad/trex_gvs/demo_trex_gvs_09_thread_speedup/demo_trex_gvs_09_thread_speedup
```

`TREX_NUM_MC` sets the number of trials of Part 2 (default 24, which fills every round of 4 and 8 workers). The demo
sets its thread and worker counts itself. Run it on an idle machine, because other load distorts the timings.

---

## Results

The demo writes both tables to `simulation_results/data/gvs_thread_speedup.txt` and all rows to
`simulation_results/data/gvs_thread_speedup.csv`. Part 1 reports per option and thread count the median wall time of 3
runs, the speed-up over the serial run and whether the selection equals the one of the serial run. The serial row comes
after one untimed warm-up run and is the reference of both. Part 2 reports per worker count the wall time, the speed-up
and the mean false discovery proportion (FDP) and true positive proportion (TPP), which do not change with the worker
count.

The timings come from a run on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) on an idle machine with 8
performance cores.

### Part 1 — One Selection

| Option | Threads | Time [s] | Speed-up | Selection |
| --- | ---: | ---: | ---: | --- |
| serial | 1 | 0.66 | 1.00 | reference |
| `max_inner_threads` | 4 | 0.65 | 1.01 | same selection |
| `max_inner_threads` | 8 | 0.65 | 1.00 | same selection |
| `max_outer_threads` | 4 | 0.46 | 1.42 | same selection |
| `max_outer_threads` | 8 | 0.43 | 1.53 | same selection |
| outer + inner | 4 | 0.45 | 1.45 | same selection |
| outer + inner | 8 | 0.43 | 1.53 | same selection |

- `max_outer_threads` speeds the selection up 1.42 times on 4 threads and 1.53 times on 8 threads. Adding the inner
  budget changes little (1.45 and 1.53).
- `max_inner_threads` alone gains nothing (1.01 and 1.00), because a solver pass at this size stays below a million
  entries.
- The speed-up stays below 2, the limit that the serial CV of $\lambda_2$ sets.
- Every threaded run selects the same variables as the serial run.

### Part 2 — Trial Workers

| Workers | Time [s] | Speed-up | Mean FDP | Mean TPP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15.26 | 1.00 | 0.057 | 1.000 |
| 4 | 4.19 | 3.64 | 0.057 | 1.000 |
| 8 | 2.33 | 6.54 | 0.057 | 1.000 |

- 4 workers run the 24 trials 3.64 times and 8 workers 6.54 times as fast as one worker.
- The mean FDP of 0.057 and the mean TPP of 1.000 are the same on every worker count.

### Across the Languages

- In Part 1 the Python and R speed-ups differ from the C++ ones by 0.13 at most. On 8 threads `max_outer_threads`
  reaches 1.53 in C++, 1.50 in Python and 1.40 in R.
- In Part 2 C++ and Python agree, with 6.54 and 6.57 on 8 workers, while R reaches 4.17 (3.03 on 4 workers).
