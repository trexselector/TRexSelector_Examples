# Demo 03: Thread Speed-up of T-Rex SPCA

## What the Demo Shows

The demo measures how much faster the Terminating-Random Experiments (T-Rex) selector for sparse principal component
analysis (SPCA), `trex_spca_selector()`, runs on several threads, and which of its thread options brings the gain. It
follows the C++ demo of the same name with the same parts, sizes, seeds and options.

- **Part 1, one selection.** One data set with one seed is selected with each thread option at 1, 4 and 8
   threads. One untimed warm-up run precedes three timed runs, and the table gives the median wall time, the speed-up
   $T(1)/T(t)$ and whether the selected sets of all components equal the ones of 1 thread.
- **Part 2, Monte Carlo trials.** 24 Monte Carlo (MC) trials run on 1, 4 and 8 worker processes with the selector
   single-threaded inside, through `mc_map()` of `mc_runtime.R`. One worker runs the trials in this R process, and 4
   or 8 workers form a parallel socket (PSOCK) cluster. The cluster starts, and every worker loads the package, before
   the clock starts. The table gives the wall time, the speed-up and three means, which do not change with the worker
   count. These are the false discovery proportion (FDP) and the true positive proportion (TPP) of the support of the
   first component, and the cumulative proportion of explained variance (PEV) of all components.

The selector computes the ordinary principal components and then runs one T-Rex selection with grouped variable
selection (GVS) and the elastic net per component, one component after the other. Each of these runs first chooses
$\lambda_2$ by a 10-fold cross-validation (CV) over 1,000 values, then draws the cluster dummies of its $K$ random
experiments and runs the experiments. The CV and the dummy draws run serially and take most of the time of a
selection, so the thread options can only shorten the rest. The gain of this selector comes from running whole
trials in parallel, as in Part 2.

The rule of the demo is that workers times inner threads stay within the cores (8 performance cores on the
reference machine).

---

## Thread Options

| Option | What it parallelizes |
| --- | --- |
| `max_inner_threads` | The centering of $\boldsymbol X$, the ordinary principal component analysis (PCA), the ridge regression of the loadings and the solvers' own passes over the data. At this size these steps take a small share of the time, and the regions of the library split only above $10^6$ matrix entries. The CV receives the budget but runs its folds serially. |
| `parallel_rnd_experiments` with `max_outer_threads` | The $K$ random experiments of each component run in parallel (at most $K$ threads), each solver serially. The dummy draws before them stay serial. |
| outer + inner | Both options at the same count. |
| MC workers (Part 2) | Whole trials run in parallel, each with a single-threaded selector. |

The selector passes all three arguments of `trex_spca_control()` to the T-Rex+GVS run of every component. The library
budget `trex_set_num_threads()` reaches only the clustering of the variables in these runs, which takes no
measurable time at $p = 100$, so it stays at 1.

---

## Scenario and Size

The data follow demo 01 at its grid point of 0 dB. The sparse factor model
$\boldsymbol X = \boldsymbol Z \boldsymbol V^\top + \boldsymbol E$ has $n = 50$ observations, $p = 100$ variables and
three factors with $p_1 = 5$ non-zero loadings each, drawn from a shared pool of 30 variables, at a signal-to-noise
ratio (SNR) of 0 dB. The selector extracts $M = 3$ components at a target false discovery rate (FDR) of 0.1 with the
defaults of `trex_spca_control()`, which are the elastic net solver `TENET_AUG`, $\lambda_2$ by `CV_1SE_CCD`,
$K = 20$ and the `ACTIVE_SET` loadings. Trial $m$ uses the seed $42 + 1{,}000\,m$ for the data and the selector, so
each trial is reproducible on any worker count. The data come from the R generator of the suite, so they differ from
the C++ data of the same seed. Support indices are 1-based.

All demos of the suite use $n = 50$ and $p = 100$, and one selection takes a fraction of a second on one thread.
More components, up to the 49 of demo 02, only add components that carry noise, and each of them repeats the serial
CV. The demo therefore stays at the size of the suite and shows where SPCA gains.

---

## Running the Demo

```bash
Rscript demo_trex_spca_03_thread_speedup.R
TREX_NUM_MC=8 Rscript demo_trex_spca_03_thread_speedup.R
```

`TREX_NUM_MC` sets the number of trials of Part 2 (default 24, a multiple of 4 and 8, so every round of workers is
full). The worker counts 1, 4 and 8 are fixed, and `TREX_NUM_WORKERS` is not read.

---

## Output Files

Written to `simulation_results/data/`:

- `demo_trex_spca_03_thread_speedup.txt` holds both tables as printed.
- `demo_trex_spca_03_thread_speedup.csv` holds one row per table line with the columns `part`, `option`, `threads`,
   `time_s`, `speedup`, `selection`, `mean_fdp`, `mean_tpp` and `mean_pev`.

---

## Simulation Results

The timings come from a run on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) on an idle machine with 8
performance cores.

### Part 1 — One Selection

| Option | Threads | Time [s] | Speed-up | Selection |
| --- | ---: | ---: | ---: | --- |
| serial | 1 | 0.54 | 1.00 | reference |
| `max_inner_threads` | 4 | 0.50 | 1.08 | same selection |
| `max_inner_threads` | 8 | 0.50 | 1.07 | same selection |
| `max_outer_threads` | 4 | 0.44 | 1.23 | same selection |
| `max_outer_threads` | 8 | 0.44 | 1.22 | same selection |
| outer + inner | 4 | 0.43 | 1.25 | same selection |
| outer + inner | 8 | 0.43 | 1.25 | same selection |

- No thread option speeds the selection up by more than 25 %, because the CV and the dummy draws run serially.
  `max_outer_threads` reaches 1.23 on 4 threads and 1.22 on 8 threads, both options together 1.25 on both.
- `max_inner_threads` alone gains 7 to 8 % (1.08 and 1.07).
- Every threaded run selects the same sets for all components as the serial run.

### Part 2 — Trial Workers

| Workers | Time [s] | Speed-up | Mean FDP | Mean TPP | Mean PEV |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.67 | 1.00 | 0.025 | 1.000 | 0.463 |
| 4 | 3.37 | 3.46 | 0.025 | 1.000 | 0.463 |
| 8 | 2.10 | 5.55 | 0.025 | 1.000 | 0.463 |

- 4 worker processes run the 24 trials 3.46 times and 8 workers 5.55 times as fast as one worker, so the gain of
  this selector comes from the workers.
- The mean FDP of 0.025, the mean TPP of 1.000 and the mean PEV of 0.463 are the same on every worker count.

### Across the Languages

- The best thread option of Part 1 reaches 1.14 in C++, 1.10 in Python and 1.25 in R, and the Python and R
  speed-ups differ from the C++ ones by 0.13 at most.
- 8 trial workers reach 5.87 in C++, 5.86 in Python and 5.55 in R.
