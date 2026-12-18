# Demo 07: Thread Speed-up of Screen-TRex

## What the Demo Shows

The demo measures how much faster the Screen-TRex selector (`trex_screening_selector()`) runs on several threads,
and which of its thread options brings the gain. It mirrors the C++ demo
[`demo_trex_scr_07_thread_speedup.cpp`](../../../../../cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_07_thread_speedup/demo_trex_scr_07_thread_speedup.cpp)
with the same parts, sizes, seeds and options.

- **Part 1, one selection.** One data set with one seed is selected serially, with every thread field at 1, and
   with each thread option at 4 and 8 threads. One untimed warm-up run precedes the serial row, each row is the
   median wall time of three runs, and the table gives the speed-up over the serial row and whether the selected
   set equals the one of the serial row, the reference.
- **Part 2, Monte Carlo (MC) trials.** 24 MC trials run on 1, 4 and 8 worker processes with the selector
   single-threaded inside. The table gives the wall time, the speed-up and the mean false discovery proportion (FDP)
   and true positive proportion (TPP), which do not change with the worker count.

Screening runs the $K$ random experiments once, with as many dummies as variables, and each experiment stops at the
first dummy ($T = 1$). The experiments are therefore short, and a selection spends most of its time drawing the $K$
dummy matrices before the experiments start. The inner thread budget splits that drawing, so it is the option that
matters for this selector.

The rule of the demo is that workers times inner threads stay within the cores (8 performance cores on the
reference machine).

---

## Thread Options

| Option | What it parallelizes |
| --- | --- |
| serial | Nothing. Every thread field is at 1, and this row is the reference of Part 1. |
| `max_inner_threads` | The drawing of the $K$ dummy matrices, the standardization of $\boldsymbol{X}$ and the solver's own passes over the data. The last two split only above $10^6$ matrix entries, which this size does not reach. |
| `parallel_rnd_experiments` with `max_outer_threads` | The $K$ random experiments run in parallel (at most $K$ threads), each solver serially. |
| outer + inner | Both options at the same count. The drawing runs on the inner budget, then the experiments on the outer one, never both at once. |
| MC workers (Part 2) | Whole trials run in parallel on a parallel socket (PSOCK) cluster of spawned R processes, each with a single-threaded selector. |

The Bootstrap-CI rule, built on a bootstrap confidence interval (CI), resamples serially and adds no measurable time.
The library budget `trex_set_num_threads()` is not read by the selector, and the data come from R's generator, so
it stays at its default of 1. The lean dummy strategies (SEEDED, PERMUTATION, PERMUTATION_SEEDED) run the
experiments in sequence, so only `max_inner_threads` applies to them.

One worker runs the trials in the main R process. The clusters of 4 and 8 workers come from `mc_map()` of
[`../../../mc_runtime.R`](../../../mc_runtime.R) and start before the clock with an untimed call, so the wall time
holds the trials alone.

---

## Scenario and Size

The data follow demo 01, an independent and identically distributed (i.i.d.) Gaussian design with $n = 300$,
$p = 1{,}000$ and 10 active variables with coefficient 1 at a signal-to-noise ratio (SNR) of 1. The selector is
Ordinary Screen-TRex with the terminating least-angle regression solver (TLARS), $K = 20$ and the STANDARD dummies.
Trial $m$ uses the seed $24 + m$ for the data and the selector, so each trial is reproducible on any worker count.
The data come from R's generator, so the numbers are comparable with the C++ demo but not bit-identical. Support
indices are 1-based.

Screening is fast by design, and one selection at this size takes a fraction of a second on one thread. The speed-up
already shows at the size all ordinary demos of the suite use, so the demo stays there instead of growing $p$
beyond the range of the suite.

---

## Running the Demo

```bash
demo=R/trex_selector_methods/ad/trex_screening/demo_trex_scr_07_thread_speedup/demo_trex_scr_07_thread_speedup.R

Rscript "$demo"
TREX_NUM_MC=8 Rscript "$demo"
```

`TREX_NUM_MC` sets the number of trials of Part 2 (default 24, a multiple of 4 and 8, so every round of workers is
full). The worker counts 1, 4 and 8 are fixed, and `TREX_NUM_WORKERS` is not read.

---

## Output Files

Written to `simulation_results/data/`:

- `scr_thread_speedup_n300_p1000.txt` holds both tables as printed.
- `scr_thread_speedup_n300_p1000.csv` holds one row per table line with the columns `part`, `option`, `threads`,
   `time_s`, `speedup`, `selection`, `mean_fdp` and `mean_tpp`.

---

## Simulation Results

The timings come from a run on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) on an idle machine with 8
performance cores.

### Part 1 — One Selection

| Option | Threads | Time [s] | Speed-up | Selection |
| --- | ---: | ---: | ---: | --- |
| serial | 1 | 0.239 | 1.00 | reference |
| `max_inner_threads` | 4 | 0.086 | 2.78 | same selection |
| `max_inner_threads` | 8 | 0.074 | 3.23 | same selection |
| `max_outer_threads` | 4 | 0.221 | 1.08 | same selection |
| `max_outer_threads` | 8 | 0.219 | 1.09 | same selection |
| outer + inner | 4 | 0.067 | 3.57 | same selection |
| outer + inner | 8 | 0.051 | 4.69 | same selection |

- `max_inner_threads` speeds the selection up 2.78 times on 4 threads and 3.23 times on 8 threads.
- `max_outer_threads` alone gains 8 to 9 % (1.08 on 4 and 1.09 on 8 threads), because the experiments are short
  next to the drawing of the dummy matrices.
- Both options together are the fastest setting, with 3.57 on 4 threads and 4.69 on 8 threads.
- Every threaded run selects the same variables as the serial run.

### Part 2 — Trial Workers

| Workers | Time [s] | Speed-up | Mean FDP | Mean TPP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6.258 | 1.00 | 0.071 | 0.821 |
| 4 | 1.603 | 3.90 | 0.071 | 0.821 |
| 8 | 0.954 | 6.56 | 0.071 | 0.821 |

- 4 worker processes run the 24 trials 3.90 times and 8 workers 6.56 times as fast as one worker.
- The mean FDP of 0.071 and the mean TPP of 0.821 are the same on every worker count.

### Across the Languages

- In Part 1 Python and R gain more than C++. On 8 threads both options together reach 2.02 in C++, 4.71 in Python
  and 4.69 in R, and `max_inner_threads` alone reaches 1.61, 3.31 and 3.23.
- In Part 2 the three agree. 8 trial workers reach 6.71 in C++, 6.72 in Python and 6.56 in R.
