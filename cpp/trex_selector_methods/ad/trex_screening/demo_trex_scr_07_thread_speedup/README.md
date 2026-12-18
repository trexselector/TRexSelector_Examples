# Demo 07: Thread Speed-up of Screen-TRex

## What the Demo Shows

The demo measures how much faster the Screen-TRex selector (`TRexScreeningSelector`) runs on several threads, and
which of its thread options brings the gain.

- **Part 1, one selection.** One data set with one seed is selected serially, with every thread field at 1, and
   with each thread option at 4 and 8 threads. One untimed warm-up run precedes the serial row, each row is the
   median wall time of three runs, and the table gives the speed-up over the serial row and whether the selected
   set equals the one of the serial row, the reference.
- **Part 2, Monte Carlo (MC) trials.** 24 MC trials run on 1, 4 and 8 Open Multi-Processing (OpenMP)
   workers with the selector single-threaded inside. The table gives the wall time, the speed-up and the mean false
   discovery proportion (FDP) and true positive proportion (TPP), which do not change with the worker count.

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
| MC workers (Part 2) | Whole trials run in parallel, each with a single-threaded selector. |

The Bootstrap-CI rule, built on a bootstrap confidence interval (CI), resamples serially and adds no measurable time.
The library budget `set_num_threads()` is not read by the selector, only by the data generator, so it stays at its
default of 1. The lean dummy strategies (SEEDED, PERMUTATION, PERMUTATION_SEEDED) run the experiments in sequence,
so only `max_inner_threads` applies to them.

---

## Scenario and Size

The data follow demo 01, an independent and identically distributed (i.i.d.) Gaussian design with $n = 300$,
$p = 1{,}000$ and 10 active variables with coefficient 1 at a signal-to-noise ratio (SNR) of 1. The selector is
Ordinary Screen-TRex with the terminating least-angle regression solver (TLARS), $K = 20$ and the STANDARD dummies.
Trial $m$ uses the seed $24 + m$ for the data and the selector, so each trial is reproducible on any worker count.

Screening is fast by design, and one selection at this size takes a fraction of a second on one thread. The speed-up
already shows at the size all ordinary demos of the suite use, so the demo stays there instead of growing $p$
beyond the range of the suite.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_screening/demo_trex_scr_07_thread_speedup/demo_trex_scr_07_thread_speedup
TREX_NUM_MC=8 ./build/release/bin/trex_selector_methods/ad/trex_screening/demo_trex_scr_07_thread_speedup/demo_trex_scr_07_thread_speedup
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
| serial | 1 | 0.240 | 1.00 | reference |
| `max_inner_threads` | 4 | 0.136 | 1.77 | same selection |
| `max_inner_threads` | 8 | 0.149 | 1.61 | same selection |
| `max_outer_threads` | 4 | 0.227 | 1.06 | same selection |
| `max_outer_threads` | 8 | 0.227 | 1.06 | same selection |
| outer + inner | 4 | 0.124 | 1.93 | same selection |
| outer + inner | 8 | 0.119 | 2.02 | same selection |

- `max_inner_threads` speeds the selection up 1.77 times on 4 threads and 1.61 times on 8 threads, so 8 threads
  run slower than 4 here.
- `max_outer_threads` alone gains 6 % (1.06 on 4 and 8 threads), because the experiments are short next to the
  drawing of the dummy matrices.
- Both options together are the fastest setting, with 1.93 on 4 threads and 2.02 on 8 threads.
- Every threaded run selects the same variables as the serial run.

### Part 2 — Trial Workers

| Workers | Time [s] | Speed-up | Mean FDP | Mean TPP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.907 | 1.00 | 0.063 | 0.813 |
| 4 | 1.516 | 3.90 | 0.063 | 0.813 |
| 8 | 0.881 | 6.71 | 0.063 | 0.813 |

- 4 workers run the 24 trials 3.90 times and 8 workers 6.71 times as fast as one worker.
- The mean FDP of 0.063 and the mean TPP of 0.813 are the same on every worker count.

### Across the Languages

- In Part 1 Python and R gain more than C++. On 8 threads both options together reach 2.02 in C++, 4.71 in Python
  and 4.69 in R, and `max_inner_threads` alone reaches 1.61, 3.31 and 3.23.
- In Part 2 the three agree. 8 trial workers reach 6.71 in C++, 6.72 in Python and 6.56 in R.
