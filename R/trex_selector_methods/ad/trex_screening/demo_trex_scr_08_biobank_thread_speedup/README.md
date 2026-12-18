# Demo 08: Thread Speed-Up of the Biobank Screen-TRex Selector (R)

## What the demo shows

The biobank Screen-TRex selector `trex_biobank_screening_selector()` (Algorithm 1 of [[1]](#references)) screens many
phenotypes against one design matrix.
For every phenotype it runs the screening, $K = 20$ random experiments at $T = 1$ with $L = p$ dummies, and derives the
ordinary and the bootstrap confidence interval (CI) estimate of the false discovery rate (FDR) from these experiments.
When neither estimate lies in $\lbrack 0.05, 0.15\rbrack$, the Terminating-Random Experiments (T-Rex) selector runs as
fallback at a target FDR of $0.10$.
The library is single-threaded by default, and the biobank demos 04 and 05 keep that default.
This demo switches the threads on and shows which option speeds up which part of a selection.
It is the R port of the C++ demo
[demo_trex_scr_08_biobank_thread_speedup](../../../../../cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_08_biobank_thread_speedup/README.md).

- **Part 1** times one selection of five phenotypes serially and with each thread option at 4 and 8 threads. It
   reports the median wall time of 3 runs after one untimed warm-up run, the speed-up over the serial run and whether
   the routes and the selected variables equal the serial ones.
- **Part 2** runs 24 Monte Carlo trials on 1, 4 and 8 worker processes with the selector single-threaded inside. It
   reports the wall time, the speed-up and the mean false discovery proportion (FDP) and true positive proportion
   (TPP), which must not change with the worker count.

---

## Where the time goes and the options

Most of a selection is the drawing of dummy matrices.
The screening and every step of the fallback's L-loop draw $K = 20$ fresh dummy matrices, with one seeded random engine
per column, before their experiments start.
The experiments are short next to the draws, because the screening stops each of them at the first dummy.
The bootstrap of the CI resamples only the $K$ dummy coefficients that the experiments collected and takes about 1 % of
a screening.
A phenotype that goes to the fallback costs two to four times one that the screening settles, so the phenotypes that
miss the window decide the run time.

| Row | Fields set to the thread count $t$ | What it parallelizes |
| --- | --- | --- |
| `serial` | none, every thread option at 1 | nothing, the reference of the speed-up and of the selection |
| `max_inner_threads` | `max_inner_threads` | the drawing of the dummy matrices, the normalization of $\boldsymbol{X}$ and the solver's loops over the columns, in the screening and in the fallback |
| `max_outer_threads` | `parallel_rnd_experiments = true` and `max_outer_threads` | the $K$ random experiments of the screening and of the fallback (at most $K$ threads), every solver serial inside |
| `outer + inner` | all three fields | the draws on the inner budget, then the experiments on the outer team |
| workers (Part 2) | none, every thread option at 1 | whole trials, the selector single-threaded inside |

- `max_inner_threads` is the option that matters. The solver's loops split only above $10^6$ matrix entries ($n$
   times the inactive columns). At $n = 300$ the screening with its $2{,}000$ columns stays below that, and the
   fallback passes it from $L = 3p$ on, so most of the gain comes from the dummy draws.
- `max_outer_threads` alone gains little, because the draws before the experiments stay serial.
- Both together add up. The draws and the experiments follow each other and never nest, so no more threads run at a
   time than the count of the row.
- The library budget `trex_set_num_threads()` is not read by the selector, and no option reaches the bootstrap,
   which runs serially. The phenotypes of a response matrix run one after the other.

The rule of all thread settings is that workers times inner threads stay within the cores, eight performance cores on
the reference machine.
In Part 1 one selection owns the threads, and in Part 2 each of up to eight workers runs the selector on one thread.
The workers of Part 2 are R processes of a parallel socket (PSOCK) cluster, run by `mc_map()` of `mc_runtime.R`.
An untimed call starts the cluster and loads the package on every worker before the clock starts.
With one worker the trials run in the main R process.

---

## Scenario and why this size

- The data model is the multi-phenotype study of demo 04. The design matrix has $n = 300$ rows and $p = 1{,}000$
   independent and identically distributed (i.i.d.) standard normal columns and is shared by $q = 5$ phenotypes.
   Each phenotype has its own support of $s = 5$ variables with coefficient 1 and a noise level set by a
   signal-to-noise ratio (SNR) of 1 (`.make_response()` of `trex_scr_sim_utils.R`).
- The control is `trex_biobank_screening_control()` with the suite's `make_scr_trex_args()` ($K = 20$,
   `R_boot = 1000`, `ci_grid_step = 0.001`, the terminating least-angle regression solver (TLARS), STANDARD dummies
   in memory), a seed and the thread options.
- Trial `t` uses the seed `1000 + t` for $\boldsymbol{X}$ and the selector (phenotype `k` runs with `seed + k - 1`),
   `500000 + 5 * seed + k - 1` for the support of phenotype `k` and `600000 + 5 * seed + k - 1` for its noise. Part 1
   is trial 0. The seeds are those of the C++ demo, but R draws other numbers, so the data and the means differ from
   the C++ ones. Supports are 1-based.
- The selector standardizes $\boldsymbol{X}$ in place and restores it up to rounding, so every timed run of Part 1
   gets a fresh copy `X + 0`.

One selection of five phenotypes takes 4.80 s at 1 thread (Part 1 of the results), so eight threads have work to share.
A single phenotype, the size of demo 04's first part, takes 0.3 to 1 s and is too short to time cleanly.

---

## Running the demo

```bash
demo=R/trex_selector_methods/ad/trex_screening/demo_trex_scr_08_biobank_thread_speedup/demo_trex_scr_08_biobank_thread_speedup.R

Rscript "$demo"                  # Part 2 with 24 trials
TREX_NUM_MC=8 Rscript "$demo"    # Part 2 with 8 trials
```

`TREX_NUM_MC` sets the trial count of Part 2 (default 24, which fills the rounds of 4 and 8 workers).
The tables go to the console and to `simulation_results/data/biobank_thread_speedup_n300_p1000_q5.txt` and `.csv`.

---

## Results

The timings come from a run on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0) on an idle machine with 8
performance cores.

### Part 1 — One Selection of Five Phenotypes

| Option | Threads | Time [s] | Speed-up | Selection |
| --- | ---: | ---: | ---: | --- |
| serial | 1 | 4.80 | 1.00 | reference |
| `max_inner_threads` | 4 | 1.92 | 2.50 | same selection |
| `max_inner_threads` | 8 | 1.43 | 3.36 | same selection |
| `max_outer_threads` | 4 | 4.30 | 1.12 | same selection |
| `max_outer_threads` | 8 | 4.25 | 1.13 | same selection |
| outer + inner | 4 | 1.37 | 3.51 | same selection |
| outer + inner | 8 | 0.87 | 5.55 | same selection |

- `max_inner_threads` speeds the selection up 2.50 times on 4 threads and 3.36 times on 8 threads.
- `max_outer_threads` alone gains 12 to 13 % (1.12 on 4 and 1.13 on 8 threads), because the draws before the
   experiments stay serial.
- Both options together are the fastest setting, with 3.51 on 4 threads and 5.55 on 8 threads.
- Every threaded run takes the same routes and selects the same variables as the serial run. All five phenotypes
   take the T-Rex fallback.

### Part 2 — Trial Workers

| Workers | Time [s] | Speed-up | Mean FDP | Mean TPP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 112.15 | 1.00 | 0.033 | 0.993 |
| 4 | 31.02 | 3.61 | 0.033 | 0.993 |
| 8 | 17.20 | 6.52 | 0.033 | 0.993 |

- 4 worker processes run the 24 trials 3.61 times and 8 workers 6.52 times as fast as one worker.
- The mean FDP of 0.033 and the mean TPP of 0.993 are the same on every worker count.

### Across the Languages

- In Part 1 Python and R gain more than C++ from both options together. On 8 threads they reach 4.46 in C++, 5.67
   in Python and 5.55 in R, and `max_inner_threads` alone reaches 3.31, 3.98 and 3.36.
- In Part 2 the three agree. 8 workers reach 6.75 in C++, 6.75 in Python and 6.52 in R.

---

## References

1. Machkour, J., Muma, M., & Palomar, D. P., "False Discovery Rate Control for Fast Screening of
   Large-Scale Genomics Biobanks.", IEEE Statistical Signal Processing Workshop (SSP), 2023,
    pp. 666–670, IEEE.
    [DOI-Link](https://doi.org/10.1109/SSP53291.2023.10207957)
