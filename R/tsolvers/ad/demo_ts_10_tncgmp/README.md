# Demo: T-NCGMP (Norm-Corrective Generalized Matching Pursuit) Solver (R)

## Purpose

This demo runs the terminating norm-corrective generalized matching pursuit (T-NCGMP) solver of the TRexSelector R
package on its own, outside the Terminating-Random Experiments (T-Rex) selector, through `tsolver_ncgmp()`, which
constructs an object of the R6 class `TSolverNCGMP`. It mirrors the [C++
demo](../../../../cpp/tsolvers/ad/demo_ts_10_tncgmp/README.md) and the [Python
demo](../../../../Python/tsolvers/ad/demo_ts_10_tncgmp/README.md) part by part, with the same settings, seed values and
console format, while R's Mersenne-Twister draws the data and all indices are 1-based, so the numbers differ from the
other two runs. It comes in two variants. The line-search variant takes one step per selection like matching pursuit,
and the fully corrective variant refits the active set like orthogonal matching pursuit. Parts 1 to 4 use the
line-search variant, and Part 5 draws both.

The demo has five parts:

1. early stopping with internal normalization, for $p > n$ and $n > p$,
2. the same data normalized outside the solver,
3. a checkpoint saved to disk, reloaded and continued,
4. the predictor and dummy matrices memory-mapped from disk,
5. terminated solution paths of both variants, drawn as a figure.

---

## Key idea

A terminating solver does not compute the whole path. It stops once $T$ dummies have entered the active set:

```math
\hat{\boldsymbol{\beta}}^{(T)} = \mathrm{TNCGMP}(\mathbf{X}, \mathbf{D}, \mathbf{y}; T).
```

Part 1 of the demo calls

```r
solver <- tsolver_ncgmp(
  dat$X, dat$D, dat$y,
  options = tsolver_options(ncgmp_variant = "LINE_SEARCH", normalize = TRUE, intercept = TRUE, verbose = TRUE)
)
solver$execute_step(T_stop, early_stop = TRUE)
```

and the path stops as soon as the number of active dummies reaches `T_stop`. A later call with a larger `T_stop`
continues the stored path, which Part 5 uses for the warm start.

---

## Running the demo

From the repository root, with the TRexSelector R package 2.1.0 installed:

```bash
Rscript R/tsolvers/ad/demo_ts_10_tncgmp/demo_ts_10_tncgmp.R        # Parts 1-5
Rscript R/tsolvers/ad/demo_ts_10_tncgmp/demo_ts_10_tncgmp.R 1 2 3  # Parts 1 to 3
Rscript R/tsolvers/ad/demo_ts_10_tncgmp/demo_ts_10_tncgmp.R 5      # Part 5 only
R/tsolvers/ad/demo_ts_10_tncgmp/generate_plots.sh                  # path figure from the Part 5 data
```

The optional arguments select the parts to run through `part_selection()` of `ts_demo_utils.R`, and without them all
five parts run. If the package is installed in a separate library, prefix the commands with `R_LIBS=<R library>`.
`generate_plots.sh` draws the figure with `R/tsolvers/ts_plt_utils.R`, the ggplot2 and patchwork port of the plotting
module of the C++ demos, through the `Rscript` on the `PATH` or the one that `RSCRIPT` names. It writes the figure as
Portable Network Graphics (PNG) and Portable Document Format (PDF) files to `simulation_results/plots/`. The PDF is
written with `pdf(timestamp = FALSE)`, so a rerun on the same data gives a byte-identical file.

The output below is a run against library b95b984 (TRexSelector 2.0.0). The demo sets a budget of six Open
Multi-Processing (OpenMP) threads with `trex_set_num_threads(min(6L, trex_get_max_threads()))`, as the C++ demo does,
and confirms it in its first lines:

```text
============================================================
T-NCGMP Demo Suite
============================================================
Running with 6 threads
```

The line reads `Running with 6 threads` only when TRexSelector was built with OpenMP, and a build without it compiles
single-threaded, where `trex_get_max_threads()` is 1, so the demo sets a budget of 1 and prints
`Running with 1 threads`. Linux and Windows builds use R's own OpenMP flags, while on macOS, where R from the
Comprehensive R Archive Network (CRAN) has none, the configure script of the package links R's own OpenMP runtime when
an `omp.h` is available (from Homebrew or the OpenMP package of mac.r-project.org), otherwise Homebrew's libomp, and
builds single-threaded without either.

---

## Console walk-through

### Part 1: early stopping

Part 1 draws $n = 1{,}000$ observations of $p = 5{,}000$ variables and then $n = 5{,}000$ observations of $p = 1{,}000$
variables, each time with $L = 10p$ standard normal dummies after `set.seed(42)`. Five true coefficients equal to 1 sit
on the variables 5, 28, 150, 399 and 421, the 1-based positions of the C++ variables 4, 27, 149, 398 and 420, and
`snr = 1` gives a noise standard deviation of about 2.2. T-NCGMP centers and scales the data itself
(`normalize = TRUE, intercept = TRUE`) with the line-search variant and runs to $T = 10$.

```text
============================================================
Demo 1: Basic T-NCGMP with Early Stopping
============================================================
High-dimensional (p > n)
Configuration:
  n = 1000, p = 5000
  num_dummies = 50000
  T_stop = 10
  True support size = 5
  True support: 28 150 399 421 5
  True coefficients: 1 1 1 1 1
  SNR = 1

[Info] TNCGMP_LineSearch sequence
  Samples (n): 1000
  Features (p): 55000
  Max steps: 7992


Selection:
  Predictors: {150, 5, 28, 421, 399, 3121, 3227}
  Dummies: {11752, 46149, 7971, 49131, 19122, 14373, 53251, 36424, 50291, 34591}
  Path: [+v150, +v5, +v28, +v421, +v399, +v3121, +D6752, +D41149, +D2971, +v3227, +D44131, +D14122, +D9373, +D48251, +D31424, +D45291, +D29591]

Selection Quality:
  True Positives:  5
  False Positives: 2
  False Negatives: 0
  FDP:             0.285714
  TPP:             1
  Precision:       0.714286
  Recall:          1
  F1 Score:        0.833333



============================================================
Demo 1: Basic T-NCGMP with Early Stopping
============================================================
Low-dimensional (n > p)
Configuration:
  n = 5000, p = 1000
  num_dummies = 10000
  T_stop = 10
  True support size = 5
  True support: 28 150 399 421 5
  True coefficients: 1 1 1 1 1
  SNR = 1

[Info] TNCGMP_LineSearch sequence
  Samples (n): 5000
  Features (p): 11000
  Max steps: 39992


Selection:
  Predictors: {5, 399, 28, 421, 150}
  Dummies: {2610, 5859, 6902, 5211, 4296, 3277, 4047, 6554, 4635, 1219}
  Path: [+v5, +v399, +v28, +v421, +v150, +D1610, +D4859, +D5902, +D4211, +D3296, +D2277, +D3047, +D5554, +D3635, +D219]

Selection Quality:
  True Positives:  5
  False Positives: 0
  False Negatives: 0
  FDP:             0
  TPP:             1
  Precision:       1
  Recall:          1
  F1 Score:        1
```

The line-search variant takes exactly the path of terminating matching pursuit (T-MP) in both cases. For $p > n$ the
selection holds the five true variables and the null variables `v3121` and `v3227`, with a false discovery proportion
(FDP) of $2/7 = 0.286$ and a true positive proportion (TPP) of 1, and for $n > p$ it is exactly the true support.

The `Predictors` and `Dummies` lines give 1-based columns of the combined matrix $[\mathbf{X}, \mathbf{D}]$, in the
order in which the variables entered, and the dummies take the columns $p + 1$ to $p + L$. The `Path` line numbers the
dummies on their own, so column `11752` is dummy `D6752`, because the $p = 5{,}000$ columns of $\mathbf{X}$ come first.
The step limit `Max steps` is $8 \min(n - 1, p + L)$, because the intercept takes one degree of freedom, which gives
7,992 and 39,992.

### Part 2: external normalization

Part 2 uses the same data but centers and scales $\mathbf{X}$ and $\mathbf{D}$ outside the solver with
`ml_lp_norm_scaler(norm_type = "L2", center = TRUE)` (unit $L_2$ norm), through `$fit()` and `$transform_inplace()`, and
centers $\mathbf{y}$. T-NCGMP then runs without its own normalization and intercept
(`normalize = FALSE, intercept = FALSE`), again with the line-search variant. The part starts with the case $n > p$.

```text
============================================================
=== Demo 2: T-NCGMP with External Normalization ===
============================================================
Low-dimensional (n > p)
Configuration:
  n = 5000, p = 1000
  num_dummies = 10000
  T_stop = 10
  True support size = 5
  True support: 5 28 150 399 421
  True coefficients: 1 1 1 1 1
  SNR = 1

Applying external L2 normalization...
[Info] TNCGMP_LineSearch sequence
  Samples (n): 5000
  Features (p): 11000
  Max steps: 40000


Selection:
  Predictors: {5, 399, 28, 421, 150}
  Dummies: {2610, 5859, 6902, 5211, 4296, 3277, 4047, 6554, 4635, 1219}
  Path: [+v5, +v399, +v28, +v421, +v150, +D1610, +D4859, +D5902, +D4211, +D3296, +D2277, +D3047, +D5554, +D3635, +D219]

Selection Quality:
  True Positives:  5
  False Positives: 0
  False Negatives: 0
  FDP:             0
  TPP:             1
  Precision:       1
  Recall:          1
  F1 Score:        1
```

The selection and the path equal those of Part 1, and the case $p > n$ that follows repeats the Part 1 path as well. So
the external normalization and the internal one lead to the same solver run. Only the step limit changes to 40,000 and
8,000, because the data are not marked as precentered and the solver takes the rank as $n$ instead of $n - 1$.

### Part 3: checkpoint and warm start

Part 3 uses a small problem with $n = 100$, $p = 50$, $L = 50$ and the three true coefficients 2.5, −1.8 and 3.2 on the
variables 11, 26 and 41 (the C++ variables 10, 25 and 40). It scales $\mathbf{X}$ and $\mathbf{D}$ once in front with
`MLLpNormScaler$fit_transform_inplace()` and centers $\mathbf{y}$, and three readers with the line-search variant map
the same R matrices without copies. A reference solver runs to $T = 15$. A second solver runs to $T = 7$ and writes its
state with `$save()` to `tncgmp_checkpoint.bin`. A third one is constructed with `tsolver_ncgmp()` on the same matrices,
loads that file with `$load()` and continues to $T = 15$. The R binding loads into an existing solver, while the C++
demo uses the static factory `load(filename, X, D)`. At the end the scalers give the data back with
`$inverse_transform_inplace()`.

```text
============================================================
=== Demo 3: T-NCGMP Serialization & Warm Start ===
============================================================
Configuration:
  n = 100, p = 50
  num_dummies = 50
  T_stop = 15
  True support size = 3
  True support: 11 26 41
  True coefficients: 2.5 -1.8 3.2
  SNR = 1

[Info] TNCGMP_LineSearch sequence
  Samples (n): 100
  Features (p): 100
  Max steps: 800

✓ Reference completed with 29 steps

[Info] TNCGMP_LineSearch sequence
  Samples (n): 100
  Features (p): 100
  Max steps: 800

Checkpoint at partial stop: 21 steps
✓ Checkpoint saved at 'tncgmp_checkpoint.bin'
[Info] TNCGMP_LineSearch sequence
  Samples (n): 100
  Features (p): 100
  Max steps: 800

[Info] [TNCGMP_LineSearch] reconnect successful: Unified space ready.
Loaded from checkpoint: 21 steps

COMPARISON:
Reference steps: 29
Reloaded steps:  29
RSS diff:   0
R2 diff:    0
✓ Paths match
✓ Checkpoint file removed
```

The checkpoint holds the first 21 steps, up to $T = 7$. The reloaded solver continues to the same 29 steps as the
reference, with differences of exactly 0 in the residual sum of squares (RSS) and in $R^2$, and `identical()` confirms
the same actions. T-MP needs the same 29 steps on this data. The solvers of this part run with `verbose = TRUE` and
print their settings, and their step limit of 800 is $8 \min(n, p + L)$ for data that are not marked as precentered. The
loading solver also reports that it reconnected to the data. Writers would not work here, because each of them centers
and scales the matrices in place, and a second writer on a claimed matrix raises an error under the in-place contract of
the library.

### Part 4: memory-mapped data

Part 4 draws the $p > n$ data of Part 1 again ($n = 1{,}000$, $p = 5{,}000$, $L = 50{,}000$), writes $\mathbf{X}$ and
$\mathbf{D}$ with `mem_matrix_from()` to the files `demo_tncgmp_X.bin` and `demo_tncgmp_D.bin` next to the script, 40 MB
and 400 MB of doubles, and drops the in-memory copies. T-NCGMP then runs as a writer with the line-search variant on the
returned `mmap_matrix` handles to $T = 10$, so it centers and scales the mapped files in place. $\mathbf{y}$ stays in R
memory, because the R binding takes the response as a numeric vector. The C++ demo maps all three and generates
$p = 500{,}000$ directly on disk, about 44 GB, while the R port keeps the size of Part 1.

```text
============================================================
=== Demo 4: T-NCGMP with Memory-Mapped Data ===
============================================================
Configuration:
  n = 1000, p = 5000
  num_dummies = 50000
  T_stop = 10
  True support size = 5
  True support: 5 28 150 399 421
  True coefficients: 1 1 1 1 1
  SNR = 1

Generating memory-mapped data...
✓ Data generated on disk

Running T-NCGMP on memory-mapped data...
[Info] TNCGMP_LineSearch sequence
  Samples (n): 1000
  Features (p): 55000
  Max steps: 7992

✓ T-NCGMP completed


Selection:
  Predictors: {150, 5, 28, 421, 399, 3121, 3227}
  Dummies: {11752, 46149, 7971, 49131, 19122, 14373, 53251, 36424, 50291, 34591}
  Path: [+v150, +v5, +v28, +v421, +v399, +v3121, +D6752, +D41149, +D2971, +v3227, +D44131, +D14122, +D9373, +D48251, +D31424, +D45291, +D29591]

Selection Quality:
  True Positives:  5
  False Positives: 2
  False Negatives: 0
  FDP:             0.285714
  TPP:             1
  Precision:       0.714286
  Recall:          1
  F1 Score:        0.833333

Cleaning up files...
✓ All files removed
```

The selection and the path equal the $p > n$ run of Part 1, with the step limit 7,992 of the internal normalization. An
`on.exit()` handler removes the file when the part ends, also after an error.

### Part 5: terminated solution paths

Part 5 repeats the quick start of the R tlars vignette. With $n = 150$, $p = 300$, five true coefficients equal to 1 on
the variables 1 to 5 and $L = p = 300$ dummies, one T-NCGMP object per variant, line search and fully corrective, runs
to $T = 1$ and is then warm-started to $T = 2$ and $T = 5$. Each call of `$execute_step()` continues the stored path,
and `path_recorder()` writes a snapshot of the path after each call to `simulation_results/data/`, in the
comma-separated values (CSV) format of the C++ demo with 1-based indices. The setting `snr = 5` gives a noise standard
deviation of about 1, as in the vignette.

```text
============================================================
=== Demo 5: T-NCGMP Terminated Solution Paths (line search) ===
============================================================
Configuration:
  n = 150, p = 300
  num_dummies = 300
  T_stop = 5
  True support size = 5
  True support: 1 2 3 4 5
  True coefficients: 1 1 1 1 1
  SNR = 5

T_stop = 1: steps =  8, predictors =  7, dummies = 1, FDP = 0.286, TPP = 1.000
T_stop = 2: steps =  9, predictors =  7, dummies = 2, FDP = 0.286, TPP = 1.000
T_stop = 5: steps = 13, predictors =  8, dummies = 5, FDP = 0.375, TPP = 1.000

Selection:
  Predictors: {1, 2, 4, 3, 5, 88, 207, 238}
  Dummies: {449, 413, 301, 518, 530}
  Path: [+v1, +v2, +v4, +v3, +v5, +v88, +v207, +D149, +D113, +D1, +v238, +D218, +D230]

Path data written to:
  .../R/tsolvers/ad/demo_ts_10_tncgmp/simulation_results/data/tncgmp_linesearch_terminated_paths_path.csv
  .../R/tsolvers/ad/demo_ts_10_tncgmp/simulation_results/data/tncgmp_linesearch_terminated_paths_actions.csv


============================================================
=== Demo 5: T-NCGMP Terminated Solution Paths (fully corrective) ===
============================================================
Configuration:
  n = 150, p = 300
  num_dummies = 300
  T_stop = 5
  True support size = 5
  True support: 1 2 3 4 5
  True coefficients: 1 1 1 1 1
  SNR = 5

T_stop = 1: steps =  8, predictors =  7, dummies = 1, FDP = 0.286, TPP = 1.000
T_stop = 2: steps =  9, predictors =  7, dummies = 2, FDP = 0.286, TPP = 1.000
T_stop = 5: steps = 13, predictors =  8, dummies = 5, FDP = 0.375, TPP = 1.000

Selection:
  Predictors: {1, 2, 4, 3, 5, 88, 207, 238}
  Dummies: {338, 390, 418, 542, 449}
  Path: [+v1, +v2, +v4, +v3, +v5, +v88, +v207, +D38, +D90, +v238, +D118, +D242, +D149]

Path data written to:
  .../R/tsolvers/ad/demo_ts_10_tncgmp/simulation_results/data/tncgmp_fullycorrective_terminated_paths_path.csv
  .../R/tsolvers/ad/demo_ts_10_tncgmp/simulation_results/data/tncgmp_fullycorrective_terminated_paths_actions.csv
```

Both variants reach $T = 1$, $T = 2$ and $T = 5$ after 8, 9 and 13 steps with the same selection, the five true
variables and the null variables 88, 207 and 238, so the FDP is $2/7 = 0.286$ at $T = 1$ and $T = 2$ and $3/8 = 0.375$
at $T = 5$ while the TPP stays at 1. They differ in the dummies only. The line-search variant takes the dummies 149,
113, 1, 218 and 230 of T-MP, and the fully corrective variant the dummies 38, 90, 118, 242 and 149 of terminating
orthogonal matching pursuit (T-OMP). Both path files are byte-identical to those of T-MP and T-OMP.

The figure shows both paths at $T = 5$, where the red lines also mark where the runs to $T = 1$ and $T = 2$ ended.
Original variables are black, dummies red and dashed, a red vertical line marks each included dummy, and the top axis
gives the 1-based index of the variable that enters at each step, with D for a dummy.

![T-NCGMP paths at T = 5 for both variants](simulation_results/plots/tncgmp_terminated_paths_variants.png)

---

## Technical notes

- Part 3 writes the checkpoint `tncgmp_checkpoint.bin` next to the script, under a path relative to the working
  directory, and removes it after the comparison.
- Part 4 writes $\mathbf{X}$ and $\mathbf{D}$ into the two temporary files `demo_tncgmp_X.bin` and `demo_tncgmp_D.bin`
  of 440 MB next to the script, and an `on.exit()` handler removes them at the end, also when the run fails.
- All indices are 1-based, in the console output, the path files and the figure, while the C++ and Python demos count
  from 0. `set.seed()` takes the C++ seed values, and R's Mersenne-Twister draws other numbers from them, so the paths
  differ from the C++ and Python runs of the same setup.
- The library prints its log lines (`[Info] ...`) through `Rcpp::Rcout`, so they appear in order with the output of
  `cat()`, also when the output goes to a file or a pipe, and the R demos need no line-buffering setup.
- `print_selection()` colours the `Path` line with terminal escape codes (true variables green, null variables red,
  dummies blue), which the log keeps and the console blocks above leave out.
- The path data and figures under `simulation_results/` are committed, so the figure is visible without a run.
