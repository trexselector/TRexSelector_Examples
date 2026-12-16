# Demo: T-AFS (Adaptive Forward Stepwise) Solver (R)

## Purpose

This demo runs the terminating adaptive forward stepwise (T-AFS) solver of the TRexSelector R package on its own,
outside the Terminating-Random Experiments (T-Rex) selector, through `tsolver_afs()`, which constructs an object of the
R6 class `TSolverAFS`. It mirrors the [C++ demo](../../../../cpp/tsolvers/ad/demo_ts_12_tafs/README.md) and the [Python
demo](../../../../Python/tsolvers/ad/demo_ts_12_tafs/README.md) part by part, with the same settings, seed values and
console format, while R's Mersenne-Twister draws the data and all indices are 1-based, so the numbers differ from the
other two runs. Its shrinkage parameter $\rho \in (0, 1]$ sets how far each step goes. With $\rho = 1$ T-AFS equals
terminating orthogonal matching pursuit (T-OMP) step for step, and small values of $\rho$ bring it close to terminating
least angle regression (T-LARS). Parts 1 to 4 use $\rho = 1$, and Part 5 draws four values.

The demo has five parts:

1. early stopping with internal normalization, for $p > n$ and $n > p$,
2. the same data normalized outside the solver,
3. a checkpoint saved to disk, reloaded and continued,
4. the predictor and dummy matrices memory-mapped from disk,
5. terminated solution paths for four values of $\rho$, drawn as a figure.

---

## Key idea

A terminating solver does not compute the whole path. It stops once $T$ dummies have entered the active set:

```math
\hat{\boldsymbol{\beta}}^{(T)} = \mathrm{TAFS}(\mathbf{X}, \mathbf{D}, \mathbf{y}; T, \rho).
```

Part 1 of the demo calls

```r
solver <- tsolver_afs(
  dat$X, dat$D, dat$y,
  options = tsolver_options(rho_afs = rho, normalize = TRUE, intercept = TRUE, verbose = TRUE)
)
solver$execute_step(T_stop, early_stop = TRUE)
```

and the path stops as soon as the number of active dummies reaches `T_stop`. A later call with a larger `T_stop`
continues the stored path, which Part 5 uses for the warm start.

---

## Running the demo

From the repository root, with the TRexSelector R package 2.1.0 installed:

```bash
Rscript R/tsolvers/ad/demo_ts_12_tafs/demo_ts_12_tafs.R        # Parts 1-5
Rscript R/tsolvers/ad/demo_ts_12_tafs/demo_ts_12_tafs.R 1 2 3  # Parts 1 to 3
Rscript R/tsolvers/ad/demo_ts_12_tafs/demo_ts_12_tafs.R 5      # Part 5 only
R/tsolvers/ad/demo_ts_12_tafs/generate_plots.sh                # path figure from the Part 5 data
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
T-AFS Demo Suite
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
`snr = 1` gives a noise standard deviation of about 2.2. T-AFS centers and scales the data itself
(`normalize = TRUE, intercept = TRUE`) with $\rho = 1$ and runs to $T = 10$.

```text
============================================================
Demo 1: Basic T-AFS with Early Stopping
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

[Info] TAFS sequence
  Samples (n): 1000
  Features (p): 55000
  Shrinkage (rho): 1
  Max steps: 7992


Selection:
  Predictors: {150, 5, 28, 421, 399, 3121, 3227}
  Dummies: {11752, 46149, 7971, 49131, 19122, 34591, 22715, 9121, 36424, 14373}
  Path: [+v150, +v5, +v28, +v421, +v399, +v3121, +D6752, +D41149, +D2971, +v3227, +D44131, +D14122, +D29591, +D17715, +D4121, +D31424, +D9373]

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
Demo 1: Basic T-AFS with Early Stopping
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

[Info] TAFS sequence
  Samples (n): 5000
  Features (p): 11000
  Shrinkage (rho): 1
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

With $\rho = 1$ T-AFS takes exactly the path of T-OMP in both cases, and the library prints the shrinkage in its header.
For $p > n$ the selection holds the five true variables and the null variables `v3121` and `v3227`, with a false
discovery proportion (FDP) of $2/7 = 0.286$ and a true positive proportion (TPP) of 1, and for $n > p$ it is exactly the
true support.

The `Predictors` and `Dummies` lines give 1-based columns of the combined matrix $[\mathbf{X}, \mathbf{D}]$, in the
order in which the variables entered, and the dummies take the columns $p + 1$ to $p + L$. The `Path` line numbers the
dummies on their own, so column `11752` is dummy `D6752`, because the $p = 5{,}000$ columns of $\mathbf{X}$ come first.
The step limit `Max steps` is $8 \min(n - 1, p + L)$, because the intercept takes one degree of freedom, which gives
7,992 and 39,992.

### Part 2: external normalization

Part 2 uses the same data but centers and scales $\mathbf{X}$ and $\mathbf{D}$ outside the solver with
`ml_lp_norm_scaler(norm_type = "L2", center = TRUE)` (unit $L_2$ norm), through `$fit()` and `$transform_inplace()`, and
centers $\mathbf{y}$. T-AFS then runs without its own normalization and intercept
(`normalize = FALSE, intercept = FALSE`), again with $\rho = 1$. The part starts with the case $n > p$.

```text
============================================================
=== Demo 2: T-AFS with External Normalization ===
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
[Info] TAFS sequence
  Samples (n): 5000
  Features (p): 11000
  Shrinkage (rho): 1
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
`MLLpNormScaler$fit_transform_inplace()` and centers $\mathbf{y}$, and three readers with $\rho = 1$ map the same R
matrices without copies. A reference solver runs to $T = 15$. A second solver runs to $T = 7$ and writes its state with
`$save()` to `tafs_checkpoint.bin`. A third one is constructed with `tsolver_afs()` on the same matrices, loads that
file with `$load()` and continues to $T = 15$. The R binding loads into an existing solver, while the C++ demo uses the
static factory `load(filename, X, D)`. At the end the scalers give the data back with `$inverse_transform_inplace()`.

```text
============================================================
=== Demo 3: T-AFS Serialization & Warm Start ===
============================================================
Configuration:
  n = 100, p = 50
  num_dummies = 50
  T_stop = 15
  True support size = 3
  True support: 11 26 41
  True coefficients: 2.5 -1.8 3.2
  SNR = 1

✓ Reference completed with 34 steps

Checkpoint at partial stop: 19 steps
✓ Checkpoint saved at 'tafs_checkpoint.bin'
Loaded from checkpoint: 19 steps

COMPARISON:
Reference steps: 34
Reloaded steps:  34
RSS diff:   0
R2 diff:    0
✓ Paths match
✓ Checkpoint file removed
```

The checkpoint holds the first 19 steps, up to $T = 7$. The reloaded solver continues to the same 34 steps as the
reference, with differences of exactly 0 in the residual sum of squares (RSS) and in $R^2$, and `identical()` confirms
the same actions. T-OMP needs the same 34 steps on this data. Writers would not work here, because each of them centers
and scales the matrices in place, and a second writer on a claimed matrix raises an error under the in-place contract of
the library.

### Part 4: memory-mapped data

Part 4 draws the $p > n$ data of Part 1 again ($n = 1{,}000$, $p = 5{,}000$, $L = 50{,}000$), writes $\mathbf{X}$ and
$\mathbf{D}$ with `mem_matrix_from()` to the files `demo_tafs_X.bin` and `demo_tafs_D.bin` next to the script, 40 MB and
400 MB of doubles, and drops the in-memory copies. T-AFS then runs as a writer with $\rho = 1$ on the returned
`mmap_matrix` handles to $T = 10$, so it centers and scales the mapped files in place. $\mathbf{y}$ stays in R memory,
because the R binding takes the response as a numeric vector. The C++ demo maps all three and generates $p = 500{,}000$
directly on disk, about 44 GB, while the R port keeps the size of Part 1.

```text
============================================================
=== Demo 4: T-AFS with Memory-Mapped Data ===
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

Running T-AFS on memory-mapped data...
[Info] TAFS sequence
  Samples (n): 1000
  Features (p): 55000
  Shrinkage (rho): 1
  Max steps: 7992

✓ T-AFS completed


Selection:
  Predictors: {150, 5, 28, 421, 399, 3121, 3227}
  Dummies: {11752, 46149, 7971, 49131, 19122, 34591, 22715, 9121, 36424, 14373}
  Path: [+v150, +v5, +v28, +v421, +v399, +v3121, +D6752, +D41149, +D2971, +v3227, +D44131, +D14122, +D29591, +D17715, +D4121, +D31424, +D9373]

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
the variables 1 to 5 and $L = p = 300$ dummies, one T-AFS object per $\rho \in \lbrace 0.1, 0.3, 0.5, 1 \rbrace$ runs to
$T = 1$ and is then warm-started to $T = 2$ and $T = 5$. Each call of `$execute_step()` continues the stored path, and
`path_recorder()` writes a snapshot of the path after each call to `simulation_results/data/`, in the comma-separated
values (CSV) format of the C++ demo with 1-based indices. The setting `snr = 5` gives a noise standard deviation of
about 1, as in the vignette.

```text
============================================================
=== Demo 5: T-AFS Terminated Solution Paths (rho = 0.1) ===
============================================================
Configuration:
  n = 150, p = 300
  num_dummies = 300
  T_stop = 5
  True support size = 5
  True support: 1 2 3 4 5
  True coefficients: 1 1 1 1 1
  SNR = 5

T_stop = 1: steps =  6, predictors =  5, dummies = 1, FDP = 0.000, TPP = 1.000
T_stop = 2: steps =  8, predictors =  6, dummies = 2, FDP = 0.167, TPP = 1.000
T_stop = 5: steps = 14, predictors =  9, dummies = 5, FDP = 0.444, TPP = 1.000

Selection:
  Predictors: {1, 2, 4, 3, 5, 149, 185, 126, 207}
  Dummies: {522, 488, 323, 555, 395}
  Path: [+v1, +v2, +v4, +v3, +v5, +D222, +v149, +D188, +D23, +v185, +v126, +D255, +v207, +D95]

Path data written to:
  .../R/tsolvers/ad/demo_ts_12_tafs/simulation_results/data/tafs_rho_0.1_terminated_paths_path.csv
  .../R/tsolvers/ad/demo_ts_12_tafs/simulation_results/data/tafs_rho_0.1_terminated_paths_actions.csv


============================================================
=== Demo 5: T-AFS Terminated Solution Paths (rho = 0.3) ===
============================================================
Configuration:
  n = 150, p = 300
  num_dummies = 300
  T_stop = 5
  True support size = 5
  True support: 1 2 3 4 5
  True coefficients: 1 1 1 1 1
  SNR = 5

T_stop = 1: steps =  6, predictors =  5, dummies = 1, FDP = 0.000, TPP = 1.000
T_stop = 2: steps = 10, predictors =  8, dummies = 2, FDP = 0.375, TPP = 1.000
T_stop = 5: steps = 15, predictors = 10, dummies = 5, FDP = 0.500, TPP = 1.000

Selection:
  Predictors: {1, 2, 4, 3, 5, 126, 207, 185, 68, 197}
  Dummies: {488, 555, 358, 390, 338}
  Path: [+v1, +v2, +v4, +v3, +v5, +D188, +v126, +v207, +v185, +D255, +D58, +v68, +D90, +v197, +D38]

Path data written to:
  .../R/tsolvers/ad/demo_ts_12_tafs/simulation_results/data/tafs_rho_0.3_terminated_paths_path.csv
  .../R/tsolvers/ad/demo_ts_12_tafs/simulation_results/data/tafs_rho_0.3_terminated_paths_actions.csv


============================================================
=== Demo 5: T-AFS Terminated Solution Paths (rho = 0.5) ===
============================================================
Configuration:
  n = 150, p = 300
  num_dummies = 300
  T_stop = 5
  True support size = 5
  True support: 1 2 3 4 5
  True coefficients: 1 1 1 1 1
  SNR = 5

T_stop = 1: steps =  6, predictors =  5, dummies = 1, FDP = 0.000, TPP = 1.000
T_stop = 2: steps =  9, predictors =  7, dummies = 2, FDP = 0.286, TPP = 1.000
T_stop = 5: steps = 12, predictors =  7, dummies = 5, FDP = 0.286, TPP = 1.000

Selection:
  Predictors: {1, 2, 4, 3, 5, 207, 185}
  Dummies: {488, 338, 390, 418, 518}
  Path: [+v1, +v2, +v4, +v3, +v5, +D188, +v207, +v185, +D38, +D90, +D118, +D218]

Path data written to:
  .../R/tsolvers/ad/demo_ts_12_tafs/simulation_results/data/tafs_rho_0.5_terminated_paths_path.csv
  .../R/tsolvers/ad/demo_ts_12_tafs/simulation_results/data/tafs_rho_0.5_terminated_paths_actions.csv


============================================================
=== Demo 5: T-AFS Terminated Solution Paths (rho = 1.0) ===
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
  .../R/tsolvers/ad/demo_ts_12_tafs/simulation_results/data/tafs_rho_1.0_terminated_paths_path.csv
  .../R/tsolvers/ad/demo_ts_12_tafs/simulation_results/data/tafs_rho_1.0_terminated_paths_actions.csv
```

The TPP is 1 in all runs, while the FDP depends on $\rho$. At $\rho = 0.1$ the dummy 222 enters right after the five
true variables, as with the terminating elastic net (T-ENET), and the null variables 149, 185, 126 and 207 follow
between the dummies, so the FDP is 0 at $T = 1$, $1/6 = 0.167$ at $T = 2$ and $4/9 = 0.444$ at $T = 5$. At $\rho = 0.3$
the path starts like the T-LARS path, with the dummy 188 and the null variable 126 after the true variables, and it
reaches the FDP values 0, 0.375 and 0.5 of T-LARS at $T = 1$, 2 and 5. At $\rho = 0.5$ only the null variables 207 and
185 enter, so the FDP stays at $2/7 = 0.286$ from $T = 2$ on. At $\rho = 1$ the null variables 88 and 207 enter before
the first dummy, and the path equals the T-OMP path, with byte-identical path files.

The figure shows each path at $T = 5$, where the red lines also mark where the runs to $T = 1$ and $T = 2$ ended.
Original variables are black, dummies red and dashed, a red vertical line marks each included dummy, and the top axis
gives the 1-based index of the variable that enters at each step, with D for a dummy.

![T-AFS paths at T = 5 for four values of rho](simulation_results/plots/tafs_terminated_paths_rho.png)

---

## Technical notes

- Part 3 writes the checkpoint `tafs_checkpoint.bin` next to the script, under a path relative to the working directory,
  and removes it after the comparison.
- Part 4 writes $\mathbf{X}$ and $\mathbf{D}$ into the two temporary files `demo_tafs_X.bin` and `demo_tafs_D.bin` of
  440 MB next to the script, and an `on.exit()` handler removes them at the end, also when the run fails.
- All indices are 1-based, in the console output, the path files and the figure, while the C++ and Python demos count
  from 0. `set.seed()` takes the C++ seed values, and R's Mersenne-Twister draws other numbers from them, so the paths
  differ from the C++ and Python runs of the same setup.
- The library prints its log lines (`[Info] ...`) through `Rcpp::Rcout`, so they appear in order with the output of
  `cat()`, also when the output goes to a file or a pipe, and the R demos need no line-buffering setup.
- `print_selection()` colours the `Path` line with terminal escape codes (true variables green, null variables red,
  dummies blue), which the log keeps and the console blocks above leave out.
- The path data and figures under `simulation_results/` are committed, so the figure is visible without a run.
