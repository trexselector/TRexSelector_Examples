# Demo: T-ENET (Elastic Net) Solver (R)

## Purpose

This demo runs the terminating elastic net (T-ENET) solver of the TRexSelector R package on its own, outside the
Terminating-Random Experiments (T-Rex) selector, through `tsolver_enet()`, which constructs an object of the R6 class
`TSolverENET`. It mirrors the [C++ demo](../../../../cpp/tsolvers/ad/demo_ts_04_tenet/README.md) and the [Python
demo](../../../../Python/tsolvers/ad/demo_ts_04_tenet/README.md) part by part, with the same settings, seed values and
console format, while R's Mersenne-Twister draws the data and all indices are 1-based, so the numbers differ from the
other two runs. The elastic net adds a ridge penalty with weight $\lambda_2$ to the lasso, and T-ENET follows its path
with the least angle regression algorithm of Zou and Hastie. The ridge part lets the active set grow past $n$. Every
part of the demo uses $\lambda_2 = 0.5$.

The demo has five parts:

1. early stopping with internal normalization, for $p > n$ and $n > p$,
2. the same data normalized outside the solver,
3. a checkpoint saved to disk, reloaded and continued,
4. the predictor and dummy matrices memory-mapped from disk,
5. terminated solution paths of one warm-started object, drawn as a figure.

---

## Key idea

A terminating solver does not compute the whole path. It stops once $T$ dummies have entered the active set:

```math
\hat{\boldsymbol{\beta}}^{(T)} = \mathrm{TENET}(\mathbf{X}, \mathbf{D}, \mathbf{y}; T, \lambda_2).
```

Part 1 of the demo calls

```r
solver <- tsolver_enet(
  dat$X, dat$D, dat$y,
  options = tsolver_options(lambda2 = lambda2, normalize = TRUE, intercept = TRUE, verbose = TRUE)
)
solver$execute_step(T_stop, early_stop = TRUE)
```

and the path stops as soon as the number of active dummies reaches `T_stop`. A later call with a larger `T_stop`
continues the stored path, which Part 5 uses for the warm start.

---

## Running the demo

From the repository root, with the TRexSelector R package 2.1.0 installed:

```bash
Rscript R/tsolvers/ad/demo_ts_04_tenet/demo_ts_04_tenet.R        # Parts 1-5
Rscript R/tsolvers/ad/demo_ts_04_tenet/demo_ts_04_tenet.R 1 2 3  # Parts 1 to 3
Rscript R/tsolvers/ad/demo_ts_04_tenet/demo_ts_04_tenet.R 5      # Part 5 only
R/tsolvers/ad/demo_ts_04_tenet/generate_plots.sh                 # path figure from the Part 5 data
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
T-Elastic Net Demo Suite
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
`snr = 1` gives a noise standard deviation of about 2.2. T-ENET centers and scales the data itself
(`normalize = TRUE, intercept = TRUE`) with $\lambda_2 = 0.5$ and runs to $T = 10$.

```text
============================================================
Demo 1: Basic T-Elastic Net with Early Stopping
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

[Info] TENET sequence
  Samples (n): 1000
  Features (p): 55000 (5000 real + 50000 dummies)
  Max steps: 7992


Selection:
  Predictors: {150, 28, 5, 421, 399}
  Dummies: {42081, 29747, 46149, 13635, 18397, 11752, 5178, 38277, 22913, 43834}
  Path: [+v150, +v28, +v5, +v421, +v399, +D37081, +D24747, +D41149, +D8635, +D13397, +D6752, +D178, +D33277, +D17913, +D38834]

Selection Quality:
  True Positives:  5
  False Positives: 0
  False Negatives: 0
  FDP:             0
  TPP:             1
  Precision:       1
  Recall:          1
  F1 Score:        1

T-Elastic Net Diagnostics:
  Removals: 0
  Cycling ratio: 0.0000



============================================================
Demo 1: Basic T-Elastic Net with Early Stopping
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

[Info] TENET sequence
  Samples (n): 5000
  Features (p): 11000 (1000 real + 10000 dummies)
  Max steps: 39992


Selection:
  Predictors: {5, 399, 28, 421, 150, 93, 534}
  Dummies: {4047, 1825, 2610, 10399, 5211, 6510, 3277, 1545, 6571, 5028}
  Path: [+v5, +v399, +v28, +v421, +v150, +D3047, +v93, +D825, +D1610, +D9399, +D4211, +v534, +D5510, +D2277, +D545, +D5571, +D4028]

Selection Quality:
  True Positives:  5
  False Positives: 2
  False Negatives: 0
  FDP:             0.285714
  TPP:             1
  Precision:       0.714286
  Recall:          1
  F1 Score:        0.833333

T-Elastic Net Diagnostics:
  Removals: 0
  Cycling ratio: 0.0000
```

For $p > n$ the five true variables enter first and ten dummies follow, so the path ends after 15 steps with exactly the
true support, a false discovery proportion (FDP) of 0 and a true positive proportion (TPP) of 1, while terminating least
angle regression (T-LARS) admits the null variable `v3121` on the same data. For $n > p$ the null variable 93 enters at
step 7, after the first dummy, and the null variable 534 at step 12, so the selection holds seven variables with an FDP
of $2/7 = 0.286$, while T-LARS selects exactly the true support. The diagnostics report no removal in either case. The
C++ draw shows the opposite pattern, with one null variable for $p > n$ and none for $n > p$.

The `Predictors` and `Dummies` lines give 1-based columns of the combined matrix $[\mathbf{X}, \mathbf{D}]$, in the
order in which the variables entered, and the dummies take the columns $p + 1$ to $p + L$. The `Path` line numbers the
dummies on their own, so column `42081` is dummy `D37081`, because the $p = 5{,}000$ columns of $\mathbf{X}$ come first.
The step limit `Max steps` is $8 \min(n - 1, p + L)$, because the intercept takes one degree of freedom, which gives
7,992 and 39,992.

### Part 2: external normalization

Part 2 uses the same data but centers and scales $\mathbf{X}$ and $\mathbf{D}$ outside the solver with
`ml_lp_norm_scaler(norm_type = "L2", center = TRUE)` (unit $L_2$ norm), through `$fit()` and `$transform_inplace()`, and
centers $\mathbf{y}$. T-ENET then runs without its own normalization and intercept
(`normalize = FALSE, intercept = FALSE`), again with $\lambda_2 = 0.5$. The part starts with the case $n > p$.

```text
============================================================
=== Demo 2: T-Elastic Net with External Normalization ===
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
[Info] TENET sequence
  Samples (n): 5000
  Features (p): 11000 (1000 real + 10000 dummies)
  Max steps: 40000


Selection:
  Predictors: {5, 399, 28, 421, 150, 93, 534}
  Dummies: {4047, 1825, 2610, 10399, 5211, 6510, 3277, 1545, 6571, 5028}
  Path: [+v5, +v399, +v28, +v421, +v150, +D3047, +v93, +D825, +D1610, +D9399, +D4211, +v534, +D5510, +D2277, +D545, +D5571, +D4028]

Selection Quality:
  True Positives:  5
  False Positives: 2
  False Negatives: 0
  FDP:             0.285714
  TPP:             1
  Precision:       0.714286
  Recall:          1
  F1 Score:        0.833333

T-Elastic Net Diagnostics:
  Removals: 0
  Cycling ratio: 0.0000
```

The selection and the path equal those of Part 1, and the case $p > n$ that follows repeats the Part 1 path as well. So
the external normalization and the internal one lead to the same solver run. Only the step limit changes to 40,000 and
8,000, because the data are not marked as precentered and the solver takes the rank as $n$ instead of $n - 1$.

### Part 3: checkpoint and warm start

Part 3 uses a small problem with $n = 100$, $p = 50$, $L = 50$ and the three true coefficients 2.5, −1.8 and 3.2 on the
variables 11, 26 and 41 (the C++ variables 10, 25 and 40). It scales $\mathbf{X}$ and $\mathbf{D}$ once in front with
`MLLpNormScaler$fit_transform_inplace()` and centers $\mathbf{y}$, and three readers with $\lambda_2 = 0.5$ map the same
R matrices without copies. A reference solver runs to $T = 15$. A second solver runs to $T = 7$ and writes its state
with `$save()` to `tenet_checkpoint.bin`. A third one is constructed with `tsolver_enet()` on the same matrices, loads
that file with `$load()` and continues to $T = 15$. The R binding loads into an existing solver, while the C++ demo uses
the static factory `load(filename, X, D)`. At the end the scalers give the data back with
`$inverse_transform_inplace()`.

```text
============================================================
=== Demo 3: T-Elastic Net Serialization & Path Consistency ===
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

Checkpoint at partial stop: 22 steps
✓ Checkpoint saved at 'tenet_checkpoint.bin'
Loaded from checkpoint: 22 steps

COMPARISON:
Reference steps: 34
Reloaded steps:  34
RSS diff:   0
R2 diff:    0
✓ Paths match

T-Elastic Net Diagnostics:
  Removals: 0
  Cycling ratio: 0.0000
✓ Checkpoint file removed
```

The checkpoint holds the first 22 steps, up to $T = 7$. The reloaded solver continues to the same 34 steps as the
reference, with differences of exactly 0 in the residual sum of squares (RSS) and in $R^2$, and `identical()` confirms
the same actions. T-LARS needs 33 steps on the same data, and the diagnostics report no removal. Writers would not work
here, because each of them centers and scales the matrices in place, and a second writer on a claimed matrix raises an
error under the in-place contract of the library.

### Part 4: memory-mapped data

Part 4 draws the $p > n$ data of Part 1 again ($n = 1{,}000$, $p = 5{,}000$, $L = 50{,}000$), writes $\mathbf{X}$ and
$\mathbf{D}$ with `mem_matrix_from()` to the files `demo_tenet_X.bin` and `demo_tenet_D.bin` next to the script, 40 MB
and 400 MB of doubles, and drops the in-memory copies. T-ENET then runs as a writer with $\lambda_2 = 0.5$ on the
returned `mmap_matrix` handles to $T = 10$, so it centers and scales the mapped files in place. $\mathbf{y}$ stays in R
memory, because the R binding takes the response as a numeric vector. The C++ demo maps all three and generates
$p = 500{,}000$ directly on disk, about 44 GB, while the R port keeps the size of Part 1.

```text
============================================================
=== Demo 4: T-Elastic Net with Memory-Mapped Data ===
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

Running T-Elastic Net on memory-mapped data...
[Info] TENET sequence
  Samples (n): 1000
  Features (p): 55000 (5000 real + 50000 dummies)
  Max steps: 7992

✓ T-Elastic Net completed


Selection:
  Predictors: {150, 28, 5, 421, 399}
  Dummies: {42081, 29747, 46149, 13635, 18397, 11752, 5178, 38277, 22913, 43834}
  Path: [+v150, +v28, +v5, +v421, +v399, +D37081, +D24747, +D41149, +D8635, +D13397, +D6752, +D178, +D33277, +D17913, +D38834]

Selection Quality:
  True Positives:  5
  False Positives: 0
  False Negatives: 0
  FDP:             0
  TPP:             1
  Precision:       1
  Recall:          1
  F1 Score:        1

T-Elastic Net Diagnostics:
  Removals: 0
  Cycling ratio: 0.0000

Cleaning up files...
✓ All files removed
```

The selection and the path equal the $p > n$ run of Part 1, with the step limit 7,992 of the internal normalization. An
`on.exit()` handler removes the file when the part ends, also after an error.

### Part 5: terminated solution paths

Part 5 repeats the quick start of the R tlars vignette. With $n = 150$, $p = 300$, five true coefficients equal to 1 on
the variables 1 to 5 and $L = p = 300$ dummies, one T-ENET object runs to $T = 1$ and is then warm-started to $T = 2$
and $T = 5$. Each call of `$execute_step()` continues the stored path, and `path_recorder()` writes a snapshot of the
path after each call to `simulation_results/data/`, in the comma-separated values (CSV) format of the C++ demo with
1-based indices. The setting `snr = 5` gives a noise standard deviation of about 1, as in the vignette.

```text
============================================================
=== Demo 5: T-Elastic Net Terminated Solution Paths ===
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
T_stop = 2: steps =  7, predictors =  5, dummies = 2, FDP = 0.000, TPP = 1.000
T_stop = 5: steps = 13, predictors =  8, dummies = 5, FDP = 0.375, TPP = 1.000

Selection:
  Predictors: {1, 2, 4, 3, 5, 149, 185, 126}
  Dummies: {522, 488, 323, 395, 555}
  Path: [+v1, +v2, +v4, +v3, +v5, +D222, +D188, +v149, +D23, +v185, +v126, +D95, +D255]

Path data written to:
  .../R/tsolvers/ad/demo_ts_04_tenet/simulation_results/data/tenet_terminated_paths_path.csv
  .../R/tsolvers/ad/demo_ts_04_tenet/simulation_results/data/tenet_terminated_paths_actions.csv
```

The five true variables enter first, and the runs to $T = 1$ and $T = 2$ end after six and seven steps with an FDP of 0.
The run to $T = 5$ admits the null variables 149, 185 and 126 between the dummies, so the FDP at $T = 5$ is
$3/8 = 0.375$, below the 0.5 of T-LARS, while the TPP stays at 1.

The figure shows the three snapshots, and each one continues the previous path. Original variables are black, dummies
red and dashed, a red vertical line marks each included dummy, and the top axis gives the 1-based index of the variable
that enters at each step, with D for a dummy.

![T-ENET terminated solution paths for T = 1, 2 and 5](simulation_results/plots/tenet_terminated_paths.png)

---

## Technical notes

- Part 3 writes the checkpoint `tenet_checkpoint.bin` next to the script, under a path relative to the working
  directory, and removes it after the comparison.
- Part 4 writes $\mathbf{X}$ and $\mathbf{D}$ into the two temporary files `demo_tenet_X.bin` and `demo_tenet_D.bin` of
  440 MB next to the script, and an `on.exit()` handler removes them at the end, also when the run fails.
- All indices are 1-based, in the console output, the path files and the figure, while the C++ and Python demos count
  from 0. `set.seed()` takes the C++ seed values, and R's Mersenne-Twister draws other numbers from them, so the paths
  differ from the C++ and Python runs of the same setup.
- The library prints its log lines (`[Info] ...`) through `Rcpp::Rcout`, so they appear in order with the output of
  `cat()`, also when the output goes to a file or a pipe, and the R demos need no line-buffering setup.
- `print_selection()` colours the `Path` line with terminal escape codes (true variables green, null variables red,
  dummies blue), which the log keeps and the console blocks above leave out.
- The path data and figures under `simulation_results/` are committed, so the figure is visible without a run.
