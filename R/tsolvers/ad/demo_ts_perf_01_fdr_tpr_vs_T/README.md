# Demo: FDR and TPR of the T-Solvers vs. T (R)

## Purpose

This demo compares the terminated solution paths of all demo T-solvers by their false discovery rate (FDR) and true
positive rate (TPR) as the number $T$ of included dummies grows. It mirrors the
[C++ demo](../../../../cpp/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/README.md) and the
[Python demo](../../../../Python/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/README.md) with the same settings, seeds and
console format, while R draws the data, so the numbers differ from both runs. Like them, it repeats the simulation
study of the R tlars vignette, runs it for every solver on the same data, and warm-starts each solver along the $T$
grid instead of fitting every $T$ from scratch. A least-squares refit on the selected variables then shows which $T$
gives the best estimate.

---

## Setup

- $n = 100$ observations and $p = 300$ variables with independent standard normal entries,
- ten true coefficients equal to 3 on a fixed random support, noise standard deviation about 1 (`snr = 90`),
- $L = p = 300$ standard normal dummies, drawn fresh in every run,
- $T \in \lbrace 1, 2, 5, 10, 20, 50, 100 \rbrace$ and 500 Monte Carlo runs,
- a fresh test set of 1,000 rows per run for the refit.

`draw_support()` of [`ts_perf_utils.R`](../../ts_perf_utils.R) draws the support once with `set.seed(12345)` and
`sort(sample.int(p, s))`, so it differs from the supports of the C++ and Python demos, and the demo prints it 1-based.
`gen_synthetic_data()` of [`ts_demo_utils.R`](../../ts_demo_utils.R) draws $\mathbf{X}$, $\mathbf{D}$ and the noise with
R's default generator, the Mersenne-Twister with normal draws by inversion. It sets the noise standard deviation to the
square root of the signal variance over `snr`, with the Bessel-corrected sample variance for $n \le 100$ as in the C++
data generator, so the signal variance of about $10 \cdot 3^2 = 90$ gives a noise level of about 1.

Each run keeps a copy of the raw $\mathbf{X}$ for the refit, centers and scales $\mathbf{X}$ and $\mathbf{D}$ in place
with `MLLpNormScaler` and centers $\mathbf{y}$ once. It hands them to all 15 solver configurations of
[`ts_perf_solvers.R`](../../ts_perf_solvers.R) as readers. These are the 12 solvers of the solver demos with their demo
settings (T-ENET with $\lambda_2 = 0.5$, T-NCGMP in its line-search variant) and T-AFS for
$\rho \in \lbrace 0.1, 0.3, 0.5, 1 \rbrace$. The readers are built with `normalize = FALSE`, `intercept = FALSE` and
`precentered = TRUE`. The centered design has rank $n - 1$, so the active sets stop at $n - 1 = 99$ variables, as with
a fitted intercept (T-ENET with $\lambda_2 > 0$ runs without this cap).

A variable counts as selected when its coefficient is nonzero, as in the Terminating-Random Experiments (T-Rex) selector
and the vignette. With the selected set $\widehat{\mathcal{A}}$ and the true support $\mathcal{A}$, the false discovery
proportion (FDP) and the true positive proportion (TPP) of a run are

```math
\mathrm{FDP} = \frac{\lvert \widehat{\mathcal{A}} \setminus \mathcal{A} \rvert}
{\max(1, \lvert \widehat{\mathcal{A}} \rvert)},
\qquad
\mathrm{TPP} = \frac{\lvert \widehat{\mathcal{A}} \cap \mathcal{A} \rvert}{\max(1, \lvert \mathcal{A} \rvert)},
```

and FDR and TPR are their means over the runs.

---

## Running the demo

From the repository root, with the TRexSelector R package installed:

```bash
Rscript R/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/demo_ts_perf_01_fdr_tpr_vs_T.R         # 500 runs, 6 workers
Rscript R/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/demo_ts_perf_01_fdr_tpr_vs_T.R 20 8    # 20 runs, 8 workers
R/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/generate_plots.sh                               # figures
```

The two optional arguments are the number of runs and of worker processes. `run_parallel()` of
[`ts_perf_utils.R`](../../ts_perf_utils.R) spreads the runs over R worker processes that `parallel::makePSOCKcluster()`
spawns, with no fork. Every worker loads the package and sets the library to one thread with
`trex_set_num_threads(1L)`, so each solver runs single-threaded inside its run, as the console header says. Spawned
workers run the demo in parallel on macOS, Linux and Windows alike. They also keep the thread setting, while the Open
Multi-Processing (OpenMP) runtime resets the thread count in a forked child.

- The 25 runs of the recorded run took 1.1 s with 6 workers on an Apple Silicon machine, against 0.3 s for the C++
  demo and 0.5 s for the Python one, and the section on steps and run time shows where the extra time lies.
- The result files carry the number of runs in their name (`fdr_tpr_vs_T_mc500.csv` and `.txt` for the full setting,
  `fdr_tpr_vs_T_mc25.*` for the recorded run), so a short test run does not overwrite the full one.
- `generate_plots.sh` draws the figures with the ggplot2 module [`ts_plt_utils.R`](../../ts_plt_utils.R) into
  `simulation_results/plots/`. Its `.pdf` files carry no creation date (`pdf(timestamp = FALSE)`), so a redraw of the
  same results gives the same bytes.
- Run $k$ draws its data with the seed `1000 + k` and its test set with the seed `2000000 + k`, so the results do not
  depend on the number of workers.

The output below is a reduced run with 25 runs on 6 workers on library commit f4424a5f (C++ 1.1.0, R 2.1.0,
Python 1.1.0), while the full setting of the demo is 500 runs.

---

## Console walk-through

### FDR and TPR

```text
n = 100, p = 300, L = p = 300, true coefficients: 10 x 3, SNR = 90
True support: 51 75 93 142 152 208 216 218 220 258
T grid: 1 2 5 10 20 50 100
15 solvers, 25 runs on 6 worker processes (single-threaded solvers)

FDR (%)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    13.6    17.2    32.0    46.7    65.4    81.4    81.5
T-LASSO                   13.3    17.5    31.8    47.2    65.0    81.5    81.6
T-Stepwise                10.7    14.1    32.3    45.0    63.1    80.8    81.0
T-ENET (lambda2 0.5)      16.3    20.5    36.8    49.7    64.7    82.8    90.5
T-Stagewise               12.8    16.8    31.5    47.0    65.2    82.6    90.5
T-OMP                     10.7    14.1    32.3    45.0    63.1    80.8    81.0
T-GP                       9.4    13.7    29.7    47.1    66.6    81.2    81.5
T-ACGP                     8.7    15.3    31.0    45.1    65.0    80.6    81.0
T-MP                       5.2    11.9    25.8    48.7    64.0    81.1    81.2
T-NCGMP                    5.2    11.9    25.8    48.7    64.0    81.1    81.2
T-OLS                      9.6    14.0    30.5    45.8    64.5    80.7    81.0
T-AFS (rho 0.1)           12.2    17.8    33.4    47.1    64.6    81.3    81.3
T-AFS (rho 0.3)            5.8    12.5    30.0    45.9    64.8    81.1    81.2
T-AFS (rho 0.5)            6.5    11.8    28.9    47.0    63.2    80.4    80.8
T-AFS (rho 1)             10.7    14.1    32.3    45.0    63.1    80.8    81.0

TPR (%)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    73.6    92.0    99.6   100.0   100.0   100.0   100.0
T-LASSO                   73.6    92.0   100.0   100.0   100.0   100.0   100.0
T-Stepwise               100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-ENET (lambda2 0.5)      64.8    81.6    92.8    98.4    99.2   100.0   100.0
T-Stagewise               73.6    92.0   100.0   100.0   100.0   100.0   100.0
T-OMP                    100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-GP                     100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-ACGP                   100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-MP                      97.6   100.0   100.0   100.0   100.0   100.0   100.0
T-NCGMP                   97.6   100.0   100.0   100.0   100.0   100.0   100.0
T-OLS                    100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 0.1)           78.0    97.6   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 0.3)           98.4   100.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 0.5)           98.0   100.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 1)            100.0   100.0   100.0   100.0   100.0   100.0   100.0
```

At $T = 1$ every solver keeps the FDR between 5.2% and 16.3%, and the TPR separates the families. The solvers that
refit by least squares after each entry (T-Stepwise, the orthogonal matching pursuit (OMP) family, T-OLS and T-AFS for
$\rho \ge 0.3$) find 97.6% to 100% of the true variables. T-LARS, T-LASSO and T-Stagewise find 73.6%, T-ENET 64.8%,
and T-AFS at $\rho = 0.1$ sits close to its least angle regression (LARS) end at 78.0%. The C++ and Python runs give
the same picture. Over all 105 entries the R tables differ from them by at most 8.2 percentage points in FDR and 7.2 in
TPR. The largest gap in standard errors is the FDR at $T = 1$ of T-Stepwise, T-OMP and T-AFS at $\rho = 1$, whose
identical paths read 10.7% in R against 3.5% in C++, 3.0 standard errors apart. Every other difference stays below
2.2 standard errors, so R agrees with both up to the Monte Carlo error of 25 runs.

As $T$ grows, the FDR rises alike for all solvers, on average to about 31% at $T = 5$, 47% at $T = 10$ and 64%
at $T = 20$. This follows from the exchangeability of null variables and dummies. The 290 null variables and the 300
dummies are independent standard normal columns that carry no information about $\mathbf{y}$, so a solver cannot tell
them apart, and every order in which they enter the path is equally likely. When the $T$-th dummy enters, the number
$V_T$ of null variables that entered before it follows a negative hypergeometric distribution with mean

```math
\mathbb{E}[V_T] = \frac{p - s}{L + 1}\,T = \frac{290}{301}\,T \approx 0.96\,T.
```

With $s = 10$ true variables that are nearly always found, a path holds about $10 + 0.96\,T$ variables, which matches
the tables. At $T = 20$, for example, the paths of all solvers hold 27.8 to 31.3 variables, and 17.8 to 21.3 of them
are null against the expected 19.3. This is the idea behind the T-Rex selector. The included dummies count the null
variables that entered, so they estimate the false discoveries of a path. The TPR reaches at least 99.6% by $T = 5$ for
every solver except T-ENET, which reaches 99.2% at $T = 20$ and 100% at $T = 50$. A single terminated path therefore
trades FDR against TPR through $T$, and the T-Rex selector aims to control the FDR by averaging many such paths with a
calibrated $T$ and $L$.

### Paths that end early

```text
Runs that reached T dummies (%)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     100     100     100     100     100      12       0
T-LASSO                    100     100     100     100     100      12       0
T-Stepwise                 100     100     100     100     100      16       0
T-ENET (lambda2 0.5)       100     100     100     100     100     100     100
T-Stagewise                100     100     100     100     100     100     100
T-OMP                      100     100     100     100     100      16       0
T-GP                       100     100     100     100     100      12       0
T-ACGP                     100     100     100     100     100      32       0
T-MP                       100     100     100     100     100      20       0
T-NCGMP                    100     100     100     100     100      20       0
T-OLS                      100     100     100     100     100      32       0
T-AFS (rho 0.1)            100     100     100     100     100      20       0
T-AFS (rho 0.3)            100     100     100     100     100      12       0
T-AFS (rho 0.5)            100     100     100     100     100      20       0
T-AFS (rho 1)              100     100     100     100     100      16       0

Average number of selected variables
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     8.8    11.7    15.5    19.9    29.7    54.2    54.3
T-LASSO                    8.7    11.7    15.6    20.1    29.7    54.4    54.7
T-Stepwise                11.4    11.9    15.3    18.6    27.8    52.8    53.1
T-ENET (lambda2 0.5)       8.0    10.8    15.4    20.5    29.6    60.0   107.1
T-Stagewise                8.6    11.6    15.4    20.0    30.2    58.6   105.6
T-OMP                     11.4    11.9    15.3    18.6    27.8    52.8    53.1
T-GP                      11.2    11.8    14.8    19.8    31.3    53.9    54.3
T-ACGP                    11.1    12.1    14.8    18.7    29.8    52.4    53.1
T-MP                      10.4    11.5    13.8    20.1    28.6    53.5    53.7
T-NCGMP                   10.4    11.5    13.8    20.1    28.6    53.5    53.7
T-OLS                     11.2    11.8    14.9    19.3    29.4    52.7    53.3
T-AFS (rho 0.1)            9.0    12.2    15.7    20.1    29.5    53.8    53.8
T-AFS (rho 0.3)           10.6    11.7    15.0    19.3    29.4    53.2    53.5
T-AFS (rho 0.5)           10.6    11.5    14.6    19.5    28.4    51.8    52.5
T-AFS (rho 1)             11.4    11.9    15.3    18.6    27.8    52.8    53.1
```

The readers are precentered, so the active set of most solvers is capped at the rank $n - 1 = 99$ of the centered
design, dummies included. At $T = 50$ only 12% to 32% of the runs reach 50 dummies before the cap, and no run
reaches 100. The paths then end with about 54 original variables and 45 dummies, and the FDR stays at about 81%. The
open markers in the figures show these $T$ values. T-NCGMP stops by the rules of T-MP and ends exactly like it.

Two solvers go further. T-ENET reaches 100 dummies in every run, because an elastic-net path with $\lambda_2 > 0$ may
hold more than $n$ variables, as in the algorithm of Zou and Hastie (2005). It ends at an FDR of 90.5% with about 107
selected variables. T-Stagewise freezes the variables it drops from the active set, and a frozen variable keeps its
coefficient, so its support grows past the cap while its active set stays at the cap. The dummies of the support count
toward $T$, so T-Stagewise reaches 50 and 100 dummies in every run. Its selection matches the expected
$10 + 0.96\,T$ with 58.6 variables at $T = 50$ and 105.6 at $T = 100$, more than $n$, and like T-ENET it ends at an
FDR of 90.5%. The cap still costs it steps, because its path cycles through drops and re-entries once the active set
is full. It needs 56.2 steps to reach $T = 20$, close to the 48 to 56 of the other solvers, but 169.9 to reach
$T = 50$ and 508.6 to reach $T = 100$, against 110.4 and 207.8 for T-ENET. On average it stays well below its
step limit of $8 \cdot 99 = 792$.

### Steps and run time

```text
Average number of steps
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     9.8    13.7    20.5    29.9    49.7    98.8    99.0
T-LASSO                    9.8    13.9    21.4    31.0    53.4   154.0   155.6
T-Stepwise                12.4    13.9    20.3    28.6    47.8    98.2    99.0
T-ENET (lambda2 0.5)       9.0    12.8    20.4    30.5    49.6   110.4   207.8
T-Stagewise                9.6    13.6    20.6    31.2    56.2   169.9   508.6
T-OMP                     12.4    13.9    20.3    28.6    47.8    98.2    99.0
T-GP                      13.4    15.1    21.1    31.1    52.6    99.5   100.2
T-ACGP                    12.8    14.8    20.6    29.4    50.5    98.4    99.7
T-MP                      15.7    19.0    25.2    37.1    56.4   111.0   111.8
T-NCGMP                   15.7    19.0    25.2    37.1    56.4   111.0   111.8
T-OLS                     12.2    13.8    19.9    29.3    49.4    97.7    99.0
T-AFS (rho 0.1)           10.0    14.2    20.7    30.1    49.5    98.8    99.0
T-AFS (rho 0.3)           11.6    13.7    20.0    29.3    49.4    98.7    99.0
T-AFS (rho 0.5)           11.6    13.5    19.6    29.5    48.4    97.7    99.0
T-AFS (rho 1)             12.4    13.9    20.3    28.6    47.8    98.2    99.0

Average time from construction to T (ms, cumulative)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    1.08    1.43    1.60    1.80    2.21    3.34    3.39
T-LASSO                   0.75    0.86    1.02    1.22    1.68    4.20    4.29
T-Stepwise                0.74    0.81    0.94    1.10    1.43    2.46    2.52
T-ENET (lambda2 0.5)      0.83    0.97    1.20    1.51    2.07    4.11    8.88
T-Stagewise               1.27    1.38    1.56    1.79    2.36    5.37   16.60
T-OMP                     0.80    0.87    1.01    1.18    1.53    2.69    2.76
T-GP                      0.78    0.84    0.97    1.14    1.49    2.27    2.33
T-ACGP                    0.77    0.85    0.97    1.14    1.49    2.39    2.46
T-MP                      0.79    0.88    1.00    1.19    1.48    2.28    2.34
T-NCGMP                   6.04    6.12    6.24    6.42    6.69    7.36    7.43
T-OLS                     0.97    1.05    1.24    1.50    2.07    3.64    3.74
T-AFS (rho 0.1)           0.72    0.82    0.95    1.19    1.54    2.61    2.73
T-AFS (rho 0.3)           0.49    0.56    0.69    0.86    1.22    2.29    2.34
T-AFS (rho 0.5)           0.49    0.56    0.69    0.87    1.21    2.27    2.35
T-AFS (rho 1)             5.93    6.00    6.13    6.29    6.63    7.72    7.79
```

The steps match the C++ run within a few steps, at most 7.6 apart. T-LASSO needs 154.0 steps at $T = 50$ against
98.8 for T-LARS, as its capped paths drop and re-enter variables, and T-Stagewise needs 169.9 steps there and 508.6 at
$T = 100$, against 170.6 and 509.2 in C++.

Up to $T = 20$, where every path still reaches its $T$, a whole warm-started path takes 1.2 to 2.4 ms for every
solver but T-NCGMP and T-AFS at $\rho = 1$, and T-OMP needs 1.53 ms, against 0.75 to 1.41 ms and 0.81 ms in C++. The
R times lie above the C++ ones by a nearly constant amount that is already there at $T = 1$. Up to $T = 20$ it comes to
0.3 to 0.8 ms for most solvers and to 0.8 to 1.3 ms for T-LARS and T-Stagewise, so it sits in the construction and the
R calls around the path rather than in the steps. T-NCGMP and T-AFS at $\rho = 1$ carry about 5.1 ms more than T-MP
and T-OMP, whose paths they share, from $T = 1$ on. Their steps do not explain this offset. With 25 runs a single slow
construction can produce it, and the tables carry no per-run times to tell. The steps themselves cost somewhat more
than in C++. From $T = 1$ to $T = 20$ the R paths take 6% to 44% longer than the C++ ones, and T-LARS needs 0.029 ms
per step on that stretch against 0.020 ms in C++. The offset weighs most on the short paths, so R needs 2.9 to 7.2
times the C++ time at $T = 1$ and 1.5 to 2.2 times at $T = 20$, leaving out T-NCGMP and T-AFS at $\rho = 1$.

The order of the other solvers stays close to the C++ one, where T-ENET and T-OLS need the most time to $T = 20$. In
R, T-Stagewise (2.36 ms) and T-LARS (2.21 ms) move ahead of them (2.07 ms each) by their larger offset. T-Stagewise
rises to 5.37 ms at $T = 50$ and 16.6 ms at $T = 100$, where its path cycles through drops and re-entries at the cap,
against 4.31 and 16.4 ms in C++ and 3.86 and 13.9 ms in Python. Summed over the 15 solvers, the paths to $T = 100$ take
72.0 ms per run in R against 52.1 ms in C++ and 47.3 ms in Python. Without the extra of T-NCGMP and T-AFS at
$\rho = 1$ the R sum is 61.8 ms, so the solvers cost in R about 19% more than in C++, and the extra wall time of R lies
in the parts that the tables do not time, such as drawing the data, the refits and the start of the workers. The
times at $T = 50$ and 100 describe the saturated regime rather than the solvers. They are measured inside the parallel
workers and serve for comparison only.

### Least-squares refit on the selected variables

After each $T$, the demo drops the dummies from the selection, fits least squares with an intercept on the selected
original variables of the unscaled data, and scores the fit on a fresh test set of 1,000 rows. `min_norm_lstsq()`
solves the fit through `svd()` with the singular-value cutoff of `np.linalg.lstsq`, so it returns the minimum-norm
solution. The refit on the true support is the reference, with a prediction root-mean-square error (RMSE) of 1.08
against the noise level $\sigma \approx 1$ and a coefficient error of 0.35.

```text
Prediction RMSE of the least-squares refit on the selected variables (test set)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    4.41    2.47    1.30    1.27    1.39    1.58    1.58
T-LASSO                   4.41    2.48    1.19    1.27    1.40    1.57    1.57
T-Stepwise                1.15    1.17    1.25    1.29    1.35    1.51    1.51
T-ENET (lambda2 0.5)      5.45    4.04    2.55    1.62    1.51    1.76    7.18
T-Stagewise               4.41    2.47    1.18    1.27    1.40    1.62    5.23
T-OMP                     1.15    1.17    1.25    1.29    1.35    1.51    1.51
T-GP                      1.12    1.15    1.22    1.30    1.37    1.51    1.51
T-ACGP                    1.13    1.17    1.23    1.29    1.35    1.48    1.49
T-MP                      1.37    1.13    1.20    1.29    1.38    1.58    1.59
T-NCGMP                   1.37    1.13    1.20    1.29    1.38    1.58    1.59
T-OLS                     1.14    1.17    1.23    1.31    1.38    1.56    1.56
T-AFS (rho 0.1)           3.88    1.57    1.17    1.26    1.40    1.55    1.55
T-AFS (rho 0.3)           1.31    1.13    1.23    1.30    1.38    1.53    1.54
T-AFS (rho 0.5)           1.34    1.13    1.22    1.29    1.35    1.51    1.52
T-AFS (rho 1)             1.15    1.17    1.25    1.29    1.35    1.51    1.51

Coefficient error of the refit, ||beta_hat - beta||_2
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    4.05    2.00    0.72    0.73    0.93    1.19    1.19
T-LASSO                   4.05    2.01    0.59    0.74    0.94    1.19    1.19
T-Stepwise                0.49    0.54    0.70    0.78    0.88    1.10    1.11
T-ENET (lambda2 0.5)      5.20    3.73    2.13    1.08    1.01    1.39    7.05
T-Stagewise               4.04    2.00    0.57    0.73    0.94    1.25    5.06
T-OMP                     0.49    0.54    0.70    0.78    0.88    1.10    1.11
T-GP                      0.46    0.51    0.66    0.80    0.91    1.09    1.10
T-ACGP                    0.46    0.54    0.68    0.78    0.88    1.07    1.09
T-MP                      0.71    0.47    0.61    0.78    0.92    1.20    1.20
T-NCGMP                   0.71    0.47    0.61    0.78    0.92    1.20    1.20
T-OLS                     0.48    0.54    0.68    0.80    0.91    1.17    1.17
T-AFS (rho 0.1)           3.48    0.97    0.55    0.72    0.93    1.15    1.15
T-AFS (rho 0.3)           0.65    0.47    0.66    0.79    0.91    1.13    1.14
T-AFS (rho 0.5)           0.69    0.46    0.64    0.77    0.87    1.10    1.11
T-AFS (rho 1)             0.49    0.54    0.70    0.78    0.88    1.10    1.11

Least-squares refit on the true support: prediction RMSE 1.08, coefficient error 0.35

Failed solver runs: 0
Wall time: 1.1 s
```

Every solver has a sweet spot at a small $T$. The least-squares refit solvers reach a prediction RMSE of 1.13 to 1.17
already at $T = 2$, where they have found all true variables with few false ones. T-LARS, T-LASSO and T-Stagewise
miss about a quarter of the true variables at $T = 1$ (RMSE 4.41). T-LASSO and T-Stagewise are best at $T = 5$ (1.19
and 1.18), T-LARS at $T = 10$ (1.27), and T-ENET only at $T = 20$ (1.51). T-GP reaches the smallest prediction error
of all, 1.125 at $T = 1$ in `fdr_tpr_vs_T_mc25.csv`, just ahead of T-ACGP at $T = 1$ and T-AFS at $\rho = 0.5$ at
$T = 2$ (1.126 each). T-ACGP has the smallest coefficient error, 0.456 at $T = 1$, just below the 0.461 of T-GP and of
T-AFS at $\rho = 0.5$. Beyond the sweet spot
the errors grow slowly, because every further null variable in the refit adds estimation noise, to about 1.5 at the
cap. The refit does not blow up there, because the dummies are dropped and about 54 variables remain for 100 rows.

Only T-Stagewise and T-ENET, whose selections grow past $n$ at $T = 100$, end with a minimum-norm refit that
interpolates the training data. T-ENET reaches a prediction RMSE of 7.18 at $T = 100$, close to the 7.34 of the
Python run and above the 5.83 of the C++ run. T-Stagewise reaches 5.23 there, close to the 5.35 of Python. The C++ run
ends it at 4.29 with a standard error of 0.24 against 0.57 in R, so that gap of 0.9 amounts to 1.5 combined standard
errors. At $T = 50$, with about 58 selected variables, T-Stagewise refits to 1.60 to 1.62 in all three runs.

---

## Figures

The first figure shows FDR (top row) and TPR (bottom row) against $T$, one column per library family. Solvers with
equal or nearly equal results overlap within a panel. T-LARS lies nearly under T-LASSO, and T-MP under T-NCGMP.
T-Stagewise lies on T-LARS in TPR, and its FDR follows T-LARS up to $T = 20$ and T-ENET at $T = 50$ and 100.

![FDR and TPR vs. T for all T-solvers](simulation_results/plots/fdr_tpr_vs_T_mc25_fdr_tpr_vs_T.png)

The second figure shows TPR against FDR along the $T$ grid. The least-squares refit solvers start near the top left
corner, with a TPR of 98% to 100% at an FDR of 5% to 11%, while T-LARS, T-LASSO, T-Stagewise, T-ENET and T-AFS at
$\rho = 0.1$ need a larger $T$ and a higher FDR for the same TPR.

![TPR vs. FDR along the T grid for all T-solvers](simulation_results/plots/fdr_tpr_vs_T_mc25_tpr_vs_fdr.png)

The third figure shows the remaining tables against $T$ on log axes. The dashed line in the top row is the expected
selection $10 + 0.96\,T$ derived above. The OMP family and T-AFS for $\rho \ge 0.3$ follow it until the active-set cap
stops their paths after $T = 20$. T-ENET, which has no cap at $n - 1$, and T-Stagewise, whose frozen coefficients
carry its selection past the cap, stay on it up to $T = 100$ with about 106 variables. T-LARS, T-LASSO, T-ENET,
T-Stagewise and T-AFS at $\rho = 0.1$ start below the line because they find fewer true variables at $T = 1$. The
middle row shows T-Stagewise climbing to 508.6 steps at $T = 100$, below the dotted step limit of 792, and T-LASSO
climbing at saturation. The bottom row shows the rise of T-Stagewise, T-LASSO and T-ENET at saturation, with
T-Stagewise the slowest solver at $T = 100$. T-NCGMP and T-AFS at $\rho = 1$ run above all other solvers up to
$T = 50$ by their extra 5 ms, and T-LARS and T-Stagewise start above the other solvers of their family by their larger
offset.

![Selected variables, steps and time vs. T](simulation_results/plots/fdr_tpr_vs_T_mc25_path_stats.png)

The fourth figure shows both errors of the refit against $T$ on log axes, with the refit on the true support as the
dashed reference. The U shape of every solver marks its sweet spot, and the jumps of T-Stagewise and T-ENET at
$T = 100$ mark their selections past $n$.

![Least-squares refit errors vs. T](simulation_results/plots/fdr_tpr_vs_T_mc25_refit_errors.png)

---

## Technical notes

- `run_parallel()` starts the workers with `parallel::makePSOCKcluster()`. Each worker is a fresh R process that loads
  TRexSelector, receives the globals of the demo script through `parallel::clusterExport()` and calls
  `trex_set_num_threads(1L)`, while the Python workers keep the library's default of one thread.
  `parallel::parLapplyLB()` then hands the runs to the free workers one at a time. A forked worker of
  `parallel::mclapply()` would run only on macOS and Linux, and it would not keep a thread setting made before the
  fork, because the OpenMP runtime resets the thread count in a forked child.
- The loop of the vignette passes the loop index `t` instead of `T_vec[t]` to `tlars()`. The published curves are
  therefore the results for $T = 1, \dots, 7$, drawn at the positions 1, 2, 5, 10, 20, 50 and 100. This demo runs the
  intended grid.
- Every solver gets the seed of its run for its tie-break engine through `set_tie_seed()`, which resolves exact ties
  such as several dummies entering at once. The library default seeds that engine from `std::random_device`, which
  lets single runs differ between repetitions.
- The support is drawn once with `set.seed(12345)` and printed 1-based, as all indices of the R demos are. The C++ demo
  draws it with `std::sample` and `std::mt19937` and the Python demo with `np.random.default_rng()` from the same seed,
  so the three supports differ, and in the vignette it comes from an unseeded `sample()`.
- The active set is not the selection for every solver. T-Stagewise keeps frozen variables with their coefficients
  outside it, so `selected_predictors()` of [`ts_perf_utils.R`](../../ts_perf_utils.R) selects by nonzero coefficient,
  as the T-Rex selector does. For the same reason, `included_dummies()` lets a run reach $T$ when $T$ dummies carry a
  nonzero coefficient, the count at which the library stops the path.
- T-Stepwise and T-AFS at $\rho = 1$ give the same tables as T-OMP apart from the times, and T-NCGMP in its
  line-search variant the same as T-MP, as the shared paths of the
  [C++ T-solver README](../../../../cpp/tsolvers/README.md) state.
- The timed window runs from the construction of the solver to each $T$ and includes the R calls that read the
  selection in between. `Sys.time()` resolves it to about a microsecond, while `proc.time()` resolves only a
  millisecond. The refits run after the path, so they stay out of the solver times.
- R's Mersenne-Twister draws the data, so the tables differ from the C++ and Python runs of the same setup, while the
  settings, the seeds and the console format are the same.
