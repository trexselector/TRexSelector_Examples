# Demo: FDR and TPR of the T-Solvers vs. T

## Purpose

This demo compares the terminated solution paths of all demo T-solvers by their false discovery rate (FDR) and true
positive rate (TPR) as the number $T$ of included dummies grows. It repeats the simulation study of the R tlars
vignette, runs it for every solver on the same data, and warm-starts each solver along the $T$ grid instead of
fitting every $T$ from scratch. A least-squares refit on the selected variables then shows which $T$ gives the best
estimate.

---

## Setup

- $n = 100$ observations and $p = 300$ variables with independent standard normal entries,
- ten true coefficients equal to 3 on a fixed random support, noise standard deviation about 1 (`snr = 90`),
- $L = p = 300$ standard normal dummies, drawn fresh in every run,
- $T \in \lbrace 1, 2, 5, 10, 20, 50, 100 \rbrace$ and 500 Monte Carlo runs,
- a fresh test set of 1,000 rows per run for the refit.

Each run centers and scales $\mathbf{X}$ and $\mathbf{D}$ and centers $\mathbf{y}$ once, and hands them to all 15 solver
configurations as readers. These are the 12 solvers of the solver demos with their demo settings (T-ENET with
$\lambda_2 = 0.5$, T-NCGMP in its line-search variant) and T-AFS for $\rho \in \lbrace 0.1, 0.3, 0.5, 1 \rbrace$. The
readers are marked `precentered`. The centered design has rank $n - 1$, so the active sets stop at $n - 1 = 99$
variables, as with a fitted intercept (T-ENET with $\lambda_2 > 0$ runs without this cap).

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

From the repository root, after `cmake --preset release && cmake --build --preset release-build` in `cpp/`:

```bash
cpp/build/release/bin/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/demo_ts_perf_01_fdr_tpr_vs_T         # 500 runs, 6 threads
cpp/build/release/bin/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/demo_ts_perf_01_fdr_tpr_vs_T 20 8    # 20 runs, 8 threads
cpp/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/generate_plots.sh                                       # figures
```

- The two optional arguments are the number of runs and of threads. The runs are spread over the threads, and each
  solver runs single-threaded inside its run.
- The 25 runs of the recorded run took 0.3 s on an Apple Silicon machine with 6 threads.
- The result files carry the number of runs in their name (`fdr_tpr_vs_T_mc500.csv` and `.txt` for the full setting,
  `fdr_tpr_vs_T_mc25.*` for the recorded run), so a short test run does not overwrite the full one.
  `generate_plots.sh` draws the newest of these files, or the result file given as its first argument.
- The data are drawn with `std::mt19937` and `std::normal_distribution`, and run $k$ uses the seed $1{,}000 + k$, so the
  results do not depend on the number of threads. Another standard library, such as libstdc++ on Linux, may draw
  different data.

The output below is a reduced run with 25 runs on 6 threads on library commit f4424a5f (C++ 1.1.0, R 2.1.0,
Python 1.1.0), while the full setting of the demo is 500 runs.

---

## Console walk-through

### FDR and TPR

```text
n = 100, p = 300, L = p = 300, true coefficients: 10 x 3, SNR = 90
True support: 34 48 63 67 76 128 138 162 191 278
T grid: 1 2 5 10 20 50 100
15 solvers, 25 runs on 6 threads

FDR (%)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     7.2    12.9    29.2    47.6    64.6    80.9    81.1
T-LASSO                    7.0    12.3    29.0    46.8    64.3    80.6    81.1
T-Stepwise                 3.5    10.6    28.9    45.5    65.6    81.8    81.8
T-ENET (lambda2 0.5)       8.1    15.0    31.1    48.0    64.0    83.0    90.5
T-Stagewise                7.4    13.1    30.4    47.0    64.4    82.3    90.5
T-OMP                      3.5    10.6    28.9    45.5    65.6    81.8    81.8
T-GP                       8.4    11.8    25.4    44.7    63.7    81.4    81.4
T-ACGP                     5.5    11.1    25.5    45.0    65.2    81.5    81.5
T-MP                       6.8    15.7    32.0    49.9    66.5    81.2    81.3
T-NCGMP                    6.8    15.7    32.0    49.9    66.5    81.2    81.3
T-OLS                      7.1    12.4    29.2    49.1    65.4    81.5    81.5
T-AFS (rho 0.1)            7.7    14.4    34.2    48.6    66.1    81.9    81.9
T-AFS (rho 0.3)            7.0    14.6    32.2    49.2    66.1    81.3    81.5
T-AFS (rho 0.5)            6.2    10.5    28.5    48.9    67.6    81.3    81.4
T-AFS (rho 1)              3.5    10.6    28.9    45.5    65.6    81.8    81.8

TPR (%)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    80.8    93.2   100.0   100.0   100.0   100.0   100.0
T-LASSO                   80.8    93.2   100.0   100.0   100.0   100.0   100.0
T-Stepwise                97.2   100.0   100.0   100.0   100.0   100.0   100.0
T-ENET (lambda2 0.5)      67.2    82.4    95.6    98.8   100.0   100.0   100.0
T-Stagewise               80.8    93.2   100.0   100.0   100.0   100.0   100.0
T-OMP                     97.2   100.0   100.0   100.0   100.0   100.0   100.0
T-GP                      97.2   100.0   100.0   100.0   100.0   100.0   100.0
T-ACGP                    97.2   100.0   100.0   100.0   100.0   100.0   100.0
T-MP                     100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-NCGMP                  100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-OLS                     96.8   100.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 0.1)           82.8    95.6   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 0.3)           94.8   100.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 0.5)           97.2   100.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 1)             97.2   100.0   100.0   100.0   100.0   100.0   100.0
```

At $T = 1$ every solver keeps the FDR between 3.5% and 8.4%, and the TPR separates the families. The solvers that
refit by least squares after each entry (T-Stepwise, the orthogonal matching pursuit (OMP) family, T-OLS and T-AFS for
$\rho \ge 0.3$) find 94.8% to 100% of the true variables. T-LARS, T-LASSO and T-Stagewise find 80.8%, T-ENET 67.2%,
and T-AFS at $\rho = 0.1$ sits close to its least-angle regression (LARS) end at 82.8%.

As $T$ grows, the FDR rises alike for all solvers, on average to about 30% at $T = 5$ (25.4% to 34.2% across the
solvers, the scatter of 25 runs), 47% at $T = 10$ and 65% at $T = 20$. This follows from the exchangeability of null
variables and dummies. The 290 null variables and the 300 dummies are independent standard normal columns that carry
no information about $\mathbf{y}$, so a solver cannot tell them apart, and every order in which they enter the path
is equally likely. When the $T$-th dummy enters, the number $V_T$ of null variables that entered before it follows a
negative hypergeometric distribution with mean

```math
\mathbb{E}[V_T] = \frac{p - s}{L + 1}\,T = \frac{290}{301}\,T \approx 0.96\,T.
```

With $s = 10$ true variables that are nearly always found, a path holds about $10 + 0.96\,T$ variables, which matches
the tables. At $T = 20$, for example, the OMP paths hold 30.0 variables, 20.0 of them null against the expected 19.3.
This is the idea behind the T-Rex selector. The included dummies count the null variables that entered, so they
estimate the false discoveries of a path. The TPR reaches 100% by $T = 5$ for every solver but T-ENET (95.6%). A
single terminated path therefore trades FDR against TPR through $T$, and the T-Rex selector aims to control the FDR by
averaging many such paths with a calibrated $T$ and $L$.

### Paths that end early

```text
Runs that reached T dummies (%)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     100     100     100     100     100      28       0
T-LASSO                    100     100     100     100     100      28       0
T-Stepwise                 100     100     100     100     100       4       0
T-ENET (lambda2 0.5)       100     100     100     100     100     100     100
T-Stagewise                100     100     100     100     100     100     100
T-OMP                      100     100     100     100     100       4       0
T-GP                       100     100     100     100     100      16       0
T-ACGP                     100     100     100     100     100      12       0
T-MP                       100     100     100     100     100      16       0
T-NCGMP                    100     100     100     100     100      16       0
T-OLS                      100     100     100     100     100       4       0
T-AFS (rho 0.1)            100     100     100     100     100       8       0
T-AFS (rho 0.3)            100     100     100     100     100       8       0
T-AFS (rho 0.5)            100     100     100     100     100      12       0
T-AFS (rho 1)              100     100     100     100     100       4       0

Average number of selected variables
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     8.9    10.9    14.6    19.9    29.1    52.8    53.2
T-LASSO                    8.9    10.8    14.6    19.5    29.2    52.5    53.4
T-Stepwise                10.1    11.4    14.5    19.0    30.0    55.2    55.2
T-ENET (lambda2 0.5)       7.6    10.0    14.4    20.0    28.9    60.2   107.0
T-Stagewise                9.0    11.0    15.0    19.7    29.3    58.7   106.8
T-OMP                     10.1    11.4    14.5    19.0    30.0    55.2    55.2
T-GP                      10.8    11.6    13.9    18.7    28.4    54.0    54.2
T-ACGP                    10.4    11.4    13.8    18.6    29.6    54.3    54.4
T-MP                      10.8    12.3    15.6    20.6    30.8    53.6    53.8
T-NCGMP                   10.8    12.3    15.6    20.6    30.8    53.6    53.8
T-OLS                     10.4    11.8    14.6    20.5    30.2    54.4    54.4
T-AFS (rho 0.1)            9.2    11.4    15.8    20.3    30.5    55.4    55.5
T-AFS (rho 0.3)           10.3    11.9    15.2    20.4    30.1    54.0    54.4
T-AFS (rho 0.5)           10.4    11.4    14.6    20.4    31.9    53.9    54.2
T-AFS (rho 1)             10.1    11.4    14.5    19.0    30.0    55.2    55.2
```

The readers are precentered, so the active set of most solvers is capped at the rank $n - 1 = 99$ of the centered
design, dummies included. At $T = 50$ only 4% to 28% of the runs reach 50 dummies before the cap, and no run
reaches 100. The paths then end with about 54 original variables and 45 dummies, and the FDR stays at 81% to 82%. The
open markers in the figures show these $T$ values. T-NCGMP stops by the rules of T-MP and ends exactly like it.

Two solvers go further. T-ENET reaches 100 dummies in every run, because an elastic-net path with $\lambda_2 > 0$ may
hold more than $n$ variables, as in the algorithm of Zou and Hastie (2005). It ends at an FDR of 90.5% with about 107
selected variables. T-Stagewise freezes the variables it drops from the active set, and a frozen variable keeps its
coefficient, so its support grows past the cap while its active set stays at the cap. The dummies of the support count
toward $T$, so T-Stagewise reaches 50 and 100 dummies in every run. Its selection matches the expected
$10 + 0.96\,T$ with 58.7 variables at $T = 50$ and 106.8 at $T = 100$, more than $n$, and like T-ENET it ends at an
FDR of 90.5%. The cap still costs it steps, because its path cycles through drops and re-entries once the active set
is full. It needs 54.9 steps to reach $T = 20$, close to the 49 to 58 of the other solvers, but 170.6 to reach
$T = 50$ and 509.2 to reach $T = 100$, against 110.2 and 207.2 for T-ENET. On average it stays well below its
step limit of $8 \cdot 99 = 792$.

### Steps and run time

```text
Average number of steps
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     9.9    12.9    19.6    29.9    49.1    98.2    99.0
T-LASSO                   10.0    13.0    20.3    30.6    52.0   146.4   153.8
T-Stepwise                11.1    13.4    19.5    29.0    50.0    99.0    99.0
T-ENET (lambda2 0.5)       8.6    12.0    19.4    30.0    48.9   110.2   207.2
T-Stagewise               10.0    13.0    20.3    30.9    54.9   170.6   509.2
T-OMP                     11.1    13.4    19.5    29.0    50.0    99.0    99.0
T-GP                      13.0    14.8    20.2    30.0    49.7    99.8   100.3
T-ACGP                    12.0    14.1    19.4    29.3    50.2    99.4    99.6
T-MP                      16.7    19.6    26.4    36.7    57.5   111.7   112.1
T-NCGMP                   16.7    19.6    26.4    36.7    57.5   111.7   112.1
T-OLS                     11.4    13.8    19.6    30.5    50.2    99.0    99.0
T-AFS (rho 0.1)           10.2    13.4    20.8    30.3    50.5    98.8    99.0
T-AFS (rho 0.3)           11.3    13.9    20.2    30.4    50.1    98.4    99.0
T-AFS (rho 0.5)           11.4    13.4    19.6    30.4    51.9    98.6    99.0
T-AFS (rho 1)             11.1    13.4    19.5    29.0    50.0    99.0    99.0

Average time from construction to T (ms, cumulative)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    0.28    0.35    0.48    0.67    1.07    2.34    2.39
T-LASSO                   0.19    0.25    0.38    0.58    1.03    3.58    3.85
T-Stepwise                0.18    0.22    0.31    0.46    0.83    1.93    1.94
T-ENET (lambda2 0.5)      0.25    0.35    0.55    0.85    1.41    3.61    8.60
T-Stagewise               0.18    0.23    0.36    0.56    1.08    4.31   16.40
T-OMP                     0.17    0.20    0.29    0.44    0.81    1.96    1.97
T-GP                      0.19    0.22    0.30    0.44    0.75    1.61    1.63
T-ACGP                    0.18    0.21    0.29    0.44    0.79    1.72    1.74
T-MP                      0.24    0.28    0.37    0.51    0.82    1.65    1.67
T-NCGMP                   0.23    0.27    0.35    0.49    0.75    1.42    1.45
T-OLS                     0.29    0.34    0.48    0.74    1.27    2.90    2.91
T-AFS (rho 0.1)           0.15    0.20    0.31    0.45    0.80    1.88    1.90
T-AFS (rho 0.3)           0.17    0.20    0.29    0.45    0.78    1.86    1.89
T-AFS (rho 0.5)           0.17    0.20    0.29    0.45    0.81    1.85    1.88
T-AFS (rho 1)             0.16    0.19    0.28    0.42    0.76    1.82    1.84
```

Up to $T = 20$, where every path still reaches its $T$, a whole warm-started path takes 0.7 to 1.4 ms for every
solver, and T-OMP needs about 0.8 ms. T-OLS belongs to this group, because the library scores its candidates in one
pass per step, and needs about 1.3 ms to $T = 20$ and 2.9 ms to $T = 100$. T-Stagewise needs about 1.1 ms to $T = 20$,
and its time grows to 4.3 ms at $T = 50$ and 16.4 ms at $T = 100$, the most of all solvers, while its path cycles
through drops and re-entries at the cap for 170.6 and 509.2 steps on average. T-LASSO shows the same effect more
mildly, with 146 steps at $T = 50$ against 98 for T-LARS. The times at $T = 50$ and 100 therefore describe the
saturated regime rather than the solvers. They are measured inside the parallel loop and serve for comparison only.

The OMP family shows how the cost of a step depends on the length of the path. Up to $T = 10$ T-OMP is as fast as
gradient pursuit (T-GP) and approximate conjugate gradient pursuit (T-ACGP) or faster (0.17 against 0.18 to 0.19 ms
at $T = 1$), the three meet at $T = 10$ (0.44 ms), and on the long paths to $T = 50$ and 100, about 99 steps, T-GP
needs 1.61 ms and T-ACGP 1.72 ms against 1.96 ms for T-OMP. The correlation scan over all $p + L = 600$ columns costs
every solver the same, while the incremental Cholesky update of T-OMP grows with the number $k$ of active columns. The
gradient pursuits save that update and pay with about one extra step, so they gain only once $k$ grows large. That
is the regime in which Blumensath and Davies (2008) introduced them as faster alternatives to OMP, the full solution
path, while T-Rex stops its paths early. Matching pursuit, which skips the refit altogether, is cheaper still on the
long paths (T-MP 1.65 ms and T-NCGMP 1.42 ms at $T = 50$).

### Least-squares refit on the selected variables

After each $T$, the demo drops the dummies from the selection, fits least squares with an intercept on the selected
original variables of the unscaled data, and scores the fit on a fresh test set of 1,000 rows. The refit on the true
support is the reference, with a prediction root mean squared error (RMSE) of 1.06 against the noise level
$\sigma \approx 1$ and a coefficient error of 0.32.

```text
Prediction RMSE of the least-squares refit on the selected variables (test set)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    3.60    2.16    1.16    1.25    1.35    1.51    1.51
T-LASSO                   3.60    2.16    1.16    1.25    1.35    1.53    1.53
T-Stepwise                1.35    1.11    1.18    1.25    1.34    1.49    1.49
T-ENET (lambda2 0.5)      5.37    3.81    2.07    1.44    1.23    1.69    5.83
T-Stagewise               3.60    2.16    1.16    1.25    1.35    1.61    4.29
T-OMP                     1.35    1.11    1.18    1.25    1.34    1.49    1.49
T-GP                      1.38    1.12    1.18    1.24    1.32    1.50    1.50
T-ACGP                    1.36    1.11    1.17    1.23    1.31    1.49    1.49
T-MP                      1.11    1.15    1.24    1.32    1.40    1.53    1.53
T-NCGMP                   1.11    1.15    1.24    1.32    1.40    1.53    1.53
T-OLS                     1.42    1.11    1.19    1.26    1.33    1.50    1.50
T-AFS (rho 0.1)           3.52    1.77    1.14    1.24    1.38    1.52    1.53
T-AFS (rho 0.3)           1.62    1.11    1.21    1.28    1.34    1.49    1.50
T-AFS (rho 0.5)           1.40    1.11    1.19    1.28    1.35    1.49    1.49
T-AFS (rho 1)             1.35    1.11    1.18    1.25    1.34    1.49    1.49

Coefficient error of the refit, ||beta_hat - beta||_2
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    3.21    1.65    0.56    0.73    0.88    1.12    1.12
T-LASSO                   3.21    1.65    0.56    0.72    0.88    1.14    1.14
T-Stepwise                0.68    0.45    0.61    0.73    0.88    1.10    1.10
T-ENET (lambda2 0.5)      5.15    3.51    1.58    0.87    0.69    1.33    5.73
T-Stagewise               3.22    1.65    0.56    0.72    0.88    1.25    4.13
T-OMP                     0.68    0.45    0.61    0.73    0.88    1.10    1.10
T-GP                      0.75    0.48    0.61    0.72    0.84    1.10    1.10
T-ACGP                    0.71    0.46    0.58    0.71    0.83    1.11    1.11
T-MP                      0.43    0.53    0.69    0.83    0.95    1.14    1.15
T-NCGMP                   0.43    0.53    0.69    0.83    0.95    1.14    1.15
T-OLS                     0.75    0.46    0.63    0.76    0.86    1.11    1.11
T-AFS (rho 0.1)           3.15    1.17    0.52    0.71    0.92    1.14    1.14
T-AFS (rho 0.3)           0.96    0.45    0.65    0.79    0.88    1.10    1.10
T-AFS (rho 0.5)           0.73    0.44    0.62    0.78    0.90    1.09    1.09
T-AFS (rho 1)             0.68    0.45    0.61    0.73    0.88    1.10    1.10

Least-squares refit on the true support: prediction RMSE 1.06, coefficient error 0.32

Failed solver runs: 0
Wall time: 0.3 s
```

Every solver has a sweet spot at a small $T$. The least-squares refit solvers reach a prediction RMSE of about 1.1
already at $T = 2$, where they have found all true variables with few false ones. T-MP and T-NCGMP find all of them
already at $T = 1$ and reach the smallest errors of the run there, a prediction RMSE of 1.11 and a coefficient error of
0.43. T-LARS, T-LASSO and T-Stagewise miss a fifth of the true variables at $T = 1$ (RMSE 3.60) and are best at
$T = 5$ (1.16), T-AFS at $\rho = 0.1$ is best at the same point (1.14), and T-ENET only at $T = 20$ (1.23). Beyond the
sweet spot the errors grow slowly, because every further null variable in the refit adds estimation noise, to about
1.5 at the cap. The refit does not blow up there, because the dummies are dropped and about 54 variables remain for
100 rows. Only T-Stagewise and T-ENET, whose selections grow past $n$ at $T = 100$, end with a minimum-norm refit that
interpolates the training data, with a prediction RMSE of 4.3 and 5.8. Both means rest on a wide spread between runs,
with standard errors of 0.24 and 0.49.

---

## Figures

The first figure shows FDR (top row) and TPR (bottom row) against $T$, one column per library family. Solvers with
identical results overlap within a panel. T-MP lies under T-NCGMP, T-LARS nearly under T-LASSO, and T-Stepwise under
T-OMP. T-Stagewise lies on T-LARS in TPR, and its FDR follows T-LARS up to $T = 20$ and T-ENET at $T = 50$ and 100.

![FDR and TPR vs. T for all T-solvers](simulation_results/plots/fdr_tpr_vs_T_mc25_fdr_tpr_vs_T.png)

The second figure shows TPR against FDR along the $T$ grid. The least-squares refit solvers start near the top left
corner, with a TPR of 94.8% to 100% at an FDR of 3.5% to 8.4%, while T-LARS, T-LASSO, T-Stagewise and T-ENET need a
larger $T$ and a higher FDR for the same TPR.

![TPR vs. FDR along the T grid for all T-solvers](simulation_results/plots/fdr_tpr_vs_T_mc25_tpr_vs_fdr.png)

The third figure shows the remaining tables against $T$ on log axes. The dashed line in the top row is the expected
selection $10 + 0.96\,T$ derived above. The OMP family and T-AFS follow it until the active-set cap stops their paths
after $T = 20$. T-ENET, which has no cap at $n - 1$, and T-Stagewise, whose frozen coefficients carry its selection
past the cap, stay on it up to $T = 100$ with about 107 variables. The LARS-based solvers start below the line because
they find fewer true variables at $T = 1$. The middle row shows T-Stagewise climbing to 509.2 steps at $T = 100$, below
the dotted step limit of 792, and T-LASSO climbing at saturation. The bottom row shows the rise of T-Stagewise, T-LASSO
and T-ENET at saturation, with T-Stagewise the slowest solver at $T = 50$ and 100, while the other solvers, T-OLS
included, stay within a factor of about two of each other.

![Selected variables, steps and time vs. T](simulation_results/plots/fdr_tpr_vs_T_mc25_path_stats.png)

The fourth figure shows both errors of the refit against $T$ on log axes, with the refit on the true support as the
dashed reference. The U shape of every solver marks its sweet spot, and the jumps of T-Stagewise and T-ENET at
$T = 100$ mark their selections past $n$.

![Least-squares refit errors vs. T](simulation_results/plots/fdr_tpr_vs_T_mc25_refit_errors.png)

---

## Technical notes

- The loop of the vignette passes the loop index `t` instead of `T_vec[t]` to `tlars()`. The published curves are
  therefore the results for $T = 1, \dots, 7$, drawn at the positions 1, 2, 5, 10, 20, 50 and 100. This demo runs the
  intended grid.
- Every solver gets the seed of its run for its tie-break engine, which resolves exact ties such as several dummies
  entering at once. The library default seeds that engine from `std::random_device`, which made single runs at $T = 50$
  differ between repetitions.
- The support is drawn once with the seed `12345` and printed 0-based. In the vignette it comes from an unseeded
  `sample()`.
- The active set is not the selection for every solver. T-Stagewise keeps frozen variables with their coefficients
  outside it, so this demo selects by nonzero coefficient, as the T-Rex selector does. For the same reason, a run
  reaches $T$ when $T$ dummies carry a nonzero coefficient, the count at which the library stops the path
  (`included_dummies()` of [`ts_perf_utils.hpp`](../../ts_perf_utils.hpp)).
- T-Stepwise gives the same tables as T-OMP, and T-NCGMP in its line-search variant the same as T-MP, as the full-path
  identities in the [T-solver README](../../README.md) state.
- Reference: T. Blumensath and M. E. Davies, *Gradient Pursuits*, IEEE Transactions on Signal Processing 56(6),
  2008, pp. 2370-2382.
