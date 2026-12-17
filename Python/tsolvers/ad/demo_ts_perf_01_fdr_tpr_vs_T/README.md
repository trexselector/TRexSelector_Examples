# Demo: FDR and TPR of the T-Solvers vs. T (Python)

## Purpose

This demo compares the terminated solution paths of all demo T-solvers by their false discovery rate (FDR) and true
positive rate (TPR) as the number $T$ of included dummies grows. It mirrors the
[C++ demo](../../../../cpp/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/README.md) with the same settings, seeds and console
format, while NumPy draws the data, so the numbers differ from the C++ run. Like the C++ demo, it repeats the
simulation study of the R tlars vignette, runs it for every solver on the same data, and warm-starts each solver along
the $T$ grid instead of fitting every $T$ from scratch. A least-squares refit on the selected variables then shows
which $T$ gives the best estimate.

---

## Setup

- $n = 100$ observations and $p = 300$ variables with independent standard normal entries,
- ten true coefficients equal to 3 on a fixed random support, noise standard deviation about 1 (`snr = 90`),
- $L = p = 300$ standard normal dummies, drawn fresh in every run,
- $T \in \lbrace 1, 2, 5, 10, 20, 50, 100 \rbrace$ and 500 Monte Carlo runs,
- a fresh test set of 1,000 rows per run for the refit.

The support is drawn once with `np.random.default_rng(12345)`, so it differs from the support of the C++ demo.
`gen_synthetic_data()` of [`ts_demo_utils.py`](../../ts_demo_utils.py) draws $\mathbf{X}$, $\mathbf{D}$ and the noise
with NumPy's permuted congruential generator (PCG64). It sets the noise standard deviation to the square root of the
signal variance over `snr`, with the Bessel-corrected sample variance for $n \le 100$ as in the C++ data generator, so
the signal variance of about $10 \cdot 3^2 = 90$ gives a noise level of about 1.

Each run centers and scales $\mathbf{X}$ and $\mathbf{D}$ in place with `LpNormScaler` and centers $\mathbf{y}$ once,
and hands them to all 15 solver configurations of [`ts_perf_solvers.py`](../../ts_perf_solvers.py) as readers. These are
the 12 solvers of the solver demos with their demo settings (T-ENET with $\lambda_2 = 0.5$, T-NCGMP in its line-search
variant) and T-AFS for $\rho \in \lbrace 0.1, 0.3, 0.5, 1 \rbrace$. The readers are marked `precentered=True`. The
centered design has rank $n - 1$, so the active sets stop at $n - 1 = 99$ variables, as with a fitted intercept (T-ENET
with $\lambda_2 > 0$ runs without this cap).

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

From the repository root, with the package installed in the repository's virtual environment:

```bash
.venv/bin/python Python/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/demo_ts_perf_01_fdr_tpr_vs_T.py         # 500 runs, 6 workers
.venv/bin/python Python/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/demo_ts_perf_01_fdr_tpr_vs_T.py 20 8    # 20 runs, 8 workers
Python/tsolvers/ad/demo_ts_perf_01_fdr_tpr_vs_T/generate_plots.sh                                         # figures
```

- The two optional arguments are the number of runs and of worker processes. A multiprocessing pool spreads the runs
  over the workers. The library runs single-threaded by default, so each solver runs single-threaded inside its run, in
  place of the Open Multi-Processing (OpenMP) threads of the C++ demo.
- The 25 runs of the recorded run took 0.5 s on an Apple Silicon machine with 6 workers, against 0.3 s for the C++
  run.
- The result files carry the number of runs in their name (`fdr_tpr_vs_T_mc500.csv` and `.txt` for the full setting,
  `fdr_tpr_vs_T_mc25.*` for the recorded run), so a short test run does not overwrite the full one.
- `generate_plots.sh` draws the figures with `Python/tsolvers/ts_plt_utils.py`, a byte-identical copy of the C++
  plotting module, into `simulation_results/plots/`.
- Run $k$ draws its data with the seed `1000 + k` and its test set with the seed `2000000 + k`, so the results do not
  depend on the number of workers.

The output below is a reduced run with 25 runs on 6 workers on library commit f4424a5f (C++ 1.1.0, R 2.1.0,
Python 1.1.0), while the full setting of the demo is 500 runs.

---

## Console walk-through

### FDR and TPR

```text
n = 100, p = 300, L = p = 300, true coefficients: 10 x 3, SNR = 90
True support: 60 66 93 117 190 201 203 231 236 295
T grid: 1 2 5 10 20 50 100
15 solvers, 25 runs on 6 worker processes (single-threaded solvers)

FDR (%)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     6.3    14.3    28.9    46.5    65.6    81.4    81.4
T-LASSO                    6.3    14.3    29.7    46.8    64.9    81.4    81.4
T-Stepwise                 6.7    12.9    28.8    45.8    62.7    81.1    81.3
T-ENET (lambda2 0.5)       9.4    18.2    34.9    49.1    63.9    82.3    90.5
T-Stagewise                6.3    13.8    28.9    46.2    65.3    82.5    90.5
T-OMP                      6.7    12.9    28.8    45.8    62.7    81.1    81.3
T-GP                       8.8    15.3    27.4    46.6    63.9    81.3    81.4
T-ACGP                     5.8    11.7    25.2    44.7    62.8    81.5    81.7
T-MP                       8.5    15.6    31.1    47.6    63.0    80.5    80.8
T-NCGMP                    8.5    15.6    31.1    47.6    63.0    80.5    80.8
T-OLS                      7.4    13.2    29.5    45.9    65.0    81.3    81.4
T-AFS (rho 0.1)           10.4    16.3    34.6    48.6    65.2    80.8    81.3
T-AFS (rho 0.3)            6.8    12.9    29.2    46.6    64.4    81.2    81.3
T-AFS (rho 0.5)            8.5    13.4    26.5    45.9    64.4    81.3    81.4
T-AFS (rho 1)              6.7    12.9    28.8    45.8    62.7    81.1    81.3

TPR (%)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    76.0    94.4   100.0   100.0   100.0   100.0   100.0
T-LASSO                   76.0    94.4   100.0   100.0   100.0   100.0   100.0
T-Stepwise               100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-ENET (lambda2 0.5)      68.0    87.2    96.0    98.8    99.6   100.0   100.0
T-Stagewise               76.0    94.4   100.0   100.0   100.0   100.0   100.0
T-OMP                    100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-GP                      97.2   100.0   100.0   100.0   100.0   100.0   100.0
T-ACGP                    97.2   100.0   100.0   100.0   100.0   100.0   100.0
T-MP                      97.2   100.0   100.0   100.0   100.0   100.0   100.0
T-NCGMP                   97.2   100.0   100.0   100.0   100.0   100.0   100.0
T-OLS                    100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 0.1)           82.0    98.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 0.3)           93.2   100.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 0.5)          100.0   100.0   100.0   100.0   100.0   100.0   100.0
T-AFS (rho 1)            100.0   100.0   100.0   100.0   100.0   100.0   100.0
```

At $T = 1$ every solver keeps the FDR between 5.8% and 10.4%, and the TPR separates the families. The solvers that
refit by least squares after each entry (T-Stepwise, the orthogonal matching pursuit (OMP) family, T-OLS and T-AFS for
$\rho \ge 0.3$) find 93.2% to 100% of the true variables. T-LARS, T-LASSO and T-Stagewise find 76.0%, T-ENET 68.0%,
and T-AFS at $\rho = 0.1$ sits close to its least-angle regression (LARS) end at 82.0%. The C++ run gives the same
picture within about five percentage points.

As $T$ grows, the FDR rises alike for all solvers, on average to about 30% at $T = 5$, 47% at $T = 10$ and 64%
at $T = 20$. This follows from the exchangeability of null variables and dummies. The 290 null variables and the 300
dummies are independent standard normal columns that carry no information about $\mathbf{y}$, so a solver cannot tell
them apart, and every order in which they enter the path is equally likely. When the $T$-th dummy enters, the number
$V_T$ of null variables that entered before it follows a negative hypergeometric distribution with mean

```math
\mathbb{E}[V_T] = \frac{p - s}{L + 1}\,T = \frac{290}{301}\,T \approx 0.96\,T.
```

With $s = 10$ true variables that are nearly always found, a path holds about $10 + 0.96\,T$ variables, which matches
the tables. At $T = 20$, for example, the paths of all solvers hold 28.0 to 30.1 variables, and 18.0 to 20.1 of them
are null against the expected 19.3. This is the idea behind the T-Rex selector. The included dummies count the null
variables that entered, so they estimate the false discoveries of a path. The TPR reaches 100% by $T = 5$ for every
solver except T-ENET, which needs $T = 50$. A single terminated path therefore trades FDR against TPR
through $T$, and the T-Rex selector aims to control the FDR by averaging many such paths with a calibrated $T$ and $L$.

### Paths that end early

```text
Runs that reached T dummies (%)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     100     100     100     100     100       8       0
T-LASSO                    100     100     100     100     100       8       0
T-Stepwise                 100     100     100     100     100      24       0
T-ENET (lambda2 0.5)       100     100     100     100     100     100     100
T-Stagewise                100     100     100     100     100     100     100
T-OMP                      100     100     100     100     100      24       0
T-GP                       100     100     100     100     100       8       0
T-ACGP                     100     100     100     100     100      12       0
T-MP                       100     100     100     100     100      32       0
T-NCGMP                    100     100     100     100     100      32       0
T-OLS                      100     100     100     100     100       8       0
T-AFS (rho 0.1)            100     100     100     100     100      16       0
T-AFS (rho 0.3)            100     100     100     100     100      12       0
T-AFS (rho 0.5)            100     100     100     100     100      12       0
T-AFS (rho 1)              100     100     100     100     100      24       0

Average number of selected variables
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     8.2    11.2    14.4    19.4    30.1    54.1    54.2
T-LASSO                    8.2    11.2    14.6    19.6    29.5    54.0    54.2
T-Stepwise                10.8    11.8    14.6    19.3    28.0    53.4    53.7
T-ENET (lambda2 0.5)       7.8    10.9    15.3    19.8    28.5    58.8   106.4
T-Stagewise                8.2    11.1    14.4    19.4    30.1    57.9   105.8
T-OMP                     10.8    11.8    14.6    19.3    28.0    53.4    53.7
T-GP                      10.8    12.0    14.2    19.4    28.6    53.7    54.0
T-ACGP                    10.4    11.5    13.8    18.8    28.1    54.5    54.9
T-MP                      10.8    12.1    15.4    20.4    28.4    52.1    52.7
T-NCGMP                   10.8    12.1    15.4    20.4    28.4    52.1    52.7
T-OLS                     10.9    11.8    14.8    19.1    29.8    53.9    54.2
T-AFS (rho 0.1)            9.4    11.9    15.5    20.0    29.5    53.0    53.8
T-AFS (rho 0.3)           10.2    11.6    14.6    19.4    28.9    53.6    53.8
T-AFS (rho 0.5)           11.1    12.0    14.2    20.0    29.2    53.8    53.9
T-AFS (rho 1)             10.8    11.8    14.6    19.3    28.0    53.4    53.7
```

The readers are precentered, so the active set of most solvers is capped at the rank $n - 1 = 99$ of the centered
design, dummies included. At $T = 50$ only 8% to 32% of the runs reach 50 dummies before the cap, and no run
reaches 100. The paths then end with about 54 original variables and 45 dummies, and the FDR stays at about 81%. The
open markers in the figures show these $T$ values. T-NCGMP stops by the rules of T-MP and ends exactly like it.

Two solvers go further. T-ENET reaches 100 dummies in every run, because an elastic-net path with $\lambda_2 > 0$ may
hold more than $n$ variables, as in the algorithm of Zou and Hastie (2005). It ends at an FDR of 90.5% with about 106
selected variables. T-Stagewise freezes the variables it drops from the active set, and a frozen variable keeps its
coefficient, so its support grows past the cap while its active set stays at the cap. The dummies of the support count
toward $T$, so T-Stagewise reaches 50 and 100 dummies in every run. Its selection matches the expected $10 + 0.96\,T$
with 57.9 variables at $T = 50$ and 105.8 at $T = 100$, more than $n$, and like T-ENET it ends at an FDR of 90.5%. The
cap still costs it steps, because its path cycles through drops and re-entries once the active set is full. It needs
58.0 steps to reach $T = 20$, close to the 48 to 56 of the other solvers, but 169.4 to reach $T = 50$ and 507.8 to
reach $T = 100$, against 109.1 and 206.7 for T-ENET. On average it stays well below its step limit of
$8 \cdot 99 = 792$. The step counts of the C++ run differ from these by at most 3.8.

### Steps and run time

```text
Average number of steps
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                     9.2    13.2    19.4    29.4    50.1    98.8    99.0
T-LASSO                    9.2    13.3    20.1    30.3    52.2   150.2   151.2
T-Stepwise                11.8    13.8    19.6    29.3    48.0    98.6    99.0
T-ENET (lambda2 0.5)       8.8    12.9    20.3    29.8    48.5   109.1   206.7
T-Stagewise                9.2    13.2    19.7    30.5    58.0   169.4   507.8
T-OMP                     11.8    13.8    19.6    29.3    48.0    98.6    99.0
T-GP                      13.1    15.4    20.7    30.8    50.0   100.0   100.5
T-ACGP                    12.2    14.3    19.6    29.6    48.9    99.3    99.8
T-MP                      16.7    19.8    26.8    36.9    55.8   111.0   112.6
T-NCGMP                   16.7    19.8    26.8    36.9    55.8   111.0   112.6
T-OLS                     11.9    13.8    19.8    29.1    49.8    98.4    99.0
T-AFS (rho 0.1)           10.4    13.9    20.5    30.0    49.5    97.8    99.0
T-AFS (rho 0.3)           11.2    13.6    19.6    29.4    48.9    98.7    99.0
T-AFS (rho 0.5)           12.1    14.0    19.2    30.0    49.2    98.9    99.0
T-AFS (rho 1)             11.8    13.8    19.6    29.3    48.0    98.6    99.0

Average time from construction to T (ms, cumulative)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    0.24    0.31    0.42    0.59    0.97    2.02    2.03
T-LASSO                   0.21    0.28    0.40    0.57    0.97    3.34    3.38
T-Stepwise                0.25    0.29    0.37    0.51    0.79    1.74    1.76
T-ENET (lambda2 0.5)      0.29    0.40    0.59    0.83    1.33    3.23    7.58
T-Stagewise               0.21    0.28    0.39    0.58    1.14    3.86   13.87
T-OMP                     0.26    0.29    0.38    0.54    0.85    1.93    1.95
T-GP                      0.25    0.29    0.37    0.51    0.79    1.61    1.63
T-ACGP                    0.23    0.27    0.35    0.50    0.80    1.73    1.75
T-MP                      0.28    0.32    0.42    0.56    0.81    1.63    1.66
T-NCGMP                   0.26    0.31    0.40    0.52    0.75    1.39    1.42
T-OLS                     0.32    0.37    0.51    0.74    1.28    2.86    2.90
T-AFS (rho 0.1)           0.20    0.25    0.35    0.49    0.80    1.81    1.85
T-AFS (rho 0.3)           0.19    0.23    0.32    0.46    0.79    1.81    1.83
T-AFS (rho 0.5)           0.21    0.24    0.32    0.48    0.79    1.84    1.86
T-AFS (rho 1)             0.21    0.24    0.32    0.47    0.77    1.82    1.84
```

Up to $T = 20$, where every path still reaches its $T$, a whole warm-started path takes 0.75 to 1.33 ms for every
solver, and T-OMP needs about 0.9 ms. T-OLS belongs to this group, because the library scores its candidates in one
pass per step, and needs about 1.3 ms to $T = 20$ and 2.9 ms to $T = 100$. T-Stagewise needs about 1.1 ms to $T = 20$,
and its time grows to 3.9 ms at $T = 50$ and 13.9 ms at $T = 100$, the most of all solvers, while its path cycles
through drops and re-entries at the cap for 169.4 and 507.8 steps on average. T-LASSO shows the same effect more
mildly, with 150 steps at $T = 50$ against about 99 for T-LARS. The times at $T = 50$ and 100 therefore describe the
saturated regime rather than the solvers. They are measured inside the parallel workers and serve for comparison only.
Both demos run the same C++ solvers, and up to $T = 20$ the Python times lie within about 0.1 ms of the C++ ones for
every solver.

### Least-squares refit on the selected variables

After each $T$, the demo drops the dummies from the selection, fits least squares with an intercept on the selected
original variables of the unscaled data with `np.linalg.lstsq`, and scores the fit on a fresh test set of 1,000 rows.
The refit on the true support is the reference, with a prediction root-mean-square error (RMSE) of 1.05 against the
noise level $\sigma \approx 1$ and a coefficient error of 0.31.

```text
Prediction RMSE of the least-squares refit on the selected variables (test set)
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    3.94    1.99    1.13    1.23    1.35    1.52    1.52
T-LASSO                   3.94    1.99    1.13    1.23    1.34    1.52    1.52
T-Stepwise                1.09    1.13    1.19    1.25    1.32    1.47    1.48
T-ENET (lambda2 0.5)      5.17    3.15    1.95    1.46    1.34    1.68    7.34
T-Stagewise               3.94    1.99    1.13    1.24    1.36    1.60    5.35
T-OMP                     1.09    1.13    1.19    1.25    1.32    1.47    1.48
T-GP                      1.38    1.15    1.20    1.28    1.33    1.50    1.50
T-ACGP                    1.37    1.12    1.18    1.26    1.32    1.53    1.53
T-MP                      1.38    1.13    1.22    1.28    1.35    1.52    1.52
T-NCGMP                   1.38    1.13    1.22    1.28    1.35    1.52    1.52
T-OLS                     1.10    1.13    1.20    1.25    1.33    1.55    1.55
T-AFS (rho 0.1)           3.13    1.50    1.12    1.22    1.36    1.53    1.53
T-AFS (rho 0.3)           1.69    1.09    1.18    1.27    1.33    1.51    1.51
T-AFS (rho 0.5)           1.09    1.12    1.18    1.25    1.31    1.46    1.46
T-AFS (rho 1)             1.09    1.13    1.19    1.25    1.32    1.47    1.48

Coefficient error of the refit, ||beta_hat - beta||_2
solver                     T=1     T=2     T=5    T=10    T=20    T=50   T=100
------------------------------------------------------------------------------
T-LARS                    3.55    1.43    0.50    0.69    0.88    1.12    1.12
T-LASSO                   3.55    1.43    0.51    0.70    0.87    1.12    1.12
T-Stepwise                0.42    0.50    0.64    0.74    0.84    1.06    1.06
T-ENET (lambda2 0.5)      4.96    2.73    1.42    0.90    0.82    1.33    7.19
T-Stagewise               3.55    1.43    0.50    0.70    0.90    1.23    5.18
T-OMP                     0.42    0.50    0.64    0.74    0.84    1.06    1.06
T-GP                      0.75    0.53    0.63    0.77    0.86    1.09    1.10
T-ACGP                    0.72    0.49    0.60    0.74    0.84    1.14    1.14
T-MP                      0.74    0.50    0.66    0.78    0.89    1.14    1.14
T-NCGMP                   0.74    0.50    0.66    0.78    0.89    1.14    1.14
T-OLS                     0.43    0.51    0.64    0.73    0.87    1.17    1.18
T-AFS (rho 0.1)           2.60    0.88    0.49    0.67    0.90    1.14    1.14
T-AFS (rho 0.3)           1.03    0.40    0.60    0.76    0.86    1.10    1.10
T-AFS (rho 0.5)           0.41    0.47    0.60    0.74    0.83    1.04    1.04
T-AFS (rho 1)             0.42    0.50    0.64    0.74    0.84    1.06    1.06

Least-squares refit on the true support: prediction RMSE 1.05, coefficient error 0.31

Failed solver runs: 0
Wall time: 0.5 s
```

Every solver has a sweet spot at a small $T$. The least-squares refit solvers reach a prediction RMSE of 1.09 to 1.15
already at $T = 2$, where they have found all true variables with few false ones. T-LARS, T-LASSO and T-Stagewise
miss about a quarter of the true variables at $T = 1$ (RMSE 3.94) and are best at $T = 5$ (1.13), and T-ENET only at
$T = 20$ (1.34). T-AFS at $\rho = 0.3$ reaches the smallest prediction error of all, 1.089 at $T = 2$ in
`fdr_tpr_vs_T_mc25.csv`, just ahead of T-OMP, T-Stepwise and T-AFS at $\rho \ge 0.5$ with 1.092 to 1.093 at $T = 1$.
The coefficient error has its minimum of 0.405 at the same point, just below the 0.406 of $\rho = 0.5$ at $T = 1$.
Beyond the sweet spot the errors grow slowly, because every further null variable in the refit adds estimation noise,
to about 1.5 at the cap. The refit does not blow up there, because the dummies are dropped and about 54 variables
remain for 100 rows.

Only T-Stagewise and T-ENET, whose selections grow past $n$ at $T = 100$, end with a minimum-norm refit that
interpolates the training data, with a prediction RMSE of 5.3 and 7.3 there. The C++ run ends T-Stagewise at 4.3, with
a standard error of 0.24 against 0.70 here, so the gap of 1.1 amounts to 1.4 combined standard errors.

---

## Figures

The first figure shows FDR (top row) and TPR (bottom row) against $T$, one column per library family. Solvers with
equal or nearly equal results overlap within a panel. T-LARS lies nearly under T-LASSO, and T-MP under T-NCGMP.
T-Stagewise lies on T-LARS in TPR, and its FDR follows T-LARS up to $T = 20$ and T-ENET at $T = 50$ and 100.

![FDR and TPR vs. T for all T-solvers](simulation_results/plots/fdr_tpr_vs_T_mc25_fdr_tpr_vs_T.png)

The second figure shows TPR against FDR along the $T$ grid. The least-squares refit solvers start near the top left
corner, with a TPR of 93% to 100% at an FDR of 6% to 9%, while T-LARS, T-LASSO, T-Stagewise, T-ENET and T-AFS at
$\rho = 0.1$ need a larger $T$ and a higher FDR for the same TPR.

![TPR vs. FDR along the T grid for all T-solvers](simulation_results/plots/fdr_tpr_vs_T_mc25_tpr_vs_fdr.png)

The third figure shows the remaining tables against $T$ on log axes. The dashed line in the top row is the expected
selection $10 + 0.96\,T$ derived above. The OMP family and T-AFS for $\rho \ge 0.3$ follow it until the active-set cap
stops their paths after $T = 20$. T-ENET, which has no cap at $n - 1$, and T-Stagewise, whose frozen coefficients
carry its selection past the cap, stay on it up to $T = 100$ with about 106 variables. T-LARS, T-LASSO, T-ENET,
T-Stagewise and T-AFS at $\rho = 0.1$ start below the line because they find fewer true variables at $T = 1$. The
middle row shows T-Stagewise climbing to 507.8 steps at $T = 100$, below the dotted step limit of 792, and T-LASSO
climbing at saturation. The bottom row shows the rise of T-Stagewise, T-LASSO and T-ENET at saturation, with
T-Stagewise the slowest solver at $T = 50$ and 100, while the other solvers, T-OLS included, stay within a factor of
two of each other.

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
- Every solver gets the seed of its run for its tie-break engine through `set_tie_seed()`, which resolves exact ties
  such as several dummies entering at once. The library default seeds that engine from `std::random_device`, which lets
  single runs differ between repetitions.
- The support is drawn once with `np.random.default_rng(12345)` and printed 0-based. The C++ demo draws it with
  `std::sample` and `std::mt19937` from the same seed, so the two supports differ, and in the vignette it comes from an
  unseeded `sample()`.
- The active set is not the selection for every solver. T-Stagewise keeps frozen variables with their coefficients
  outside it, so `selected_predictors()` of [`ts_perf_utils.py`](../../ts_perf_utils.py) selects by nonzero coefficient,
  as the T-Rex selector does. For the same reason, `included_dummies()` lets a run reach $T$ when $T$ dummies carry a
  nonzero coefficient, the count at which the library stops the path.
- T-Stepwise and T-AFS at $\rho = 1$ give the same tables as T-OMP apart from the times, and T-NCGMP in its line-search
  variant the same as T-MP, as in the shared paths of the [T-solver README](../../README.md).
- The timed window runs from the construction of the solver to each $T$ and includes the Python calls that read the
  selection in between. The refits run after the path, so they stay out of the solver times.
- `np.linalg.lstsq` returns the minimum-norm solution, as the complete orthogonal decomposition of Eigen does in the
  C++ demo, so a selection with more variables than rows still gets a refit.
- NumPy's PCG64 draws the data, so the tables differ from the C++ run of the same setup, while the settings, the seeds
  and the console format are the same.
