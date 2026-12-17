# Demo: Runtime of the T-Solvers vs. the Number of Dummies (R)

## Purpose

This demo measures how the run time of the terminated solution paths grows with the number $L$ of dummies, for all
demo T-solvers on the same data. It mirrors the
[C++ demo](../../../../cpp/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/README.md) and the
[Python demo](../../../../Python/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/README.md) with the same settings, seeds
and console format, while R draws the data. The solvers behind the binding are the same C++ code, so the times also show
how close the R demo comes to the C++ one. The demo splits the time to the $T$-th dummy into the number of steps and the
time per step, and it compares a warm start from $T$ to $T + 1$ with a fresh run to $T + 1$.

---

## Setup

- $n = 500$ observations and $p = 1{,}000$ variables with independent standard normal entries,
- ten true coefficients equal to 3 on a fixed random support, noise standard deviation about 1 (`snr = 90`),
- $L \in \lbrace p, 2p, 5p, 10p, 20p \rbrace$ standard normal dummies, and $T = 10$,
- 500 Monte Carlo runs in the full setting, with medians over the runs.

Every run draws $20p = 20{,}000$ dummies once with R's Mersenne-Twister, and each $L$ uses the first $L$ of them, so
the dummy sets are nested across the grid. The support comes from `set.seed(12345)` as in
[demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md), and `reader_data()` of
[`ts_perf_utils.R`](../../ts_perf_utils.R) centers and scales $\mathbf{X}$ and $\mathbf{D}$ with `MLLpNormScaler` and
centers $\mathbf{y}$ once. Before any clock starts, the run copies the first $L$ dummy columns into a matrix of their
own for every $L$, while the Python demo reads them through views. All 15 solver configurations of demo_ts_perf_01 run
on these matrices as precentered readers with the seed of the run for their tie-breaking. For every $L$ and solver the
run measures the time from construction to $T = 10$ with its number of steps, the extra time of a warm start to
$T = 11$, and the time of a fresh run to $T = 11$, each with `Sys.time()`.

---

## Running the demo

From the repository root, with the TRexSelector R package installed:

```bash
Rscript R/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/demo_ts_perf_02_runtime_vs_dummies.R        # 500 runs, 6 workers
Rscript R/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/demo_ts_perf_02_runtime_vs_dummies.R 5 3    # 5 runs, 3 workers
R/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/generate_plots.sh                                    # figures
```

The two optional arguments are the number of runs and of worker processes. `run_parallel()` of
[`ts_perf_utils.R`](../../ts_perf_utils.R) spreads the runs over R worker processes that `parallel::makePSOCKcluster()`
spawns, with no fork, and every worker sets the library to one thread with `trex_set_num_threads(1L)`. Each solver
therefore runs single-threaded inside its run, and the times show the cost of the algorithms rather than their
parallel speed. Spawned workers run on macOS, Linux and Windows alike and keep the thread setting, while the Open
Multi-Processing (OpenMP) runtime resets the thread count in a forked child, as the technical notes of
[demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) explain.

- The 25 runs of the recorded output take 31.4 s with 6 workers on an Apple Silicon machine, against 29.3 s for the
  C++ demo and 28.8 s for the Python one.
- The result files carry the number of runs in their name, `runtime_vs_dummies_mc500.csv` and `.txt` in the full
  setting and `runtime_vs_dummies_mc25.csv` and `.txt` for the recorded run, so a short test run does not overwrite
  the full one.
- `generate_plots.sh` draws the figures from the newest of these files with the ggplot2 module
  [`ts_plt_utils.R`](../../ts_plt_utils.R) into `simulation_results/plots/`, and its `.pdf` files carry no creation
  date (`pdf(timestamp = FALSE)`), so a redraw of the same results gives the same bytes.

The output below is a reduced run with 25 runs on 6 workers on library commit f4424a5f (C++ 1.1.0, R 2.1.0,
Python 1.1.0), while the full setting of the demo is 500 runs.

---

## Console walk-through

### Time and steps to $T = 10$

```text
n = 500, p = 1000, L in {1, 2, 5, 10, 20} x p, T = 10, true coefficients: 10 x 3, SNR = 90
15 solvers, 25 runs on 6 worker processes (single-threaded solvers)

Median time to T = 10 (ms)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                    12.06    14.19    26.62    49.09    91.09
T-LASSO                   13.22    16.54    27.87    46.16    91.92
T-Stepwise                11.81    13.44    26.64    45.61    87.47
T-ENET (lambda2 0.5)      22.49    28.18    52.07    92.63   171.91
T-Stagewise               12.22    15.64    29.41    49.22    93.62
T-OMP                     13.04    15.67    26.46    50.00    87.20
T-GP                      11.85    17.28    28.40    48.39    90.40
T-ACGP                    12.22    15.64    29.43    49.91    91.16
T-MP                      14.53    19.59    37.52    60.45    98.67
T-NCGMP                   14.71    19.25    32.08    58.54   105.24
T-OLS                     15.85    19.19    33.30    60.40   112.07
T-AFS (rho 0.1)           12.33    14.20    27.51    44.63    83.72
T-AFS (rho 0.3)           10.56    12.51    25.88    46.68    79.70
T-AFS (rho 0.5)           10.93    15.35    26.51    42.56    78.17
T-AFS (rho 1)             10.70    15.74    21.87    43.96    67.79

Median steps to T = 10
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                     31.0     25.0     23.0     21.0     20.0
T-LASSO                    31.0     25.0     23.0     21.0     20.0
T-Stepwise                 28.0     25.0     22.0     21.0     20.0
T-ENET (lambda2 0.5)       28.0     24.0     22.0     21.0     20.0
T-Stagewise                31.0     25.0     23.0     21.0     20.0
T-OMP                      28.0     25.0     22.0     21.0     20.0
T-GP                       29.0     26.0     23.0     21.0     21.0
T-ACGP                     29.0     26.0     22.0     21.0     21.0
T-MP                       36.0     32.0     28.0     27.0     26.0
T-NCGMP                    36.0     32.0     28.0     27.0     26.0
T-OLS                      28.0     25.0     22.0     21.0     20.0
T-AFS (rho 0.1)            29.0     24.0     22.0     21.0     20.0
T-AFS (rho 0.3)            29.0     25.0     22.0     21.0     20.0
T-AFS (rho 0.5)            29.0     26.0     22.0     21.0     20.0
T-AFS (rho 1)              28.0     25.0     22.0     21.0     20.0
```

The number of steps falls from 28 to 31 at $L = p$ to 20 or 21 at $L = 20p$, and the exchangeability of null variables
and dummies from [demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) predicts these counts. A path to the
tenth dummy holds the ten true variables and the ten dummies, plus on average

```math
\mathbb{E}[V_T] = \frac{p - s}{L + 1}\,T = \frac{990}{L + 1} \cdot 10
```

null variables: 9.9 at $L = p$, 4.9 at $L = 2p$, 2.0 at $L = 5p$, 1.0 at $L = 10p$ and 0.5 at $L = 20p$. The expected
path lengths of 29.9, 24.9, 22.0, 21.0 and 20.5 steps match the medians of most solvers within two steps at $L = p$
and within about one step from $L = 2p$ on. T-MP and T-NCGMP need more steps, 36 at $L = p$, because matching pursuit
can select a variable again. The median steps agree with the C++ and Python runs within one step from $L = 5p$ on, and
within two or three steps at $L = p$ and $2p$.

The time to $T = 10$ grows about linearly with $L$ once $L \ge 2p$, as in C++. A path at $L = 20p$ costs 6.3 to 7.7
times a path at $L = p$ for 10.5 times as many columns, against 8.2 to 13.9 times in C++ and 6.6 to 8.8 times in
Python. T-LARS needs 12.06 ms at $L = p$, 1.11 times the 10.89 ms of C++, and 91.09 ms at $L = 20p$, 1.00 times the
91.35 ms of C++. Over all solvers the mean factor over C++ falls from 1.48 at $L = p$ to 1.01 at $2p$ and stays at
0.99 to 1.01 from $5p$ on.

### Time per step

```text
Median time per step (us)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                    378.7    614.2   1160.1   2207.8   4339.4
T-LASSO                   440.2    654.0   1284.2   2183.6   4482.8
T-Stepwise                364.4    551.8   1211.1   2280.3   4292.3
T-ENET (lambda2 0.5)      868.7   1205.7   2479.3   4377.6   8578.5
T-Stagewise               407.9    630.0   1311.3   2385.4   4560.4
T-OMP                     450.1    607.1   1226.2   2300.1   4321.0
T-GP                      419.1    617.1   1205.7   2238.8   4253.3
T-ACGP                    462.6    601.3   1342.9   2226.0   4233.7
T-MP                      402.1    647.1   1250.0   2198.1   3854.6
T-NCGMP                   419.8    641.6   1169.9   2155.2   4015.6
T-OLS                     547.8    774.4   1560.5   2894.9   5499.5
T-AFS (rho 0.1)           423.2    617.3   1248.9   2231.3   4112.6
T-AFS (rho 0.3)           369.4    495.6   1176.5   2223.0   3985.0
T-AFS (rho 0.5)           353.8    638.6   1202.4   2100.0   3787.6
T-AFS (rho 1)             378.7    613.4   1041.3   2093.2   3354.5
```

The time per step grows with the number of columns $p + L$, since every step scans the correlations of all columns.
T-LARS needs 0.38 ms per step at $L = p$ and 4.3 ms at $L = 20p$, 11.5 times as much for 10.5 times as many columns.
Every solver grows 8.9 to 11.8 times, against 11.7 to 20.8 times in C++ and 9.7 to 12.7 times in Python. The
orthogonal matching pursuit (OMP) family starts at 0.40 to 0.46 ms (T-OLS at 0.55 ms), above the 0.20 to 0.29 ms of
the C++ run, and at $L = 20p$ all solvers except T-ENET need 3.4 to 5.5 ms per step, where the scan over the columns
dominates. T-ENET needs about twice as long per step as the other solvers, 8.6 ms at $L = 20p$. More dummies
therefore cut the path by the null variables they keep out, but every step gets dearer.

T-Stagewise takes the same steps as T-LARS at every $L$ and 0.3% to 10.5% more time, 93.62 ms against 91.09 ms at
$L = 20p$.

### Warm start

```text
Median warm start T = 10 -> 11 (ms)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                    0.565    0.660    1.226    2.077    4.172
T-LASSO                   0.588    0.669    1.229    1.658    4.181
T-Stepwise                0.494    0.647    1.240    2.154    4.141
T-ENET (lambda2 0.5)      1.129    1.383    2.933    4.274    7.985
T-Stagewise               0.593    0.647    1.476    1.588    5.105
T-OMP                     0.606    0.805    1.445    2.209    3.650
T-GP                      0.765    0.697    1.547    2.631    4.641
T-ACGP                    0.584    0.650    1.553    2.096    4.033
T-MP                      0.443    0.820    1.524    2.117    4.710
T-NCGMP                   0.541    0.816    1.468    2.163    3.621
T-OLS                     0.634    0.880    1.595    2.537    5.403
T-AFS (rho 0.1)           0.585    0.701    1.402    2.584    4.025
T-AFS (rho 0.3)           0.498    0.658    1.321    2.601    4.771
T-AFS (rho 0.5)           0.564    0.754    1.175    1.547    3.884
T-AFS (rho 1)             0.580    0.648    0.875    2.110    2.950

Median fresh run to T = 11 over warm start 10 -> 11 (ratio)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                     20.2     20.5     21.5     20.8     21.6
T-LASSO                    23.2     19.5     26.6     24.8     22.1
T-Stepwise                 23.1     22.9     22.3     21.1     22.2
T-ENET (lambda2 0.5)       17.3     20.2     22.1     21.4     22.4
T-Stagewise                23.1     25.8     22.3     26.6     21.8
T-OMP                      21.8     23.1     21.6     21.4     22.4
T-GP                       17.4     24.0     20.7     19.6     20.9
T-ACGP                     19.8     25.9     22.7     22.4     22.2
T-MP                       30.0     24.1     26.8     26.1     24.0
T-NCGMP                    27.5     21.6     28.6     26.3     28.4
T-OLS                      24.3     25.6     23.0     22.5     22.4
T-AFS (rho 0.1)            17.6     20.9     21.6     19.2     22.5
T-AFS (rho 0.3)            21.7     22.1     22.6     19.1     19.4
T-AFS (rho 0.5)            17.9     22.9     23.0     23.0     20.2
T-AFS (rho 1)              20.5     20.7     22.8     22.6     21.1

Failed solver runs: 0
Wall time: 31.4 s
```

A warm start from $T = 10$ to 11 takes 0.44 to 0.77 ms at $L = p$ (T-ENET 1.13 ms), against 0.29 to 0.60 ms in C++
(T-ENET 0.78 ms), and 2.95 to 5.40 ms at $L = 20p$ (T-ENET 7.98 ms), against 2.68 to 4.67 ms (T-ENET 7.88 ms). It
costs about 1/22 of a fresh run to 11 for most solvers over the whole range of $L$, with ratios of 17.3 to 24.3 at
$L = p$ and 19.4 to 22.5 at $L = 20p$, and about 1/26 for T-MP and T-NCGMP, whose paths are longer. The C++ ratios
are about 22 for most solvers and 26 to 41 for T-MP and T-NCGMP. A fresh run repeats the whole path of about 21 to 37
steps, while the warm start adds only the steps between the tenth and the eleventh dummy, on average
$1 + (p - s)/(L + 1)$, about two at $L = p$ and one at $L = 20p$.

### R and C++ times

Both demos run the same C++ solvers on data with the same distribution, and their wall times of 31.4 s and 29.3 s
differ by 7%. The medians of the solvers, summed over all solvers and $L$ for the path to $T = 10$, the warm start and
the fresh run, come to 6.50 s per run in R against 6.34 s in C++ and 6.42 s in Python. From $L = 2p$ on, the R medians
to $T = 10$ lie between 22% below and 24% above the C++ medians, with a mean gap $|R - C|$ of 4% to 6% of the C++
median against 4% to 9% for $|P - C|$. At $L = p$ they are higher for all 15 solvers, by 1.2 to 10.4 ms or 11% to
103%, with a mean factor of 1.48. This extra also lifts the time per step at $L = p$, since the time per step divides
the whole time to $T$, construction included, by the steps. Against Python the R medians lie between 22% below and 28%
above at every $L$, with a mean factor of 0.99 to 1.08 over the solvers. The R demo thus runs the solvers about as fast
as the Python one, and since the solvers are the same as in C++, the extra of a few milliseconds at $L = p$ points to
the R side of the runs, such as the calls through the binding, rather than to the algorithms.

---

## Figures

The first figure shows the time to $T$, the steps and the time per step against $L$ on log axes, one column per
library family. The top row shows the time to $T$ rising with $L$ for every solver, with T-ENET above the rest of its
family, and T-MP, T-NCGMP and T-OLS above the other OMP solvers. The middle row shows the steps falling with $L$, with
T-MP and T-NCGMP above the rest of the OMP family. The dashed line in the bottom row grows in proportion to $p + L$
from the median of the family at $L = p$. Most solvers follow it closely, while T-ENET and T-OLS run nearly parallel
to it a nearly constant factor above their families.

![Runtime vs. the number of dummies for all T-solvers](simulation_results/plots/runtime_vs_dummies_mc25_runtime.png)

The second figure shows the ratio of a fresh run to $T + 1$ over the warm start from $T$ to $T + 1$. T-MP and T-NCGMP
lie above the other OMP solvers at every $L$ but $2p$, and the curves of all solvers scatter most at $L = p$, from
17.3 to 30.0.

![Gain of the warm start vs. the number of dummies](simulation_results/plots/runtime_vs_dummies_mc25_warm_start.png)

---

## Technical notes

- Every worker is a spawned R process that loads TRexSelector and calls `trex_set_num_threads(1L)`, as the
  technical notes of [demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) explain, so the 6 workers share 6
  cores with single-threaded solvers. `parallel::parLapplyLB()` hands the runs to the free workers one at a time.
- At $L = 20p$ every worker holds about 84 megabytes (MB) of data in $\mathbf{X}$, $\mathbf{D}$ and $\mathbf{y}$,
  plus the copies of the first $L$ dummy columns for all five $L$, which take another 152 MB. The runs also share the
  memory bandwidth of the machine, so the absolute times serve for comparison only. T-MP and T-NCGMP follow the same
  path, and their median times to $T = 10$ differ by up to 17%, which marks the run-to-run noise of the medians over
  25 runs. Their warm starts differ by up to 30%.
- The nested dummy sets keep the comparison across $L$ tight, because a larger $L$ adds dummies to the same data
  instead of drawing new ones. `data$D[, seq_len(factor * p), drop = FALSE]` copies the first $L$ columns once per run
  outside the timings. The copies are column-major like the views of the Python demo, so the solvers read the same
  layout.
- The times come from `Sys.time()` around the calls into the binding. It resolves about a microsecond, while
  `proc.time()` resolves only a millisecond. The times include the R side of each call and of the construction.
- R's Mersenne-Twister draws the data, so the steps and times differ from the C++ run in detail, while the settings,
  the seeds and the console format are the same.
