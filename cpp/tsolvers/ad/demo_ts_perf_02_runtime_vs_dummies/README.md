# Demo: Runtime of the T-Solvers vs. the Number of Dummies

## Purpose

This demo measures how the run time of the terminated solution paths grows with the number $L$ of dummies, for all
demo T-solvers on the same data. It splits the time to the $T$-th dummy into the number of steps and the time per
step, and it compares a warm start from $T$ to $T + 1$ with a fresh run to $T + 1$.

---

## Setup

- $n = 500$ observations and $p = 1{,}000$ variables with independent standard normal entries,
- ten true coefficients equal to 3 on a fixed random support, noise standard deviation about 1 (`snr = 90`),
- $L \in \lbrace p, 2p, 5p, 10p, 20p \rbrace$ standard normal dummies, and $T = 10$,
- 500 Monte Carlo runs in the full setting, with medians over the runs.

Every run draws $20p = 20{,}000$ dummies once, and each $L$ uses the first $L$ of them, so the dummy sets are nested
across the grid. The run centers and scales $\mathbf{X}$ and $\mathbf{D}$ and centers $\mathbf{y}$ once, and all 15
solver configurations of [demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) run on it as precentered readers
with the seed of the run for their tie-breaking. For every $L$ and solver the run measures the time from construction
to $T = 10$ with its number of steps, the extra time of a warm start to $T = 11$, and the time of a fresh run to
$T = 11$.

---

## Running the demo

From the repository root, after `cmake --preset release && cmake --build --preset release-build` in `cpp/`:

```bash
cpp/build/release/bin/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/demo_ts_perf_02_runtime_vs_dummies        # 500 runs, 6 threads
cpp/build/release/bin/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/demo_ts_perf_02_runtime_vs_dummies 5 3    # 5 runs, 3 threads
cpp/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/generate_plots.sh                                          # figures
```

- The two optional arguments are the number of runs and of threads. The runs are spread over the threads, and each
  solver runs single-threaded inside its run, so the times show the cost of the algorithms rather than their parallel
  speed.
- The 25 runs of the recorded output take 29.3 s on an Apple Silicon machine with 6 threads.
- The result files carry the number of runs in their name, `runtime_vs_dummies_mc500.csv` and `.txt` in the full
  setting and `runtime_vs_dummies_mc25.csv` and `.txt` for the recorded run, so a short test run does not overwrite
  the full one. `generate_plots.sh` draws the figures from the newest of them.

The output below is a reduced run with 25 runs on 6 threads on library commit f4424a5f (C++ 1.1.0, R 2.1.0,
Python 1.1.0), while the full setting of the demo is 500 runs.

---

## Console walk-through

### Time and steps to $T = 10$

```text
n = 500, p = 1000, L in {1, 2, 5, 10, 20} x p, T = 10, true coefficients: 10 x 3, SNR = 90
15 solvers, 25 runs on 6 threads (single-threaded solvers)

Median time to T = 10 (ms)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                    10.89    14.25    27.95    48.95    91.35
T-LASSO                   10.98    17.23    30.38    47.85    89.66
T-Stepwise                 6.27    14.24    26.79    47.09    87.14
T-ENET (lambda2 0.5)      12.07    27.33    52.98    90.88   165.47
T-Stagewise                8.30    14.01    28.78    49.46    90.90
T-OMP                      6.43    14.82    24.88    49.33    84.78
T-GP                       9.90    13.96    27.18    47.41    88.44
T-ACGP                     7.29    15.65    30.10    48.60    83.60
T-MP                      10.85    19.05    33.50    58.85   113.36
T-NCGMP                    8.90    19.70    30.67    58.41   102.22
T-OLS                     11.98    17.57    30.52    53.78   102.91
T-AFS (rho 0.1)            7.98    15.23    25.74    46.71    82.36
T-AFS (rho 0.3)            8.39    14.29    26.65    50.76    82.36
T-AFS (rho 0.5)            9.17    16.59    27.58    48.04    80.14
T-AFS (rho 1)              7.63    15.89    28.14    44.59    76.16

Median steps to T = 10
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                     30.0     25.0     22.0     21.0     20.0
T-LASSO                    30.0     25.0     22.0     21.0     20.0
T-Stepwise                 30.0     25.0     22.0     21.0     20.0
T-ENET (lambda2 0.5)       30.0     26.0     22.0     21.0     20.0
T-Stagewise                30.0     25.0     22.0     21.0     20.0
T-OMP                      30.0     25.0     22.0     21.0     20.0
T-GP                       32.0     26.0     23.0     22.0     21.0
T-ACGP                     32.0     26.0     23.0     21.0     21.0
T-MP                       39.0     31.0     28.0     27.0     26.0
T-NCGMP                    39.0     31.0     28.0     27.0     26.0
T-OLS                      31.0     26.0     22.0     21.0     20.0
T-AFS (rho 0.1)            29.0     25.0     21.0     21.0     20.0
T-AFS (rho 0.3)            31.0     25.0     22.0     21.0     20.0
T-AFS (rho 0.5)            30.0     25.0     23.0     21.0     21.0
T-AFS (rho 1)              30.0     25.0     22.0     21.0     20.0
```

The time to $T = 10$ grows about linearly with $L$ once $L \ge 2p$. T-LARS needs 11 ms at $L = p$ and 91 ms at
$L = 20p$, 8.4 times as much for 10.5 times as many columns. The number of steps falls at the same time, from 30 at
$L = p$ to 20 at $L = 20p$, and the exchangeability of null variables and dummies from
[demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) predicts these counts. A path to the tenth dummy holds
the ten true variables and the ten dummies, plus on average

```math
\mathbb{E}[V_T] = \frac{p - s}{L + 1}\,T = \frac{990}{L + 1} \cdot 10
```

null variables: 9.9 at $L = p$, 4.9 at $L = 2p$, 2.0 at $L = 5p$ and 0.5 at $L = 20p$. The expected path lengths of
29.9, 24.9, 22.0 and 20.5 steps match the medians of most solvers within one step. T-MP and T-NCGMP need more steps,
39 at $L = p$, because matching pursuit can select a variable again.

### Time per step

```text
Median time per step (us)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                    372.9    500.5   1206.0   2343.9   4480.1
T-LASSO                   359.8    661.3   1386.8   2307.3   4482.9
T-Stepwise                212.9    537.4   1231.2   2247.9   4288.5
T-ENET (lambda2 0.5)      408.3   1110.5   2279.8   4192.8   8078.7
T-Stagewise               236.7    601.2   1267.3   2368.2   4446.6
T-OMP                     200.7    557.7   1132.4   2396.8   4167.4
T-GP                      285.5    558.2   1168.2   2154.8   4194.3
T-ACGP                    226.0    586.3   1299.2   2208.9   4131.4
T-MP                      241.9    583.2   1171.6   2102.9   4282.4
T-NCGMP                   225.7    596.3   1153.1   2089.7   4034.8
T-OLS                     416.4    687.3   1349.8   2564.7   4860.4
T-AFS (rho 0.1)           294.4    609.3   1211.8   2231.0   4118.2
T-AFS (rho 0.3)           261.1    577.9   1217.1   2354.7   4105.5
T-AFS (rho 0.5)           328.1    666.0   1240.6   2280.3   3873.3
T-AFS (rho 1)             240.9    654.3   1231.1   2109.4   3523.7
```

The time per step grows with the number of columns $p + L$, since every step scans the correlations of all columns.
T-LARS needs 0.37 ms per step at $L = p$ and 4.5 ms at $L = 20p$, 12.0 times as much for 10.5 times as many columns.
The orthogonal matching pursuit (OMP) family starts lower, at 0.20 to 0.29 ms (T-OLS at 0.42 ms), and grows 15 to 21
times (T-OLS 12 times), so at $L = 20p$ all solvers except T-ENET need about 3.5 to 4.9 ms per step, where the scan
over the columns dominates. From $L = 2p$ on, T-ENET needs about twice as long per step as the other solvers. More
dummies therefore cut the path by the null variables they keep out, but every step gets dearer, and in total a path to
$T = 10$ at $L = 20p$ costs 8.2 to 13.9 times a path at $L = p$. These factors vary widely because the short paths at
$L = p$, 6.3 to 12.1 ms, carry the most run-to-run noise of the 25 runs.

T-Stagewise takes the same steps as T-LARS at every $L$ and about the same time from $L = 2p$ on, within 3%, with
90.90 ms against 91.35 ms at $L = 20p$. At $L = p$ it finishes earlier, in 8.30 ms against 10.89 ms.

Gradient pursuit (T-GP) and approximate conjugate gradient pursuit (T-ACGP) were proposed by Blumensath and Davies
(2008) as cheaper alternatives to OMP, and these short paths show no such saving. Every greedy step scans the
correlations of all $p + L$ columns, which costs $O(n(p + L))$. T-OMP adds an incremental Cholesky update for its
least-squares refit, which costs $O(nk + k^2)$ for $k$ active columns and stays small while the path holds about 20 to
30 variables. The gradient pursuits replace that update by one gradient step, but their residual is no longer
orthogonal to the active columns, and T-GP needs one or two steps more than T-OMP at every $L$ (32 instead of 30 at
$L = p$, 21 instead of 20 at $L = 20p$). With about the same time per step at $L = 20p$ (4.17, 4.19 and 4.13 ms for
T-OMP, T-GP and T-ACGP), T-GP and T-ACGP finish close to T-OMP there, in 88.44 and 83.60 ms against 84.78 ms. From
$L = 2p$ on they lie between 6% below and 21% above T-OMP, while the medians of T-MP and T-NCGMP, which follow the same
path, differ by up to 11% there. At $L = p$ they lie 54% and 13% above T-OMP, whose 6.43 ms are among the lowest
medians at $L = p$. Their saving can appear only on long paths, where $k$ approaches $n$ and the Cholesky update
dominates, which [demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) examines along $T$.

### Warm start

```text
Median warm start T = 10 -> 11 (ms)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                    0.482    0.752    1.417    2.510    3.913
T-LASSO                   0.529    0.777    1.527    2.510    4.437
T-Stepwise                0.471    0.775    1.172    2.165    3.663
T-ENET (lambda2 0.5)      0.776    1.524    2.334    4.345    7.878
T-Stagewise               0.493    0.601    1.237    2.323    4.043
T-OMP                     0.423    0.743    1.149    2.771    3.943
T-GP                      0.380    0.582    1.168    2.096    4.042
T-ACGP                    0.366    0.753    1.517    2.339    4.666
T-MP                      0.348    0.599    1.257    1.850    3.988
T-NCGMP                   0.293    0.754    1.123    2.061    4.170
T-OLS                     0.596    0.825    1.250    2.155    4.279
T-AFS (rho 0.1)           0.472    0.771    1.166    2.249    3.709
T-AFS (rho 0.3)           0.495    0.767    1.508    2.601    3.903
T-AFS (rho 0.5)           0.518    0.781    1.521    2.308    3.720
T-AFS (rho 1)             0.488    0.782    1.171    2.710    2.685

Median fresh run to T = 11 over warm start 10 -> 11 (ratio)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                     25.2     25.7     24.6     23.0     23.6
T-LASSO                    23.3     20.4     22.6     23.4     21.0
T-Stepwise                 18.1     18.1     20.8     24.3     26.1
T-ENET (lambda2 0.5)       17.5     21.2     23.8     21.5     21.4
T-Stagewise                29.4     25.9     24.7     23.2     22.5
T-OMP                      18.3     21.3     22.5     19.7     23.0
T-GP                       25.5     18.8     25.9     23.3     23.3
T-ACGP                     33.1     23.5     24.0     23.0     19.7
T-MP                       39.9     29.0     27.5     28.9     25.8
T-NCGMP                    40.8     26.5     31.4     29.6     25.9
T-OLS                      18.6     18.0     24.4     24.0     24.9
T-AFS (rho 0.1)            17.0     24.5     23.8     22.3     22.5
T-AFS (rho 0.3)            22.1     23.5     19.4     20.3     23.2
T-AFS (rho 0.5)            18.6     16.9     20.7     21.8     22.8
T-AFS (rho 1)              22.8     19.0     21.9     20.7     22.1

Failed solver runs: 0
Wall time: 29.3 s
```

A warm start from $T = 10$ to 11 costs about 1/22 of a fresh run to 11 for most solvers, over the whole range of $L$,
and about 1/30 for T-MP and T-NCGMP, whose paths are longer. The single ratios range from 16.9 to 33.1 for most
solvers and from 25.8 to 40.8 for T-MP and T-NCGMP. A fresh run repeats the whole path of about 21 to 40 steps, while
the warm start adds only the steps between the tenth and the eleventh dummy, on average $1 + (p - s)/(L + 1)$, about
two at $L = p$ and one at $L = 20p$.

---

## Figures

The first figure shows the time to $T$, the steps and the time per step against $L$ on log axes, one column per
library family. The dashed line in the bottom row grows in proportion to $p + L$ from the median of the family at
$L = p$.

![Runtime vs. the number of dummies for all T-solvers](simulation_results/plots/runtime_vs_dummies_mc25_runtime.png)

The second figure shows the ratio of a fresh run to $T + 1$ over the warm start from $T$ to $T + 1$.

![Gain of the warm start vs. the number of dummies](simulation_results/plots/runtime_vs_dummies_mc25_warm_start.png)

---

## Technical notes

- The runs share the memory bandwidth of the machine, and at $L = 20p$ every run holds about 84 MB of data. The absolute
  times are therefore higher than in a run alone and serve for comparison only. T-MP and T-NCGMP follow the same path,
  and their median times to $T = 10$ differ by up to 22% at $L = p$ and by up to 11% from $L = 2p$ on, which marks the
  run-to-run noise of the medians over 25 runs.
- The nested dummy sets keep the comparison across $L$ tight, because a larger $L$ adds dummies to the same data
  instead of drawing new ones.
- Reference: T. Blumensath and M. E. Davies, *Gradient Pursuits*, IEEE Transactions on Signal Processing 56(6),
  2008, pp. 2370-2382.
