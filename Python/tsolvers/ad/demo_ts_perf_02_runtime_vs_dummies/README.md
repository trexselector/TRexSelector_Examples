# Demo: Runtime of the T-Solvers vs. the Number of Dummies (Python)

## Purpose

This demo measures how the run time of the terminated solution paths grows with the number $L$ of dummies, for all
demo T-solvers on the same data. It mirrors the
[C++ demo](../../../../cpp/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/README.md) with the same settings, seeds and
console format, while NumPy draws the data. The solvers behind the binding are the same C++ code, so the times also
show how close the Python demo comes to the C++ one. The demo splits the time to the $T$-th dummy into the number of
steps and the time per step, and it compares a warm start from $T$ to $T + 1$ with a fresh run to $T + 1$.

---

## Setup

- $n = 500$ observations and $p = 1{,}000$ variables with independent standard normal entries,
- ten true coefficients equal to 3 on a fixed random support, noise standard deviation about 1 (`snr = 90`),
- $L \in \lbrace p, 2p, 5p, 10p, 20p \rbrace$ standard normal dummies, and $T = 10$,
- 500 Monte Carlo runs in the full setting, with medians over the runs.

Every run draws $20p = 20{,}000$ dummies once with NumPy's permuted congruential generator (PCG64), and each $L$ uses
the first $L$ of them, so the dummy sets are nested across the grid. The support comes from
`np.random.default_rng(12345)` as in [demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md), and
`reader_data()` of [`ts_perf_utils.py`](../../ts_perf_utils.py) centers and scales $\mathbf{X}$ and $\mathbf{D}$ and
centers $\mathbf{y}$ once. All 15 solver configurations of demo_ts_perf_01 run on these arrays as precentered readers
with the seed of the run for their tie-breaking. For every $L$ and solver the run measures the time from construction
to $T = 10$ with its number of steps, the extra time of a warm start to $T = 11$, and the time of a fresh run to
$T = 11$, each with `time.perf_counter()`.

---

## Running the demo

From the repository root, with the package installed in the repository's virtual environment:

```bash
.venv/bin/python Python/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/demo_ts_perf_02_runtime_vs_dummies.py        # 500 runs, 6 workers
.venv/bin/python Python/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/demo_ts_perf_02_runtime_vs_dummies.py 5 3    # 5 runs, 3 workers
Python/tsolvers/ad/demo_ts_perf_02_runtime_vs_dummies/generate_plots.sh                                             # figures
```

- The two optional arguments are the number of runs and of worker processes. A multiprocessing pool spreads the runs
  over the workers. The library runs single-threaded by default, so each solver runs single-threaded inside its run, and
  the times show the cost of the algorithms rather than their parallel speed.
- The 25 runs of the recorded output take 28.8 s on an Apple Silicon machine with 6 workers, against 29.3 s for the
  C++ demo with 6 Open Multi-Processing (OpenMP) threads.
- The result files carry the number of runs in their name, `runtime_vs_dummies_mc500.csv` and `.txt` in the full
  setting and `runtime_vs_dummies_mc25.csv` and `.txt` for the recorded run, so a short test run does not overwrite
  the full one.
- `generate_plots.sh` draws the figures from the newest of these files with `Python/tsolvers/ts_plt_utils.py`, a
  byte-identical copy of the C++ plotting module, into `simulation_results/plots/`.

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
T-LARS                    11.41    14.91    29.09    46.34    87.56
T-LASSO                   10.32    14.09    28.44    46.74    90.39
T-Stepwise                10.74    14.30    24.39    47.37    83.39
T-ENET (lambda2 0.5)      20.26    28.42    50.41    89.19   178.61
T-Stagewise               11.10    16.84    28.73    47.41    88.60
T-OMP                     10.73    15.13    25.75    47.70    87.97
T-GP                      13.59    14.55    28.95    48.62    89.17
T-ACGP                    12.16    17.24    28.00    45.48    92.39
T-MP                      13.34    15.67    30.79    58.35   107.92
T-NCGMP                   13.67    18.66    32.31    54.95   104.64
T-OLS                     12.77    16.83    28.47    51.85    99.02
T-AFS (rho 0.1)           10.86    15.49    25.69    40.34    86.66
T-AFS (rho 0.3)           12.32    16.05    26.89    45.15    88.38
T-AFS (rho 0.5)            9.41    13.78    25.60    44.62    81.14
T-AFS (rho 1)             11.39    14.90    25.79    39.55    76.54

Median steps to T = 10
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                     29.0     24.0     22.0     20.0     20.0
T-LASSO                    29.0     24.0     22.0     20.0     20.0
T-Stepwise                 30.0     25.0     22.0     20.0     20.0
T-ENET (lambda2 0.5)       29.0     25.0     22.0     21.0     20.0
T-Stagewise                29.0     24.0     22.0     20.0     20.0
T-OMP                      30.0     25.0     22.0     20.0     20.0
T-GP                       31.0     25.0     23.0     22.0     21.0
T-ACGP                     31.0     25.0     22.0     21.0     21.0
T-MP                       36.0     31.0     27.0     26.0     25.0
T-NCGMP                    36.0     31.0     27.0     26.0     25.0
T-OLS                      30.0     24.0     22.0     20.0     20.0
T-AFS (rho 0.1)            31.0     25.0     22.0     21.0     20.0
T-AFS (rho 0.3)            30.0     24.0     22.0     21.0     20.0
T-AFS (rho 0.5)            31.0     24.0     22.0     20.0     20.0
T-AFS (rho 1)              30.0     25.0     22.0     20.0     20.0
```

The time to $T = 10$ grows about linearly with $L$ once $L \ge 2p$. T-LARS needs 11 ms at $L = p$ and 88 ms at
$L = 20p$, 7.7 times as much for 10.5 times as many columns. The number of steps falls at the same time, from 29 at
$L = p$ to 20 at $L = 20p$, and the exchangeability of null variables and dummies from
[demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) predicts these counts. A path to the tenth dummy holds
the ten true variables and the ten dummies, plus on average

```math
\mathbb{E}[V_T] = \frac{p - s}{L + 1}\,T = \frac{990}{L + 1} \cdot 10
```

null variables: 9.9 at $L = p$, 4.9 at $L = 2p$, 2.0 at $L = 5p$, 1.0 at $L = 10p$ and 0.5 at $L = 20p$. The expected
path lengths of 29.9, 24.9, 22.0, 21.0 and 20.5 steps match the medians of most solvers within about one step. T-MP
and T-NCGMP need more steps, 36 at $L = p$, because matching pursuit can select a variable again.

### Time per step

```text
Median time per step (us)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                    384.0    593.4   1286.7   2206.5   4180.4
T-LASSO                   375.5    646.8   1242.5   2321.5   4381.7
T-Stepwise                357.5    559.5   1151.6   2273.9   4086.3
T-ENET (lambda2 0.5)      673.3   1135.3   2260.2   4304.0   8557.5
T-Stagewise               419.3    662.8   1248.9   2274.8   4392.8
T-OMP                     359.7    579.8   1170.5   2280.2   4274.6
T-GP                      428.9    581.8   1262.4   2300.8   4164.7
T-ACGP                    393.9    668.0   1203.8   2131.4   4350.4
T-MP                      334.6    519.9   1127.1   2299.0   4202.4
T-NCGMP                   385.5    607.5   1184.7   2128.9   4085.3
T-OLS                     457.2    635.2   1347.8   2547.3   4826.7
T-AFS (rho 0.1)           384.5    610.7   1141.0   1921.2   4126.9
T-AFS (rho 0.3)           436.8    606.9   1189.8   2129.4   4418.8
T-AFS (rho 0.5)           344.1    588.2   1156.8   2089.4   4027.9
T-AFS (rho 1)             377.3    611.0   1177.1   1977.3   3765.6
```

The time per step grows with the number of columns $p + L$, since every step scans the correlations of all columns.
T-LARS needs 0.38 ms per step at $L = p$ and 4.2 ms at $L = 20p$, 10.9 times as much for 10.5 times as many columns.
The orthogonal matching pursuit (OMP) family starts at 0.33 to 0.43 ms (T-OLS at 0.46 ms) and grows 9.7 to 12.6 times,
so at $L = 20p$ all solvers except T-ENET need about 3.8 to 4.8 ms per step, where the scan over the columns dominates.
T-ENET needs about twice as long per step as the other solvers. More dummies therefore cut the path by the null
variables they keep out, but every step gets dearer, and in total a path to $T = 10$ at $L = 20p$ costs 6.6 to 8.8
times a path at $L = p$.

### Warm start

```text
Median warm start T = 10 -> 11 (ms)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                    0.514    0.701    1.200    2.275    4.625
T-LASSO                   0.521    0.596    1.523    2.455    3.859
T-Stepwise                0.520    0.706    0.868    2.103    3.676
T-ENET (lambda2 0.5)      0.970    1.545    2.301    4.379    9.500
T-Stagewise               0.535    0.777    1.134    2.437    3.856
T-OMP                     0.427    0.771    1.151    2.106    3.958
T-GP                      0.508    0.670    1.331    2.312    3.400
T-ACGP                    0.537    0.747    1.396    1.777    4.354
T-MP                      0.514    0.764    1.140    2.307    3.961
T-NCGMP                   0.556    0.754    1.138    1.933    4.095
T-OLS                     0.844    0.792    0.945    2.391    4.230
T-AFS (rho 0.1)           0.418    0.768    1.184    2.169    4.707
T-AFS (rho 0.3)           0.526    0.774    1.436    2.178    4.041
T-AFS (rho 0.5)           0.650    0.761    1.148    1.771    3.746
T-AFS (rho 1)             0.527    0.576    0.959    2.134    3.170

Median fresh run to T = 11 over warm start 10 -> 11 (ratio)
solver                      L=p     L=2p     L=5p    L=10p    L=20p
-------------------------------------------------------------------
T-LARS                     20.0     24.1     24.0     21.2     20.3
T-LASSO                    17.1     26.3     23.1     20.8     23.8
T-Stepwise                 27.1     23.8     25.9     21.9     23.9
T-ENET (lambda2 0.5)       23.4     21.3     25.2     20.8     19.8
T-Stagewise                17.1     24.7     25.5     21.7     25.2
T-OMP                      19.6     24.9     23.0     21.9     23.0
T-GP                       27.2     26.5     23.9     23.5     24.8
T-ACGP                     24.4     24.3     22.9     24.9     21.2
T-MP                       23.1     17.6     29.4     26.9     26.9
T-NCGMP                    20.7     25.3     27.6     29.3     26.8
T-OLS                      18.2     25.2     26.5     22.2     23.5
T-AFS (rho 0.1)            21.4     23.1     22.0     23.0     22.3
T-AFS (rho 0.3)            25.6     23.7     21.0     22.8     21.8
T-AFS (rho 0.5)            16.5     19.9     23.6     23.0     23.2
T-AFS (rho 1)              24.9     24.8     23.6     20.6     22.7

Failed solver runs: 0
Wall time: 28.8 s
```

A warm start from $T = 10$ to 11 costs about 1/23 of a fresh run to 11 for most solvers once $L \ge 2p$, with ratios
of 19.8 to 26.5, and 1/27 to 1/29 for T-MP and T-NCGMP from $L = 5p$ on, because their paths are longer. At $L = p$
and $2p$ the ratios of T-MP and T-NCGMP, 17.6 to 25.3, do not lie above those of the other solvers. A fresh run repeats
the whole path of about 21 to 37 steps, while the warm start adds only the steps between the tenth and the eleventh
dummy, on average $1 + (p - s)/(L + 1)$, about two at $L = p$ and one at $L = 20p$. This longer warm start fits the
lower ratios of most solvers at $L = p$, 21.7 on average against 23.2 from $L = 2p$ on.

### Python and C++ times

Both demos run the same C++ solvers on data with the same distribution, and their wall times of 28.8 s and 29.3 s
agree within 2%. The median steps to $T = 10$ agree within one step from $L = 5p$ on, within two at $L = 2p$ and within
three at $L = p$, where T-MP and T-NCGMP take 36 steps against 39 in C++. From $L = 2p$ on, the median times to
$T = 10$ lie between 18% below and 20% above the C++ medians, with a mean factor of 0.95 to 1.01 over the solvers and
a mean gap $|P - C|$ of 4% to 9% of the C++ median. At $L = p$ the Python medians are higher for 14 of the 15
solvers, with a mean factor of 1.37 and up to 8.2 ms more (T-ENET). This also lifts the time per step of the OMP
family apart from T-OLS at $L = p$ to 0.33 to 0.43 ms against 0.20 to 0.29 ms in the C++ run. The extra of a few
milliseconds weighs most on the short paths at small $L$. Since the solvers are the same, it points to the Python side
of the runs, such as the calls through the binding, rather than to the algorithms.

---

## Figures

The first figure shows the time to $T$, the steps and the time per step against $L$ on log axes, one column per
library family. The middle row shows the steps falling with $L$, with T-MP and T-NCGMP above the rest of the OMP
family. The dashed line in the bottom row grows in proportion to $p + L$ from the median of the family at $L = p$.
Every solver runs nearly parallel to it, and T-ENET and T-OLS lie a nearly constant factor above their families.

![Runtime vs. the number of dummies for all T-solvers](simulation_results/plots/runtime_vs_dummies_mc25_runtime.png)

The second figure shows the ratio of a fresh run to $T + 1$ over the warm start from $T$ to $T + 1$. T-MP and T-NCGMP
lie above the other OMP solvers from $L = 5p$ on, while at $L = p$ and $2p$ the curves of all solvers scatter between
16.5 and 27.2.

![Gain of the warm start vs. the number of dummies](simulation_results/plots/runtime_vs_dummies_mc25_warm_start.png)

---

## Technical notes

- The runs share the memory bandwidth of the machine, and at $L = 20p$ every worker holds about 84 MB of data. The
  absolute times are therefore higher than in a run alone and serve for comparison only. T-MP and T-NCGMP follow the
  same path, and their median times to $T = 10$ differ by up to 19%, which marks the run-to-run noise of the medians
  over 25 runs. Their warm starts, which take 0.5 to 4.1 ms, differ by up to 19% as well.
- The nested dummy sets keep the comparison across $L$ tight, because a larger $L$ adds dummies to the same data
  instead of drawing new ones. `D_all[:, :factor * p]` is a contiguous view of the Fortran-ordered array, so the
  solvers read the first $L$ columns without a copy.
- The times come from `time.perf_counter()` around the calls into the binding, so they include the Python side of each
  call and of the construction.
- NumPy's PCG64 draws the data, so the steps and times differ from the C++ run in detail, while the settings, the seeds
  and the console format are the same.
