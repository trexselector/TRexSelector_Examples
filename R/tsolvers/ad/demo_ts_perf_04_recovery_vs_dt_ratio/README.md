# Demo: Support Recovery of the T-Solvers vs. the Ratio n/(s log p) (R)

## Purpose

This demo measures how many observations the demo T-solvers need to recover the true support. It counts a run as an
exact recovery when the first $s$ distinct variables that enter the path are the $s$ true ones, so a null variable or
a dummy among them is a miss. Part 1 plots this probability against $n/(s \log p)$ for several $p$, and curves that
fall onto each other confirm that $n$ has to grow like $s \log p$. Part 2 draws the Donoho–Tanner diagram over $n/p$
and $s/n$ for three solvers. The demo mirrors the
[C++ demo](../../../../cpp/tsolvers/ad/demo_ts_perf_04_recovery_vs_dt_ratio/README.md) and the
[Python demo](../../../../Python/tsolvers/ad/demo_ts_perf_04_recovery_vs_dt_ratio/README.md) with the same settings,
seeds and console format, while R draws the supports and the data, so the numbers differ from both runs.

---

## Setup

- independent standard normal predictors and $L = p$ standard normal dummies,
- coefficients equal to 3 on a fixed random support and noise standard deviation about 1,
- every solver runs to the first dummy ($T = 1$), which also gives the true positive rate (TPR) and the false
  discovery rate (FDR) of that selection,
- 500 Monte Carlo runs in the full setting.

**Part 1** uses $p \in \lbrace 250, 500, 1{,}000, 2{,}000, 5{,}000 \rbrace$ and $s = 10$, with

```math
n = \operatorname{round}\!\left(c \cdot s \ln p\right), \qquad c \in \lbrace 0.25, 0.5, 1, 1.5, 2, 3, 4 \rbrace,
```

so $n$ runs from 14 to 341. All 15 solver configurations of
[demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) run on the same data.

**Part 2** uses $p = 400$ and the grid $n/p, s/n \in \lbrace 0.05, 0.10, \dots, 1 \rbrace$, so $n$ runs from 20 to
400 and every $s$ is a whole number. T-LARS, T-OMP and T-AFS ($\rho = 0.3$) run in each of the 400 cells.

For every data set `reader_data()` of [`ts_perf_utils.R`](../../ts_perf_utils.R) centers and scales $\mathbf{X}$ and
$\mathbf{D}$ in place with `MLLpNormScaler` and centers $\mathbf{y}$ once, and the solvers run on it as precentered
readers with the seed of the run for their tie-breaking. The seeds are those of the C++ demo. Part 1 draws its support
for every $p$ with `set.seed(12345)` and `sort(sample.int(p, s))` and the data of run `mc` with the seed `1000 + mc`,
and Part 2 draws the support of cell `c` with `12345 + c` and its data with `3000000 + 400 * mc + c`. R's
Mersenne-Twister turns these seeds into the supports and into the data of `gen_synthetic_data()`, and all indices are
1-based.

---

## Running the demo

From the repository root, with the TRexSelector R package installed:

```bash
demo=R/tsolvers/ad/demo_ts_perf_04_recovery_vs_dt_ratio/demo_ts_perf_04_recovery_vs_dt_ratio.R
Rscript $demo                 # 500 runs, 6 workers, Parts 1 and 2
Rscript $demo 5 3             # 5 runs, 3 workers
Rscript $demo 500 6 2         # Part 2 only
R/tsolvers/ad/demo_ts_perf_04_recovery_vs_dt_ratio/generate_plots.sh          # figures
```

The optional arguments are the number of runs, the number of worker processes and the parts to run. `run_parallel()`
of [`ts_perf_utils.R`](../../ts_perf_utils.R) spreads the tasks over R worker processes that
`parallel::makePSOCKcluster()` spawns, with no fork, and every worker sets the library to one thread with
`trex_set_num_threads(1L)`. Each solver therefore runs single-threaded inside its worker. Spawned workers run on
macOS, Linux and Windows alike and keep the thread setting, while the Open Multi-Processing (OpenMP) runtime resets the
thread count in a forked child, as the technical notes of [demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md)
explain.

- The recorded run with 25 runs on 6 workers of an Apple Silicon machine took 14.9 s for Part 1 and 12.0 s for
  Part 2, against 7.4 s and 13.9 s for the C++ demo and 4.8 s and 3.9 s for the Python one with the same 25 runs. R
  thus needs 2.0 times the C++ time in Part 1 and 0.86 times in Part 2, and 3.1 times the Python time in both parts.
  The solvers cost in R about what they cost in C++, as demo_ts_perf_01 shows, so the differences most likely come from
  the code around them, such as drawing and scaling the data of every task. This demo does not time the solvers and
  the drawing of the data on their own, so this reason is not proven.
- The result files carry the number of runs in their name (`recovery_vs_dt_ratio_mc25` and `phase_transition_mc25`
  for the recorded run, each as `.csv` and `.txt`), so a short test run does not overwrite the full one.
  `generate_plots.sh` draws the newest result files, `generate_plots.sh 5` those of a 5-run test and
  `generate_plots.sh <file.csv>` those of the run that wrote the file. It draws them with the ggplot2 module
  [`ts_plt_utils.R`](../../ts_plt_utils.R), and its `.pdf` files carry no creation date (`pdf(timestamp = FALSE)`), so
  a redraw of the same results gives the same bytes.

The output below is a reduced run with 25 runs on 6 workers on library commit f4424a5f (C++ 1.1.0, R 2.1.0, Python
1.1.0), while the full setting of the demo is 500 runs.

---

## Console walk-through

### Part 1: exact recovery vs. $n/(s \log p)$

The two extremes of the $p$ grid show the scaling, first $p = 250$:

```text
============================================================
T-Solver Performance: Recovery vs. n/(s log p)
============================================================
25 runs on 6 worker processes


============================================================
Part 1: Recovery vs. n/(s log p)
============================================================
p in {250, 500, 1000, 2000, 5000}, L = p, s = 10, n/(s log p) in {0.25, 0.5, 1, 1.5, 2, 3, 4}, T = 1
15 solvers, 25 runs

Exact recovery by the first s = 10 entries (%), p = 250
n/(s log p)               0.25     0.5       1     1.5       2       3       4
n                           14      28      55      83     110     166     221
------------------------------------------------------------------------------
T-LARS                     0.0     0.0     4.0     8.0    40.0    96.0   100.0
T-LASSO                    0.0     0.0     4.0     8.0    40.0    96.0   100.0
T-Stepwise                 0.0     0.0     8.0    84.0    96.0   100.0   100.0
T-ENET (lambda2 0.5)       0.0     0.0     0.0     0.0    16.0    68.0   100.0
T-Stagewise                0.0     0.0     4.0     8.0    40.0    96.0   100.0
T-OMP                      0.0     0.0     8.0    84.0    96.0   100.0   100.0
T-GP                       0.0     0.0     8.0    80.0    96.0   100.0   100.0
T-ACGP                     0.0     0.0     8.0    80.0    96.0   100.0   100.0
T-MP                       0.0     0.0     8.0    76.0    96.0   100.0   100.0
T-NCGMP                    0.0     0.0     8.0    76.0    96.0   100.0   100.0
T-OLS                      0.0     0.0     8.0    80.0    96.0   100.0   100.0
T-AFS (rho 0.1)            0.0     0.0     0.0     8.0    44.0    96.0   100.0
T-AFS (rho 0.3)            0.0     0.0     4.0    76.0    92.0   100.0   100.0
T-AFS (rho 0.5)            0.0     0.0    12.0    84.0    96.0   100.0   100.0
T-AFS (rho 1)              0.0     0.0     8.0    84.0    96.0   100.0   100.0
```

and then $p = 5{,}000$:

```text
Exact recovery by the first s = 10 entries (%), p = 5000
n/(s log p)               0.25     0.5       1     1.5       2       3       4
n                           21      43      85     128     170     256     341
------------------------------------------------------------------------------
T-LARS                     0.0     0.0     0.0    12.0    60.0   100.0   100.0
T-LASSO                    0.0     0.0     0.0    12.0    60.0   100.0   100.0
T-Stepwise                 0.0     0.0     0.0    88.0   100.0   100.0   100.0
T-ENET (lambda2 0.5)       0.0     0.0     0.0     0.0    16.0    80.0   100.0
T-Stagewise                0.0     0.0     0.0    12.0    60.0   100.0   100.0
T-OMP                      0.0     0.0     0.0    88.0   100.0   100.0   100.0
T-GP                       0.0     0.0     0.0    88.0    96.0   100.0   100.0
T-ACGP                     0.0     0.0     0.0    80.0   100.0   100.0   100.0
T-MP                       0.0     0.0     0.0    88.0    96.0   100.0   100.0
T-NCGMP                    0.0     0.0     0.0    88.0    96.0   100.0   100.0
T-OLS                      0.0     0.0     0.0    88.0    96.0   100.0   100.0
T-AFS (rho 0.1)            0.0     0.0     0.0    24.0    72.0   100.0   100.0
T-AFS (rho 0.3)            0.0     0.0    12.0    84.0   100.0   100.0   100.0
T-AFS (rho 0.5)            0.0     0.0    20.0    84.0   100.0   100.0   100.0
T-AFS (rho 1)              0.0     0.0     0.0    88.0   100.0   100.0   100.0
```

From $p = 250$ to $p = 5{,}000$ the number of variables grows 20-fold, and at the same $n/(s \log p)$ the recoveries
of the five $p$ lie within 24 percentage points of each other. Only T-AFS ($\rho = 0.1$) moves more at 2, from 44% at
$p = 250$ to 72% at $p = 500$, $2{,}000$ and $5{,}000$. With 25 runs a recovery near 50% has a standard error of 10
percentage points, so the curves of the five $p$ fall onto each other up to the Monte Carlo error, and $n$ has to grow
like $s \log p$. The solvers fall into two groups. The orthogonal matching pursuit (OMP) family, T-Stepwise and T-AFS
with $\rho \ge 0.3$ recover the support in 64% to 88% of the runs at $n/(s \log p) = 1.5$ and in at least 92% at 2.
T-LARS, T-LASSO, T-Stagewise and T-AFS with $\rho = 0.1$ need about 1.5 times as many observations and reach 40% to
72% at 2. Their steep rise between 1.5 and 3 brackets the $s$-step bound of Donoho and Tsaig (2008), by which least
angle regression (LARS) recovers the support in its first $s$ steps once $n > 2 s \ln N$ with $N = p + L$ columns,
which is $n/(s \log p) > 2.16$ to $2.25$ here. T-ENET needs the most observations and recovers the support in 68% to
88% of the runs at 3.

T-AFS moves between the two groups. With $\rho = 0.1$ it takes small steps and follows T-LARS, ahead of it at 2 for
every $p$, and with $\rho = 1$ it takes full steps and equals T-OMP. T-OMP, T-Stepwise and T-AFS ($\rho = 1$) show the
same rows, and so do T-MP and T-NCGMP, as the shared paths of the
[C++ T-solver README](../../../../cpp/tsolvers/README.md) predict. T-OLS follows a selection rule of its own and differs
from T-OMP by up to 8.0 percentage points in exact recovery. T-LARS, T-LASSO and T-Stagewise also agree in every
exact-recovery entry, because they share the path up to the first drop, and their TPR and FDR differ by at most 0.8
percentage points.

The dummies double the number of columns. Since $\ln(2p)/\ln p$ falls from 1.13 at $p = 250$ to 1.08 at
$p = 5{,}000$, a fixed $n/(s \log p)$ gives slightly more observations per $s \ln N$ at larger $p$, which predicts a
small rise of the recovery with $p$. The 25 runs do not resolve it, and T-OMP at 1.5, for instance, reads 84%, 88%,
80%, 84% and 88% from $p = 250$ to $p = 5{,}000$. The C++ and Python runs show the same groups and identities. Over the
1,575 entries of the three measures, the R entries differ from the C++ ones by 3.3 percentage points on average and
from the Python ones by 3.4. The largest gaps sit in the FDR at 0.5, where a single run has a share of false
discoveries close to 0 or 1, with at most 33.3 percentage points against C++ and 26.5 against Python. One entry lies
3.15 standard errors from the C++ one and none more than 2.82 from the Python one. Among that many entries this fits
the Monte Carlo error, so the three runs agree up to the data that each of them draws.

### Part 1: TPR and FDR at the first dummy

```text
TPR at T = 1 (%), p = 1000
n/(s log p)               0.25     0.5       1     1.5       2       3       4
n                           17      35      69     104     138     207     276
------------------------------------------------------------------------------
T-LARS                     1.6     8.8    24.4    68.8    92.4    98.8   100.0
T-LASSO                    1.6     8.8    24.4    68.8    92.4    98.8   100.0
T-Stepwise                 0.8     5.6    35.6    94.0   100.0   100.0   100.0
T-ENET (lambda2 0.5)       2.0     8.0    20.8    54.0    80.0    95.6   100.0
T-Stagewise                1.6     8.8    24.4    68.8    92.4    98.8   100.0
T-OMP                      0.8     5.6    35.6    94.0   100.0   100.0   100.0
T-GP                       0.8     5.6    37.2    94.0   100.0   100.0   100.0
T-ACGP                     0.8     5.6    34.8    96.8   100.0   100.0   100.0
T-MP                       0.8     5.6    38.0    94.0   100.0   100.0   100.0
T-NCGMP                    0.8     5.6    38.0    94.0   100.0   100.0   100.0
T-OLS                      0.8     5.6    43.6    92.8   100.0   100.0   100.0
T-AFS (rho 0.1)            2.0     9.2    26.0    78.0    96.0   100.0   100.0
T-AFS (rho 0.3)            2.4     7.6    29.2    93.6   100.0   100.0   100.0
T-AFS (rho 0.5)            1.6     6.8    40.0    96.4   100.0   100.0   100.0
T-AFS (rho 1)              0.8     5.6    35.6    94.0   100.0   100.0   100.0

FDR at T = 1 (%), p = 1000
n/(s log p)               0.25     0.5       1     1.5       2       3       4
n                           17      35      69     104     138     207     276
------------------------------------------------------------------------------
T-LARS                    56.7    53.5    19.8     9.1     6.2     4.5    11.6
T-LASSO                   56.7    53.5    19.8     9.1     5.9     4.5    11.6
T-Stepwise                61.0    54.9    24.1     8.5     7.6     6.1     6.3
T-ENET (lambda2 0.5)      54.0    53.8    18.5    12.2     9.9     6.7     5.9
T-Stagewise               56.7    53.5    19.8     9.1     6.0     4.5    11.6
T-OMP                     61.0    54.9    24.1     8.5     7.6     6.1     6.3
T-GP                      61.7    55.5    24.5     9.5     5.9     5.1     6.9
T-ACGP                    61.0    54.9    24.3     6.8     7.0     5.7     7.1
T-MP                      61.7    55.7    28.3     8.0     8.6     3.0     7.5
T-NCGMP                   61.7    55.7    28.3     8.0     8.6     3.0     7.5
T-OLS                     60.0    56.4    23.0     8.6     6.1     6.1     6.6
T-AFS (rho 0.1)           54.7    52.4    19.4    10.4     9.4     8.4     6.2
T-AFS (rho 0.3)           53.0    52.9    16.5     8.1     9.1     8.1    11.8
T-AFS (rho 0.5)           56.5    56.2    21.4     7.4     9.0     8.0     8.9
T-AFS (rho 1)             61.0    54.9    24.1     8.5     7.6     6.1     6.3
```

The TPR at the first dummy follows the same two groups. At $n/(s \log p) = 1.5$ the OMP family finds about 94% of the
true variables and T-LARS about 69%, and from 3 on every solver finds at least 95.6% at $p = 1{,}000$. Once the true
variables come first, the FDR of every solver at $p = 1{,}000$ lies between 3.0% and 11.8% in the columns 3 and 4,
6.9% on average, which the exchangeability of null variables and dummies from
[demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) predicts. Null variables and dummies are
about equally many ($p - s = 990$ and $L = 1{,}000$), so $V$ null variables enter before the first dummy with
probability about $(1/2)^{V+1}$, and

```math
\mathrm{FDR} \approx \sum_{k \ge 1} \left(\tfrac{1}{2}\right)^{k+1} \frac{k}{k + s} = 7.8\,\% \qquad (s = 10).
```

Over all five $p$ the columns 3 and 4 average an FDR of 7.1%, close to this value. With too few observations the true
variables rarely enter, and the FDR at 0.25 averages 55.7% over all $p$ and solvers. The first entry is then a dummy
in about half of the runs, which leaves an empty selection, and a null variable in the other half. The share of false
discoveries of a single run is then close to 0 or 1, so 25 runs leave a standard error of about 10 percentage points,
and the single entries at 0.25 spread from 47.9% to 61.7% (53.0% to 61.7% at $p = 1{,}000$). The console then prints
the tables for $p = 2{,}000$ and $5{,}000$, which `recovery_vs_dt_ratio_mc25.txt` also holds, and Part 1 ends with no
failed solver run:

```text
Failed solver runs: 0
Wall time: 14.9 s
```

### Part 2: the Donoho–Tanner diagram

Each table lists the exact recovery in percent, with $s/n$ falling from the top row to the bottom one and $n/p$ growing
from left to right. The rows with $s/n \ge 0.30$ are zero in all three tables.

```text
============================================================
Part 2: Donoho-Tanner phase transition
============================================================
p = 400, L = p, n/p and s/n in {0.05, 0.10, ..., 1}, T = 1
T-LARS, T-OMP and T-AFS (rho 0.3), 25 runs per cell

Exact recovery by the first s entries (%), T-LARS
 s/n \ n/p 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.00
--------------------------------------------------------------------------------------------------------------
      1.00    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.95    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.90    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.85    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.80    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.75    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.70    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.65    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.60    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.55    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.50    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.45    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.40    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.35    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.30    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.25    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.20    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.15    4    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.10   60   24   36   40   32   16   20   24   20   32   12   24   20   20   40   12   24   28    4   16
      0.05  100   96  100  100   96   96  100  100  100   88   96  100  100   96  100  100  100  100   92  100

Exact recovery by the first s entries (%), T-OMP
 s/n \ n/p 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.00
--------------------------------------------------------------------------------------------------------------
      1.00    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.95    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.90    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.85    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.80    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.75    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.70    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.65    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.60    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.55    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.50    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.45    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.40    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.35    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.30    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.25    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.20    4    0    4    0    0    0    8    4    0    0    0    4    0    8    0    0    0    4    4    4
      0.15   44   20   24   28   36   28   32   36   44   52   36   24   28   40   28   36   60   40   60   44
      0.10   76   80   92   92   84  100   92   92   92   88  100   88   88   92   96  100  100  100   84   92
      0.05  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100

Exact recovery by the first s entries (%), T-AFS (rho 0.3)
 s/n \ n/p 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.00
--------------------------------------------------------------------------------------------------------------
      1.00    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.95    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.90    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.85    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.80    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.75    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.70    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.65    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.60    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.55    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.50    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.45    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.40    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.35    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.30    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.25    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.20    4    0    4    0    0    0    0    0    0    0    0    0    0    0    8    0    0    4    4    0
      0.15    8    0   20   16   12   36   28   28   36   36   44   52   16   32   32    8   40   24   28   28
      0.10   64   64   72   88   80   80   96   96   92   88   96   92   92  100   96   96   92   96   92   80
      0.05  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100

Failed solver runs: 0
Wall time: 12.0 s
```

T-LARS recovers the support in 88% to 100% of the runs at $s/n = 0.05$ over the whole range of $n/p$, in 4% to 60% at
0.10 and in 4% or less above. Its edge lies at $s/n \approx 0.08$ to $0.09$ from $n/p = 0.10$ on, right at the
$s$-step bound $1/(2 \ln N) = 0.075$ for $N = p + L = 800$ columns. T-OMP reaches further, with 76% to 100% at
$s/n = 0.10$ and 20% to 60% at 0.15. T-AFS ($\rho = 0.3$) reaches 64% to 100% at $s/n = 0.10$ and 0% to 52% at 0.15.
The R diagram differs from the C++ one by at most 36 percentage points in a cell and from the Python one by at most
44, both for T-AFS at $n/p = 0.80$ and $s/n = 0.15$, where R reads 8%. That is 3.1 and 3.8 standard errors, single
outliers among the 180 cells of the rows $s/n = 0.10$ to $0.20$, and the mean 50% edges of the three runs lie within
about 0.004 of each other in $s/n$.

The edges of T-LARS and T-OMP are nearly flat in $n/p$, and the edge of T-AFS rises from $s/n \approx 0.11$ at
$n/p \le 0.10$ to about the one of T-OMP at $n/p = 0.30$. A flat edge sits at a fixed $s/n$ and thus at a fixed
$n/(s \ln N)$, the scaling of Part 1. The edges also agree with Part 1 in numbers. At $p = 400$ the 50% edge of T-LARS
at $s/n \approx 0.08$ means $n/(s \log p) \approx 2.1$, and the edge of T-OMP at 0.13 to 0.14 means 1.2 to 1.3. The
two solvers cross 50% in Part 1 near these values, at 1.8 to 2.2 and at about 1.3. All edges lie far below the
$\ell_1$ phase transition of Donoho and Tanner, which reaches $s/n = 0.39$ at $n/p = 1$. That curve marks where the
$\ell_1$ solution at the end of a noiseless path equals the true coefficients, while exact recovery here asks that no
wrong variable enters before the $s$ true ones.

---

## Figures

The first three figures show exact recovery, TPR and FDR at the first dummy against $n/(s \log p)$, one panel per
solver with the families in the rows and one curve per $p$. Every configuration reached the first dummy in every run,
so the figures carry no open markers.

![Exact recovery vs. n/(s log p) for all T-solvers](simulation_results/plots/recovery_vs_dt_ratio_mc25_exact.png)

![TPR at the first dummy vs. n/(s log p)](simulation_results/plots/recovery_vs_dt_ratio_mc25_tpr.png)

![FDR at the first dummy vs. n/(s log p)](simulation_results/plots/recovery_vs_dt_ratio_mc25_fdr.png)

The fourth figure shows the Donoho–Tanner diagram of Part 2 with the 50% contour of every solver. The dashed curve is
the noiseless $\ell_1$ phase transition for $N = p + L$ columns, computed from the statistical dimension of the
$\ell_1$ descent cone (Amelunxen, Lotz, McCoy and Tropp, 2014). The dotted line is the $s$-step bound
$s/n = 1/(2 \ln N)$.

![Donoho-Tanner diagram of T-LARS, T-OMP and T-AFS](simulation_results/plots/phase_transition_mc25.png)

---

## Technical notes

- A variable counts once among the first $s$ entries, also when T-MP selects it again or T-LASSO lets it enter
  again after a drop. `first_entries_exact()` reads the signed 1-based codes of `get_actions()`, where a negative code
  is a drop.
- The noise standard deviation stays at about 1 for every $s$, because the demo sets the signal-to-noise ratio of the
  data generator to $9s$, the signal variance of $s$ coefficients equal to 3. `gen_synthetic_data()` divides the
  variance of the drawn signal by this ratio.
- Part 1 draws its support once per $p$, and Part 2 once per cell. With independent standard normal predictors the
  place of the support does not matter.
- `run_parallel()` starts the 6 workers once per part, and every worker loads TRexSelector and calls
  `trex_set_num_threads(1L)`, so the 6 workers share 6 cores with single-threaded solvers. `parallel::parLapplyLB()`
  hands the tasks to the free workers. Part 1 sends its tasks, one per configuration and run (875 at 25 runs, 17,500
  at 500), one at a time, and Part 2 sends its tasks, one per run and cell (10,000 at 25 runs, 200,000 at 500), in
  chunks of 64, so fewer messages pass between the parent and the workers.
- References: D. L. Donoho and Y. Tsaig, *Fast solution of ℓ1-norm minimization problems when the solution may
  be sparse*, IEEE Transactions on Information Theory 54(11), 2008. D. Amelunxen, M. Lotz, M. B. McCoy and
  J. A. Tropp, *Living on the edge: phase transitions in convex programs with random data*, Information and
  Inference 3(3), 2014.
