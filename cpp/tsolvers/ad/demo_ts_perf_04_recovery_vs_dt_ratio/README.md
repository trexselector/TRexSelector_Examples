# Demo: Support Recovery of the T-Solvers vs. the Ratio n/(s log p)

## Purpose

This demo measures how many observations the demo T-solvers need to recover the true support. It counts a run as an
exact recovery when the first $s$ distinct variables that enter the path are the $s$ true ones, so a null variable or
a dummy among them is a miss. Part 1 plots this probability against $n/(s \log p)$ for several $p$, and curves that
fall onto each other confirm that $n$ has to grow like $s \log p$. Part 2 draws the Donoho–Tanner diagram over $n/p$
and $s/n$ for three solvers.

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

For every data set the demo centers and scales $\mathbf{X}$ and $\mathbf{D}$ and centers $\mathbf{y}$ once, and the
solvers run on it as precentered readers with the seed of the run for their tie-breaking.

---

## Running the demo

From the repository root, after `cmake --preset release && cmake --build --preset release-build` in `cpp/`:

```bash
demo=cpp/build/release/bin/tsolvers/ad/demo_ts_perf_04_recovery_vs_dt_ratio/demo_ts_perf_04_recovery_vs_dt_ratio
$demo                 # 500 runs, 6 threads, Parts 1 and 2
$demo 5 3             # 5 runs, 3 threads
$demo 500 6 2         # Part 2 only
cpp/tsolvers/ad/demo_ts_perf_04_recovery_vs_dt_ratio/generate_plots.sh          # figures
```

- The optional arguments are the number of runs, the number of threads and the parts to run. The runs are spread over
  the threads, and each solver runs single-threaded inside its run.
- The recorded run with 25 runs on 6 threads of an Apple Silicon machine took 7.4 s for Part 1 and 13.9 s for Part 2.
- The result files carry the number of runs in their name (`recovery_vs_dt_ratio_mc25` and `phase_transition_mc25`
  for the recorded run, each as `.csv` and `.txt`), so a short test run does not overwrite the full one.
  `generate_plots.sh` draws the newest result files, `generate_plots.sh 5` those of a 5-run test and
  `generate_plots.sh <file.csv>` those of the run that wrote the file.

The output below is a reduced run with 25 runs on 6 threads on library commit f4424a5f (C++ 1.1.0, R 2.1.0, Python
1.1.0), while the full setting of the demo is 500 runs.

---

## Console walk-through

### Part 1: exact recovery vs. $n/(s \log p)$

The two extremes of the $p$ grid show the scaling:

```text
============================================================
Part 1: Recovery vs. n/(s log p)
============================================================
p in {250, 500, 1000, 2000, 5000}, L = p, s = 10, n/(s log p) in {0.25, 0.5, 1, 1.5, 2, 3, 4}, T = 1
15 solvers, 25 runs

Exact recovery by the first s = 10 entries (%), p = 250
n/(s log p)               0.25     0.5       1     1.5       2       3       4
n                           14      28      55      83     110     166     221
------------------------------------------------------------------------------
T-LARS                     0.0     0.0     0.0     8.0    36.0    96.0   100.0
T-LASSO                    0.0     0.0     0.0     8.0    36.0    96.0   100.0
T-Stepwise                 0.0     0.0    16.0    80.0   100.0   100.0   100.0
T-ENET (lambda2 0.5)       0.0     0.0     0.0     0.0    20.0    80.0   100.0
T-Stagewise                0.0     0.0     0.0     8.0    36.0    96.0   100.0
T-OMP                      0.0     0.0    16.0    80.0   100.0   100.0   100.0
T-GP                       0.0     0.0    20.0    80.0   100.0   100.0   100.0
T-ACGP                     0.0     0.0    20.0    72.0   100.0   100.0   100.0
T-MP                       0.0     0.0     8.0    72.0   100.0   100.0   100.0
T-NCGMP                    0.0     0.0     8.0    72.0   100.0   100.0   100.0
T-OLS                      0.0     0.0    16.0    84.0   100.0   100.0   100.0
T-AFS (rho 0.1)            0.0     0.0     0.0    12.0    52.0    96.0   100.0
T-AFS (rho 0.3)            0.0     0.0     8.0    64.0   100.0   100.0   100.0
T-AFS (rho 0.5)            0.0     0.0    16.0    72.0   100.0   100.0   100.0
T-AFS (rho 1)              0.0     0.0    16.0    80.0   100.0   100.0   100.0

Exact recovery by the first s = 10 entries (%), p = 5000
n/(s log p)               0.25     0.5       1     1.5       2       3       4
n                           21      43      85     128     170     256     341
------------------------------------------------------------------------------
T-LARS                     0.0     0.0     0.0     0.0    60.0   100.0   100.0
T-LASSO                    0.0     0.0     0.0     0.0    60.0   100.0   100.0
T-Stepwise                 0.0     0.0     4.0    80.0   100.0   100.0   100.0
T-ENET (lambda2 0.5)       0.0     0.0     0.0     0.0    20.0    80.0   100.0
T-Stagewise                0.0     0.0     0.0     0.0    60.0   100.0   100.0
T-OMP                      0.0     0.0     4.0    80.0   100.0   100.0   100.0
T-GP                       0.0     0.0     8.0    84.0   100.0   100.0   100.0
T-ACGP                     0.0     0.0     8.0    84.0   100.0   100.0   100.0
T-MP                       0.0     0.0     4.0    84.0   100.0   100.0   100.0
T-NCGMP                    0.0     0.0     4.0    84.0   100.0   100.0   100.0
T-OLS                      0.0     0.0     8.0    76.0   100.0   100.0   100.0
T-AFS (rho 0.1)            0.0     0.0     0.0    16.0    76.0    96.0   100.0
T-AFS (rho 0.3)            0.0     0.0     8.0    72.0   100.0   100.0   100.0
T-AFS (rho 0.5)            0.0     0.0    12.0    84.0   100.0   100.0   100.0
T-AFS (rho 1)              0.0     0.0     4.0    80.0   100.0   100.0   100.0
```

From $p = 250$ to $p = 5{,}000$ the number of variables grows 20-fold, and at the same $n/(s \log p)$ the recoveries
of the five $p$ lie within 32 percentage points of each other. With 25 runs a recovery
near 50% has a standard error of 10 percentage points, so the curves of the five $p$ fall onto each other up to the
Monte Carlo error, and $n$ has to grow like $s \log p$. The solvers fall into two groups. The orthogonal matching
pursuit (OMP) family, T-Stepwise and T-AFS with $\rho \ge 0.3$ recover the support in 64% to 100% of the runs at
$n/(s \log p) = 1.5$ and in at least 92% at 2. T-LARS, T-LASSO, T-Stagewise and T-AFS with $\rho = 0.1$ need about
1.5 times as many observations and cross 50% near 2, with 36% to 76% there. Their steep rise between 1.5 and 3
brackets the $s$-step bound of Donoho and Tsaig (2008), by which least-angle regression (LARS) recovers the support
in its first $s$ steps once $n > 2 s \ln N$ with $N = p + L$ columns, which is $n/(s \log p) > 2.16$ to $2.25$ here.
T-ENET needs the most observations and recovers the support in 76% to 80% of the runs at 3.

T-AFS moves between the two groups. With $\rho = 0.1$ it takes small steps and follows T-LARS, and with $\rho = 1$ it
takes full steps and equals T-OMP. T-OMP, T-Stepwise and T-AFS ($\rho = 1$) show the same rows, and so do T-MP and
T-NCGMP, as the identities in the [folder README](../../README.md) predict. T-LARS, T-LASSO and T-Stagewise also agree
in every exact-recovery entry, because they share the path up to the first drop, and their TPR and FDR differ by at
most 0.7 percentage points.

The dummies double the number of columns. Since $\ln(2p)/\ln p$ falls from 1.13 at $p = 250$ to 1.08 at
$p = 5{,}000$, a fixed $n/(s \log p)$ gives slightly more observations per $s \ln N$ at larger $p$, which predicts a
small rise of the recovery with $p$. The 25 runs do not resolve it, and T-OMP at 1.5, for instance, reads 80%, 72%,
76%, 100% and 80% from $p = 250$ to $p = 5{,}000$.

### Part 1: TPR and FDR at the first dummy

```text
TPR at T = 1 (%), p = 1000
n/(s log p)               0.25     0.5       1     1.5       2       3       4
n                           17      35      69     104     138     207     276
------------------------------------------------------------------------------
T-LARS                     2.4     4.8    20.0    61.2    83.6   100.0   100.0
T-LASSO                    2.4     4.8    20.0    61.2    83.6   100.0   100.0
T-Stepwise                 2.0     3.2    32.0    93.6   100.0   100.0   100.0
T-ENET (lambda2 0.5)       3.2     5.6    18.8    52.8    77.2    96.8   100.0
T-Stagewise                2.4     4.8    20.0    61.2    83.6   100.0   100.0
T-OMP                      2.0     3.2    32.0    93.6   100.0   100.0   100.0
T-GP                       2.0     3.2    31.2    94.0   100.0   100.0   100.0
T-ACGP                     2.0     3.2    31.2    90.8   100.0   100.0   100.0
T-MP                       2.0     3.6    27.6    88.8   100.0   100.0   100.0
T-NCGMP                    2.0     3.6    27.6    88.8   100.0   100.0   100.0
T-OLS                      2.0     3.2    32.0    93.2   100.0   100.0   100.0
T-AFS (rho 0.1)            2.8     4.4    22.0    70.8    86.0   100.0   100.0
T-AFS (rho 0.3)            1.6     4.4    26.0    89.2   100.0   100.0   100.0
T-AFS (rho 0.5)            1.6     4.0    24.0    91.2   100.0   100.0   100.0
T-AFS (rho 1)              2.0     3.2    32.0    93.6   100.0   100.0   100.0

FDR at T = 1 (%), p = 1000
n/(s log p)               0.25     0.5       1     1.5       2       3       4
n                           17      35      69     104     138     207     276
------------------------------------------------------------------------------
T-LARS                    57.3    45.1    23.2    13.3    13.3     4.5     6.7
T-LASSO                   57.3    45.1    23.2    13.2    13.3     4.5     6.7
T-Stepwise                59.5    47.0    25.3     8.3    10.3     7.6     9.6
T-ENET (lambda2 0.5)      56.5    41.7    21.5    15.0    11.2     7.6     6.1
T-Stagewise               57.3    45.1    23.2    13.0    13.3     4.5     6.7
T-OMP                     59.5    47.0    25.3     8.3    10.3     7.6     9.6
T-GP                      59.5    48.3    26.2    10.6     7.4     9.0     9.4
T-ACGP                    59.4    47.0    24.1    10.0     8.7     7.8     9.2
T-MP                      59.3    48.2    24.8     9.8     5.9     6.4     6.3
T-NCGMP                   59.3    48.2    24.8     9.8     5.9     6.4     6.3
T-OLS                     59.0    47.2    24.1     8.6     8.6     6.8    10.0
T-AFS (rho 0.1)           57.3    45.7    22.6    12.9     7.5     7.8     5.2
T-AFS (rho 0.3)           60.7    44.2    12.7     7.9     8.6     4.4     4.9
T-AFS (rho 0.5)           62.3    49.7    16.8     6.6     9.6     8.3     9.5
T-AFS (rho 1)             59.5    47.0    25.3     8.3    10.3     7.6     9.6

Failed solver runs: 0
Wall time: 7.4 s
```

The TPR at the first dummy follows the same two groups. At $n/(s \log p) = 1.5$ the OMP family finds about 92% of the
true variables and T-LARS about 61%, and from 3 on every solver finds at least 96.8% at $p = 1{,}000$. Once the true
variables come first, the FDR of every solver at $p = 1{,}000$ lies between 4.4% and 10.0% in the columns 3 and 4,
7.2% on average, which the exchangeability of null variables and dummies from
[demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) predicts. Null variables and dummies are about equally
many ($p - s = 990$ and $L = 1{,}000$), so $V$ null variables enter before the first dummy with probability about
$(1/2)^{V+1}$, and

```math
\mathrm{FDR} \approx \sum_{k \ge 1} \left(\tfrac{1}{2}\right)^{k+1} \frac{k}{k + s} = 7.8\,\% \qquad (s = 10).
```

Over all five $p$ the columns 3 and 4 average an FDR of 8.0%, close to this value. With too few observations the true
variables rarely enter, and the FDR at 0.25 averages 49.3% over all $p$ and solvers. The first entry is then a dummy
in about half of the runs, which leaves an empty selection, and a null variable in the other half. The share of false
discoveries of a single run is then close to 0 or 1, so 25 runs leave a standard error of about 10 percentage points,
and the single entries at 0.25 spread from 38.0% to 64.0%.

### Part 2: the Donoho–Tanner diagram

The rows with $s/n \ge 0.30$ are zero in all three tables and are left out here:

```text
============================================================
Part 2: Donoho-Tanner phase transition
============================================================
p = 400, L = p, n/p and s/n in {0.05, 0.10, ..., 1}, T = 1
T-LARS, T-OMP and T-AFS (rho 0.3), 25 runs per cell

Exact recovery by the first s entries (%), T-LARS
 s/n \ n/p 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.00
--------------------------------------------------------------------------------------------------------------
      0.25    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.20    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.15    8    0    4    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.10   44   12   20   28   32    8   12   20   16    8   12   20   20   16   16   16    4   16    8    8
      0.05  100  100  100   96   96   96   96  100  100   96  100  100  100  100  100  100   96   96  100  100

Exact recovery by the first s entries (%), T-OMP
 s/n \ n/p 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.00
--------------------------------------------------------------------------------------------------------------
      0.25    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.20    8    4    4    4    4    4    0    0    0    0    4    0    0    0    0    4    4    0    4    0
      0.15   28   20   40   20   36   36   44   48   44   28   48   32   44   32   44   40   44   56   48   40
      0.10   68   80   88   84   84   96   92   92  100  100   92   92   92   92  100  100   88   96   92   96
      0.05  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100

Exact recovery by the first s entries (%), T-AFS (rho 0.3)
 s/n \ n/p 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.00
--------------------------------------------------------------------------------------------------------------
      0.25    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
      0.20    0    0    0    4    0    0    0    0    0    0    0    0    0    0    0    4    0    0    0    8
      0.15   12    8   28   16   32   32   52   24   28   28   52   44   24   44   28   44   44   40   40   28
      0.10   52   52   72   72   92   84   92   92   96   96   80  100   96   96  100   92   84   92   92  100
      0.05  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100  100

Failed solver runs: 0
Wall time: 13.9 s
```

T-LARS recovers the support in at least 96% of the runs at $s/n = 0.05$ over the whole range of $n/p$, in 4% to 44%
at 0.10 and in 8% or less above. Its edge lies at $s/n \approx 0.08$, right at the $s$-step bound
$1/(2 \ln N) = 0.075$ for $N = p + L = 800$ columns. T-OMP reaches further, with 68% to 100% at $s/n = 0.10$ and 20% to
56% at 0.15, and the edge of T-AFS ($\rho = 0.3$) is close to the one of T-OMP from $n/p = 0.25$ on and lower below.

The edges of T-LARS and T-OMP are nearly flat in $n/p$, and the edge of T-AFS rises from $s/n \approx 0.10$ at
$n/p \le 0.10$ to the level of T-OMP at $n/p = 0.25$. A flat edge sits at a fixed $s/n$ and thus at a fixed
$n/(s \ln N)$, the scaling of Part 1. The edges also agree with Part 1 in numbers. At $p = 400$ the 50% edge of T-LARS
at $s/n \approx 0.08$ means $n/(s \log p) \approx 2.1$, and the edge of T-OMP at about 0.14 means about 1.2. In Part 1
the two solvers cross 50% at 1.9 to 2.2 and at 1.2 to 1.3. All edges lie far below the $\ell_1$ phase transition of
Donoho and Tanner, which reaches $s/n = 0.39$ at $n/p = 1$. That curve marks where the $\ell_1$ solution at the end of
a noiseless path equals the true coefficients, while exact recovery here asks that no wrong variable enters before
the $s$ true ones.

---

## Figures

The first three figures show exact recovery, TPR and FDR at the first dummy against $n/(s \log p)$, one panel per
solver with the families in the rows and one curve per $p$. Every configuration reached the first dummy in every
run, so the figures carry no open markers.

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
  again after a drop.
- The noise standard deviation stays at 1 for every $s$, because the demo sets the signal-to-noise ratio of the data
  generator to $9s$, the signal variance of $s$ coefficients equal to 3.
- Part 1 draws its support once per $p$, and Part 2 once per cell. With independent standard normal predictors the
  place of the support does not matter.
- References: D. L. Donoho and Y. Tsaig, *Fast solution of ℓ1-norm minimization problems when the solution may
  be sparse*, IEEE Transactions on Information Theory 54(11), 2008. D. Amelunxen, M. Lotz, M. B. McCoy and
  J. A. Tropp, *Living on the edge: phase transitions in convex programs with random data*, Information and
  Inference 3(3), 2014.
