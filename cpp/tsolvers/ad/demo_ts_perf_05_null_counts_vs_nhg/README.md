# Demo: Null Variables of the T-Solvers vs. the Negative Hypergeometric Distribution

## Purpose

The false discovery rate (FDR) estimate of the Terminating-Random Experiments (T-Rex) selector rests on the number of
null variables that enter a solution path before it is terminated. When the null variables and the dummies are
exchangeable, a terminated path draws them like a sample without replacement, and the number $V$ of null variables that
enter before the $T$-th dummy follows the negative hypergeometric (NHG) distribution

```math
P(V = v) = \frac{\binom{v + T - 1}{v} \binom{p_0 + L - v - T}{p_0 - v}}{\binom{p_0 + L}{p_0}},
\qquad v = 0, \ldots, p_0, \qquad \mathbb{E}[V] = \frac{T \, p_0}{L + 1},
```

with $p_0$ null variables and $L$ dummies. The supplement of the T-Rex paper verifies this for T-LARS in its
Figures 10 and 11. This demo repeats the verification for all 15 solver configurations of
[demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md) and checks two statements.

- **Corollary 2 and assumption A-I.** The number of null variables included in one random experiment at $T$ follows
  $\mathrm{NHG}(p_0 + L, p_0, T)$.
- **Assumption A-II.** The number $V_{T,L}(v)$ of null variables that the T-Rex selector selects at the voting level
  $v \in [0.5, 1)$ is stochastically dominated by the same NHG distribution.

---

## Setup

The setup is the one of the supplement.

- $n = 150$ observations and $p = 300$ independent standard normal predictors.
- $p_1 = 5$ coefficients equal to 1 on a fixed random support, so $p_0 = 295$ null variables.
- A signal-to-noise ratio (SNR) of 1, calibrated on the sample.
- $K = 20$ random experiments per run, each with $L = p = 300$ fresh standard normal dummies.
- Every solver runs to $T = 20$ included dummies in every experiment.
- 500 Monte Carlo (MC) runs.

For every data set the demo centers and scales $\mathbf{X}$ and the $K$ dummy matrices and centers $\mathbf{y}$ once,
and the solvers run on them as precentered readers, with a tie-breaking seed per run and experiment.

A variable counts as included in experiment $k$ when its coefficient is nonzero after the solver stopped, as in the
T-Rex selector. The relative occurrence of variable $j$ over the experiments and the selected set at the voting level
$v$ are

```math
\Phi_{T,L}(j) = \frac{1}{K} \sum_{k=1}^{K} \mathbb{1}\left[ j \in \mathcal{C}_{k,L}(T) \right],
\qquad \widehat{\mathcal{A}}(v) = \left\lbrace j : \Phi_{T,L}(j) > v \right\rbrace,
```

and $V_{T,L}(v)$ counts the null variables in $\widehat{\mathcal{A}}(v)$. The demo records it for $v \to 1$ (included
in all 20 experiments), $v = 0.75$ (in at least 16) and $v = 0.5$ (in at least 11).

With $p_0 = 295$, $L = 300$ and $T = 20$ the NHG mean is $20 \cdot 295 / 301 = 19.60$. The caption of Figure 10 in
the supplement computes it with $p_0 = 290$ as 19.27, which belongs to $p_1 = 10$.

---

## Running the demo

From the repository root, after `cmake --preset release && cmake --build --preset release-build` in `cpp/`:

```bash
demo=cpp/build/release/bin/tsolvers/ad/demo_ts_perf_05_null_counts_vs_nhg/demo_ts_perf_05_null_counts_vs_nhg
$demo                 # 500 runs, 6 threads
$demo 4 2             # 4 runs, 2 threads
cpp/tsolvers/ad/demo_ts_perf_05_null_counts_vs_nhg/generate_plots.sh          # figures
```

- The optional arguments are the number of runs and the number of threads. The runs are spread over the threads, and
  each solver runs single-threaded inside its run.
- The result files carry the number of runs in their name (`null_counts_vs_nhg_mc500.csv` and `.txt` for the full
  setting, `null_counts_vs_nhg_mc25` for the recorded run), so a short test run does not overwrite the full one.
  `generate_plots.sh` draws the newest result file and `generate_plots.sh 4` the one of a 4-run test, and the path of
  a result file as the first argument selects that file.

The console prints two tables.

- **Included null variables**, pooled over the runs and the experiments (20 counts per run and solver, so 10,000 in
  the full setting and 500 in the recorded run). The table lists the mean and the standard deviation next to those of
  the NHG, the Kolmogorov distance $D = \max_x \lvert \widehat{F}(x) - F_{\mathrm{NHG}}(x) \rvert$ and the share of
  the experiments that reached $T$ dummies.
- **Selected null variables** $V_{T,L}(v)$ over the runs. The table lists the mean per voting level and the largest
  excess $\max_x \left( F_{\mathrm{NHG}}(x) - \widehat F_v(x) \right)$ of the NHG cumulative distribution function
  (CDF) over the empirical one. An excess of zero means that the NHG dominates $V_{T,L}(v)$ at every value.

The comma-separated values (CSV) file lists the frequency of every count per solver and statistic (`included`,
`selected_v1`, `selected_v0.75` and `selected_v0.5`), together with $p_0$, $L$, $T$ and $K$, so the plotter computes
the NHG reference itself.

---

## Simulation Results

The output below is a reduced run with 25 runs on 6 threads on library commit f4424a5f (C++ 1.1.0, R 2.1.0, Python
1.1.0), while the full setting of the demo is 500 runs.

### Included null variables (Corollary 2 and A-I)

```text
Included null variables at T = 20 (pooled over runs and experiments)
solver                    mean      sd    KS D   reached
--------------------------------------------------------
NHG                      19.60    6.01
T-LARS                   18.70    5.29   0.087   100.0 %
T-LASSO                  18.71    5.28   0.083   100.0 %
T-Stepwise               19.73    6.26   0.026   100.0 %
T-ENET (lambda2 0.5)     18.66    5.32   0.084   100.0 %
T-Stagewise              18.63    5.25   0.081   100.0 %
T-OMP                    19.73    6.26   0.026   100.0 %
T-GP                     19.68    5.54   0.032   100.0 %
T-ACGP                   19.59    5.80   0.017   100.0 %
T-MP                     18.78    5.68   0.084   100.0 %
T-NCGMP                  18.78    5.68   0.084   100.0 %
T-OLS                    19.45    5.49   0.042   100.0 %
T-AFS (rho 0.1)          19.27    6.37   0.046   100.0 %
T-AFS (rho 0.3)          19.04    5.71   0.065   100.0 %
T-AFS (rho 0.5)          19.76    6.06   0.024   100.0 %
T-AFS (rho 1)            19.73    6.26   0.026   100.0 %
```

Every experiment reached $T = 20$ dummies. The means of the 15 configurations lie between 18.63 and 19.76 against
19.60, their standard deviations between 5.25 and 6.37 against 6.01, and their Kolmogorov distances between 0.017 and
0.087. The 5% critical value of the Kolmogorov test is 0.060 for 500 independent counts and 0.26 for 25. The 20 counts
of a run share the data and are dependent (see the technical notes), so the fitting reference lies between the two
values. Seven configurations exceed 0.060, namely T-LARS, T-LASSO, T-ENET, T-Stagewise, T-MP, T-NCGMP and T-AFS
($\rho = 0.3$), with means 0.6 to 1.0 below the NHG mean and standard deviations of 5.25 to 5.71. None of them comes
near 0.26. The quantile-quantile (Q-Q) plots follow the diagonal in the center for all configurations, while the
largest counts of T-LARS, T-LASSO, T-ENET and T-Stagewise stay below the NHG quantiles.

The solvers build their paths in very different ways, yet the counts of all of them stay close to the NHG at the
resolution of 25 runs, and the full setting gives the sharper check. The null variables and the dummies are independent
standard normal columns that are independent of $\mathbf{y}$, so a solver that treats all columns alike admits them in
random order relative to each other, as assumption A-I requires.

T-Stagewise stays close to T-LARS, with a mean of 18.63, a standard deviation of 5.25 and a distance of 0.081, against
18.70, 5.29 and 0.087 for T-LARS. Its non-negative least squares (NNLS) step removes variables from the active set
and keeps their coefficients frozen, so they stay in the selection. A frozen dummy counts toward $T$ like an active
one, just as the frozen null variables count in the selection, so the path stops at 20 dummies of the support.

T-Stepwise and T-AFS ($\rho = 1$) repeat the rows of T-OMP, and T-NCGMP repeats T-MP, as the identities in the
[folder README](../../README.md) predict.

### Selected null variables (A-II)

```text
Selected null variables V(v) over the runs: mean and largest excess of the NHG CDF over the ECDF
solver                      mean v1   mean v0.75    mean v0.5    excess v1 excess v0.75  excess v0.5
----------------------------------------------------------------------------------------------------
T-LARS                         6.20        11.56        16.40        0.000        0.002        0.018
T-LASSO                        5.96        11.44        16.36        0.000        0.002        0.018
T-Stepwise                     0.28         1.36         3.76        0.000        0.000        0.000
T-ENET (lambda2 0.5)           9.20        13.48        16.88        0.000        0.001        0.036
T-Stagewise                    6.20        11.56        16.40        0.000        0.002        0.018
T-OMP                          0.28         1.36         3.76        0.000        0.000        0.000
T-GP                           0.28         1.48         4.08        0.000        0.000        0.000
T-ACGP                         0.24         1.40         4.16        0.000        0.000        0.000
T-MP                           0.36         1.72         4.96        0.000        0.000        0.000
T-NCGMP                        0.36         1.72         4.96        0.000        0.000        0.000
T-OLS                          0.32         1.36         3.44        0.000        0.000        0.000
T-AFS (rho 0.1)                1.72         4.32         8.80        0.000        0.000        0.000
T-AFS (rho 0.3)                0.72         2.24         5.04        0.000        0.000        0.000
T-AFS (rho 0.5)                0.64         1.80         4.24        0.000        0.000        0.000
T-AFS (rho 1)                  0.28         1.36         3.76        0.000        0.000        0.000

Failed solver runs: 0
Wall time: 1.6 s
```

The NHG dominates the number of selected null variables at $v \to 1$ and $v = 0.75$ in every configuration (an excess
of at most 0.002). At $v = 0.5$ the excess is zero for the orthogonal matching pursuit (OMP) family, T-Stepwise and
T-AFS, and small for the least-angle regression (LARS) family (0.018 for T-LARS, T-LASSO and T-Stagewise, 0.036 for
T-ENET). These excesses sit in the lower tail, at 14 or fewer selected null variables, as in the supplement, where the
NHG CDF lies slightly above the empirical CDF for $v = 0.5$ between 6 and 12. For T-LARS, T-LASSO and T-Stagewise the
excess is the NHG mass at 8 or fewer, a range that none of the 25 runs reaches. With 25 runs the standard error of an
empirical CDF value near 0.1 is about 0.06, so all excesses lie within one standard error. Pooled over the 75 runs of
C++, [Python](../../../../Python/tsolvers/ad/demo_ts_perf_05_null_counts_vs_nhg/README.md) and
[R](../../../../R/tsolvers/ad/demo_ts_perf_05_null_counts_vs_nhg/README.md), the excess of T-ENET at $v = 0.5$ is
0.009 at 11 (0.3 standard errors), and those of T-LARS and T-Stagewise are 0.018 at 8 (1.2 standard errors). The
$V_{T,L}(0.5)$ of T-ENET is more concentrated than the NHG, with a pooled mean of 17.4 and a standard deviation of 4.1
against 19.60 and 6.01, so its upper tail stays below the NHG.

The solver families differ in how close they come to the bound. The LARS family selects 16.4 to 16.9 null variables
at $v = 0.5$, close to the NHG mean of 19.60, because its candidate sets repeat from one experiment to the next, and
a null variable that enters one path enters most of them. The greedy solvers select only 3.4 to 5.0 at $v = 0.5$,
and T-AFS falls from 8.8 at $\rho = 0.1$ to 3.8 at $\rho = 1$ as its steps grow toward those of T-OMP. A greedy
solver refits on the whole active set after every entry, so each dummy that enters changes the residual and most
likely the null variables that follow, and fewer null variables collect a majority of the votes. Assumption A-II
thus holds for the greedy solvers by a wide margin and for the LARS family with little slack.

---

## Figures

`generate_plots.sh` draws three figures with one panel per solver and the solver families in the rows.

- `null_counts_vs_nhg_mc25_pmf` shows the histogram of the included null variables with the NHG probability mass
  function (PMF) and both means, the counterpart of Figure 10a of the supplement.
- `null_counts_vs_nhg_mc25_qq` shows the Q-Q plot of the same counts against the NHG, the counterpart of Figure 10b.
- `null_counts_vs_nhg_mc25_ecdf` shows the empirical CDF of $V_{T,L}(v)$ at each of the three voting levels with
  the NHG CDF, the counterpart of Figure 11.

![Included null variables at T = 20 vs. the NHG PMF](simulation_results/plots/null_counts_vs_nhg_mc25_pmf.png)

![Q-Q plot of the included null variables against the NHG](simulation_results/plots/null_counts_vs_nhg_mc25_qq.png)

![Empirical CDFs of the selected null variables vs. the NHG CDF](simulation_results/plots/null_counts_vs_nhg_mc25_ecdf.png)

---

## Technical notes

- The 20 experiments of a run share $\mathbf{X}$ and $\mathbf{y}$, so their included counts are dependent. Each count
  still follows the NHG marginally, but the pooled counts carry less information than as many independent ones, and
  the Kolmogorov distance has no exact reference value.
- The demo draws the $K \cdot L = 6{,}000$ dummy columns of a run in one call of the data generator and hands the
  $k$-th block of 300 columns to experiment $k$.
- Reference: Machkour, J., Muma, M., & Palomar, D. P., "The Terminating-Random Experiments Selector: Fast
  High-Dimensional Variable Selection with False Discovery Rate Control.", Signal Processing 231, 2025, 109894, and
  its supplementary material, Appendix G. [DOI-Link](https://doi.org/10.1016/j.sigpro.2025.109894)
