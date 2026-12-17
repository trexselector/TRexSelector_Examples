# Demo: Null Variables of the T-Solvers vs. the Negative Hypergeometric Distribution (Python)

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
Figures 10 and 11. This demo is the Python port of the
[C++ demo](../../../../cpp/tsolvers/ad/demo_ts_perf_05_null_counts_vs_nhg/README.md) and repeats the verification for
all 15 solver configurations of [demo_ts_perf_01](../demo_ts_perf_01_fdr_tpr_vs_T/README.md). It checks two
statements.

- **Corollary 2 and assumption A-I.** The number of null variables included in one random experiment at $T$ follows
  $\mathrm{NHG}(p_0 + L, p_0, T)$.
- **Assumption A-II.** The number $V_{T,L}(v)$ of null variables that the T-Rex selector selects at the voting level
  $v \in [0.5, 1)$ is stochastically dominated by the same NHG distribution.

---

## Setup

The setup is the one of the supplement and of the C++ demo.

- $n = 150$ observations and $p = 300$ independent standard normal predictors.
- $p_1 = 5$ coefficients equal to 1 on a fixed random support, so $p_0 = 295$ null variables.
- A signal-to-noise ratio (SNR) of 1, calibrated on the sample.
- $K = 20$ random experiments per run, each with $L = p = 300$ fresh standard normal dummies.
- Every solver runs to $T = 20$ included dummies in every experiment.
- 500 Monte Carlo (MC) runs.

The seeds keep the values of the C++ demo, while NumPy draws other numbers from them, so the support and the data
differ from the C++ ones. For every data set the demo centers and scales $\mathbf{X}$ and the $K$ dummy matrices and
centers $\mathbf{y}$ once, and the solvers run on them as precentered readers, with a tie-breaking seed per run and
experiment.

A variable counts as included in experiment $k$ when its coefficient is nonzero after the solver stopped, as in the
T-Rex selector. The relative occurrence of variable $j$ over the experiments and the selected set at the voting level
$v$ are

```math
\Phi_{T,L}(j) = \frac{1}{K} \sum_{k=1}^{K} \mathbb{1}\left[ j \in \mathcal{C}_{k,L}(T) \right],
\qquad \widehat{\mathcal{A}}(v) = \left\lbrace j : \Phi_{T,L}(j) > v \right\rbrace,
```

and $V_{T,L}(v)$ counts the null variables in $\widehat{\mathcal{A}}(v)$. The demo records it for $v \to 1$ (included
in all 20 experiments), $v = 0.75$ (in at least 16) and $v = 0.5$ (in at least 11). With $p_0 = 295$, $L = 300$ and
$T = 20$ the NHG mean is $20 \cdot 295 / 301 = 19.60$.

---

## Running the demo

From the repository root, with the package installed in the repository's virtual environment:

```bash
demo=Python/tsolvers/ad/demo_ts_perf_05_null_counts_vs_nhg/demo_ts_perf_05_null_counts_vs_nhg.py
.venv/bin/python $demo                 # 500 runs, 6 workers
.venv/bin/python $demo 4 2             # 4 runs, 2 workers
Python/tsolvers/ad/demo_ts_perf_05_null_counts_vs_nhg/generate_plots.sh          # figures
```

- The optional arguments are the number of runs and the number of worker processes. A `multiprocessing` pool spreads the
  runs over the workers, and each solver runs single-threaded inside its worker.
- In the recorded run with 6 workers on an Apple Silicon machine the 25 runs take 1.5 s, against 1.6 s for the C++ demo
  on 6 threads and 2.5 s for the R one.
- The result files carry the number of runs in their name (`null_counts_vs_nhg_mc500.csv` and `.txt` for the full
  setting, `null_counts_vs_nhg_mc25` for the recorded run), so a short test run does not overwrite the full one.
  `generate_plots.sh` draws the figures of the newest result file and `generate_plots.sh 4` those of a 4-run test, and
  the path of a result file as the first argument selects that file. It draws them with
  `Python/tsolvers/ts_plt_utils.py`, a byte-identical copy of the C++ plotting module.
- The comma-separated values (CSV) file lists the frequency of every count per solver and statistic (`included`,
  `selected_v1`, `selected_v0.75` and `selected_v0.5`), together with $p_0$, $L$, $T$ and $K$, so the plotter computes
  the NHG reference itself.

The output below is a reduced run with 25 runs on 6 workers on library commit f4424a5f (C++ 1.1.0, R 2.1.0, Python
1.1.0), while the full setting of the demo is 500 runs.

---

## Simulation Results

The console prints two tables.

- **Included null variables**, pooled over the runs and the experiments (20 counts per run and solver, so 10,000 in
  the full setting and 500 in the recorded run). The table lists the mean and the standard deviation next to those of
  the NHG, the Kolmogorov distance $D = \max_x \lvert \widehat{F}(x) - F_{\mathrm{NHG}}(x) \rvert$ and the share of
  the experiments that reached $T$ dummies.
- **Selected null variables** $V_{T,L}(v)$ over the runs. The table lists the mean per voting level and the largest
  excess $\max_x \left( F_{\mathrm{NHG}}(x) - \widehat F_v(x) \right)$ of the NHG cumulative distribution function
  (CDF) over the empirical one. An excess of zero means that the NHG dominates $V_{T,L}(v)$ at every value.

### Included null variables (Corollary 2 and A-I)

```text
Included null variables at T = 20 (pooled over runs and experiments)
solver                    mean      sd    KS D   reached
--------------------------------------------------------
NHG                      19.60    6.01
T-LARS                   19.47    6.12   0.032   100.0 %
T-LASSO                  19.42    6.07   0.034   100.0 %
T-Stepwise               19.43    5.86   0.032   100.0 %
T-ENET (lambda2 0.5)     19.79    5.90   0.034   100.0 %
T-Stagewise              19.50    6.11   0.030   100.0 %
T-OMP                    19.43    5.86   0.032   100.0 %
T-GP                     19.48    6.09   0.028   100.0 %
T-ACGP                   20.01    6.25   0.044   100.0 %
T-MP                     19.58    6.01   0.013   100.0 %
T-NCGMP                  19.58    6.01   0.013   100.0 %
T-OLS                    19.10    5.77   0.043   100.0 %
T-AFS (rho 0.1)          19.38    6.07   0.033   100.0 %
T-AFS (rho 0.3)          19.38    5.93   0.020   100.0 %
T-AFS (rho 0.5)          19.54    6.09   0.032   100.0 %
T-AFS (rho 1)            19.43    5.86   0.032   100.0 %
```

Every experiment reached $T = 20$ dummies, and all 15 configurations stay close to the NHG. Their means lie between
19.10 and 20.01 against 19.60, their standard deviations between 5.77 and 6.25 against 6.01, and their Kolmogorov
distances are at most 0.044, below even the 5% critical value of 0.060 for 500 independent counts. T-Stagewise follows
the NHG as well (a mean of 19.50, a standard deviation of 6.11 and a distance of 0.030), because a dummy that its
non-negative least squares (NNLS) step removes from the active set keeps its coefficient and counts toward $T$, as the
C++ README explains.

T-Stepwise and T-AFS ($\rho = 1$) repeat the rows of T-OMP, and T-NCGMP repeats T-MP, as the shared paths of the
[folder README](../../README.md) predict. The C++ and R runs scatter more around the NHG, with distances up to 0.087
and 0.154. In both, T-LARS, T-LASSO, T-ENET and T-Stagewise are among the largest, and their standard deviations lie
below 6.01 in C++ (5.25 to 5.32) and above it in R (6.69 to 7.46). The deviations change sign between the languages,
so they look like the noise of 25 runs with dependent counts rather than a property of these solvers. Per
configuration the mean differs from the C++ one by 0.51 on average in Python and by 0.35 in R, at most by 1.13
(T-ENET) and 1.03 (T-MP).

### Selected null variables (A-II)

```text
Selected null variables V(v) over the runs: mean and largest excess of the NHG CDF over the ECDF
solver                      mean v1   mean v0.75    mean v0.5    excess v1 excess v0.75  excess v0.5
----------------------------------------------------------------------------------------------------
T-LARS                         6.52        11.56        17.28        0.000        0.002        0.036
T-LASSO                        6.28        11.44        17.20        0.000        0.002        0.036
T-Stepwise                     0.52         1.44         3.72        0.000        0.000        0.000
T-ENET (lambda2 0.5)           9.64        14.40        18.80        0.001        0.009        0.082
T-Stagewise                    6.52        11.60        17.32        0.000        0.002        0.036
T-OMP                          0.52         1.44         3.72        0.000        0.000        0.000
T-GP                           0.44         1.68         3.80        0.000        0.000        0.000
T-ACGP                         0.40         1.60         3.96        0.000        0.000        0.000
T-MP                           0.44         1.80         5.76        0.000        0.000        0.000
T-NCGMP                        0.44         1.80         5.76        0.000        0.000        0.000
T-OLS                          0.52         1.28         3.40        0.000        0.000        0.000
T-AFS (rho 0.1)                2.00         4.60         8.72        0.000        0.000        0.000
T-AFS (rho 0.3)                0.64         2.32         5.20        0.000        0.000        0.000
T-AFS (rho 0.5)                0.56         1.88         4.44        0.000        0.000        0.000
T-AFS (rho 1)                  0.52         1.44         3.72        0.000        0.000        0.000

Failed solver runs: 0
Wall time: 1.5 s
```

The NHG dominates the number of selected null variables at $v \to 1$ and $v = 0.75$ in every configuration (an excess
of at most 0.009, for T-ENET at $v = 0.75$). At $v = 0.5$ the excess is zero for the orthogonal matching pursuit (OMP)
family, T-Stepwise and T-AFS, and positive for the least-angle regression (LARS) family (0.036 for T-LARS, T-LASSO and
T-Stagewise, 0.082 for T-ENET). The excesses sit at 12 or fewer selected null variables for T-LARS, T-LASSO and
T-Stagewise and at 20 or fewer for T-ENET, while the supplement shows the NHG CDF slightly above the empirical CDF for
$v = 0.5$ between 6 and 12. The one of T-ENET is the largest, with an empirical CDF of 0.240 against 0.322 at 16,
which is 0.9 standard errors. With 25 runs the standard error of an empirical CDF value near 0.1 is about
0.06, and all excesses lie within one standard error.

Pooled over the 75 runs of the three languages, the excess of T-ENET at $v = 0.5$ is 0.009 at 11 (0.3 standard
errors), while the single languages reach 0.036 (C++), 0.082 (Python) and 0.031 (R). Those of T-LARS and T-Stagewise
are 0.018 at 8 (1.2 standard errors). The $V_{T,L}(0.5)$ of T-ENET has a mean of 18.8 and a standard deviation of 4.1
here, against 19.60 and 6.01 for the NHG, so it is more concentrated than the NHG and its upper tail lies below the
NHG. A-II thus holds in the mean and in the upper tail for all configurations, and 25 runs show no lower-tail excess
beyond noise.

The solver families differ in how close they come to the bound. The LARS family selects 17.2 to 18.8 null variables at
$v = 0.5$, close to the NHG mean of 19.60, because its candidate sets repeat from one experiment to the next. The
greedy solvers select only 3.4 to 5.8, and T-AFS falls from 8.7 at $\rho = 0.1$ to 3.7 at $\rho = 1$ as its steps
grow toward those of T-OMP. A greedy solver refits on the whole active set after every entry, so each dummy that
enters changes the residual and most likely the null variables that follow, and fewer null variables collect a
majority of the votes.

The means of $V_{T,L}(v)$ differ from the C++ ones by 0.15 to 0.48 on average per voting level. The largest gap is
T-ENET at $v = 0.5$ (18.80 against 16.88, 1.8 standard errors), and none of the 45 gaps reaches two standard errors.
Each language draws its own data from the seeds (see Setup), and the configurations of a run share these data, so
their gaps move together.

---

## Figures

`generate_plots.sh` draws three figures with one panel per solver and the solver families in the rows.

- `null_counts_vs_nhg_mc25_pmf` shows the histogram of the included null variables with the NHG probability mass
  function (PMF) and both means, the counterpart of Figure 10a of the supplement.
- `null_counts_vs_nhg_mc25_qq` shows the quantile-quantile (Q-Q) plot of the same counts against the NHG, the
  counterpart of Figure 10b.
- `null_counts_vs_nhg_mc25_ecdf` shows the empirical CDF of $V_{T,L}(v)$ at each of the three voting levels with
  the NHG CDF, the counterpart of Figure 11.

![Included null variables at T = 20 vs. the NHG PMF](simulation_results/plots/null_counts_vs_nhg_mc25_pmf.png)

![Q-Q plot of the included null variables against the NHG](simulation_results/plots/null_counts_vs_nhg_mc25_qq.png)

![Empirical CDFs of the selected null variables vs. the NHG CDF](simulation_results/plots/null_counts_vs_nhg_mc25_ecdf.png)

---

## Technical notes

- The 20 experiments of a run share $\mathbf{X}$ and $\mathbf{y}$, so their included counts are dependent. Each count
  still follows the NHG marginally, but the pooled counts carry less information than as many independent ones, and
  the Kolmogorov distance has no exact reference value. The standard errors of $V_{T,L}(v)$ above come from the 25
  independent runs of the recorded run.
- The demo draws the $K \cdot L = 6{,}000$ dummy columns of a run in one call of `gen_synthetic_data()` and hands the
  $k$-th block of 300 columns to experiment $k$.
- The solvers run serially by default, so the 6 workers of the pool share 6 cores with single-threaded solvers.
- Reference: Machkour, J., Muma, M., & Palomar, D. P., "The Terminating-Random Experiments Selector: Fast
  High-Dimensional Variable Selection with False Discovery Rate Control.", Signal Processing 231, 2025, 109894, and
  its supplementary material, Appendix G. [DOI-Link](https://doi.org/10.1016/j.sigpro.2025.109894)
