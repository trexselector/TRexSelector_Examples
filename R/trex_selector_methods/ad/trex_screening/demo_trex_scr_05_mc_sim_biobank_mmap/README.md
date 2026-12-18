# Demo 05: Biobank Screen-TRex (Algorithm 1), Memory-Mapped

## Purpose

The demo repeats the **Biobank Screen-TRex workflow** ("Algorithm 1") of [[1]](#references), see [Demo
04](../demo_trex_scr_04_mc_sim_biobank/README.md), with **memory-mapped dummy matrices** (`use_memory_mapping = TRUE`),
the storage mode intended for biobank-scale problems where holding the dummy matrices in random-access memory (RAM) is
infeasible. For every phenotype the selector derives two estimates of the false discovery rate (FDR) from one
Screen-TRex run, one for the **Screen-TRex Ordinary** majority-vote rule and one for **Screen-TRex Bootstrap-CI**, whose
threshold comes from a bootstrap confidence interval (CI). A screening result is accepted only if its estimated FDR lies
in the window $\lbrack 0.05, 0.15\rbrack$, and if neither estimate does, the phenotype falls back to the **classical
Terminating-Random Experiments (T-Rex) selector** at a target FDR of $0.10$. It also falls back when the accepted rule
selected nothing. The algorithm is unchanged, and the point
of this demo is that moving the dummy matrices to disk changes the memory footprint and **not** the statistics.
Screening returns a *candidate set*, and the FDR and the true positive rate (TPR) are evaluated on the individual
selected variables (see
[What is actually measured](../../../../../cpp/trex_selector_methods/ad/trex_screening/README.md#what-is-actually-measured-in-these-demos)
in the C++ suite README).

This is the R port of the C++ demo
[demo_trex_scr_05_mc_sim_biobank_mmap](../../../../../cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_05_mc_sim_biobank_mmap/README.md),
using the `TRexBiobankScreeningSelector` class of the TRexSelector package. It keeps the data-generating process
(DGP), the control parameters, the signal-to-noise ratio (SNR) grid, the console tables and the result-file naming of
the C++ demo. Indices are 1-based (R convention).

---

## Data Generation Parameters (`dgp_iid_snr`)

We consider the linear model:

```math
\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, \sigma_{\varepsilon}^2 \boldsymbol{I}_n)
```

- $\boldsymbol{y} \in \mathbb{R}^n$ is the response vector.
- $\boldsymbol{X} \in \mathbb{R}^{n \times p}$ is the design matrix.
- $\boldsymbol{\beta} \in \mathbb{R}^p$ is the coefficient vector, with $s$ nonzero entries.
- $\boldsymbol{\epsilon}$ is the noise vector, independent and identically distributed (i.i.d.) normal.
- $\sigma_{\varepsilon}^2$ is the noise variance, calibrated to the target SNR,
  $\sigma_{\varepsilon}^2 = \lVert \boldsymbol{X}\boldsymbol{\beta} \rVert_2^2 / (n \cdot \mathrm{SNR})$, and the
  response is centred.
- $n = 300$, $p = 1{,}000$, with $s = 10$ in Part 1 and $s = 5$ in Part 2 (high-dimensional, $p > n$).

The design matrix has **no correlation structure**:

```math
X_{ij} \sim \mathcal{N}(0,1) \quad \text{i.i.d.}
```

- The active support is drawn uniformly at random *per Monte Carlo (MC) trial* with `sample.int()`, so the results
  are not tied to one support pattern.
- All active coefficients are $\beta_j = 1$. In Part 1 the support comes from a random number stream seeded at the
  trial seed plus `500000`, so it stays apart from the design and noise draws of the trial seed.
- In Part 2 all $q = 5$ phenotypes of a trial share **one design matrix** $\boldsymbol{X}$ (seed `x_seed` per trial),
  while phenotype $k$ draws its **own random support** and its own noise from seed `sup_seed_base + k - 1`. This is
  the biobank setting, where a single genotype matrix is screened against many traits.
- The seeds are those of Demo 04, so both R demos screen the same designs, supports and responses.

![Design-matrix correlation, i.i.d. Gaussian design (no correlation structure)](../dgp_corr_plots/scr_iid.png)

Empirical Pearson correlation of an exemplary design drawn from `dgp_iid_snr` ($n=300$, $p=1{,}000$, seed 2026), in
**natural variable order without hierarchical clustering**. The design is identical to Demo 04's, and only the
dummy-matrix storage differs between the two demos. One figure per DGP lives in
[`../dgp_corr_plots/`](../dgp_corr_plots/). Regenerate the whole suite with
[`../generate_corr_plots.sh`](../generate_corr_plots.sh), which drives the shared ggplot2 plotter
[`../../../corr_plt_utils.R`](../../../corr_plt_utils.R).

---

## Control Parameters

```text
K = 20                        # Random experiments per T-loop iteration
lower_bound_FDR = 0.05        # Lower edge of the acceptable estimated-FDR window
upper_bound_FDR = 0.15        # Upper edge of the acceptable estimated-FDR window
tFDR = 0.10                   # Target FDR of the classical T-Rex fallback
R_boot = 1000                 # Bootstrap replicates (Bootstrap-CI rule only)
ci_grid_step = 0.001          # Bootstrap-CI threshold grid granularity (package default)
solver_type = "TLARS"         # T-Rex solver backend
lloop_strategy = "STANDARD"   # L-loop dummy strategy
max_dummy_multiplier = 10     # Maximum dummy-feature multiplier
use_max_T_stop = TRUE         # Bound the maximum T_stop
use_memory_mapping = TRUE     # Dummy (D) matrices backed by on-disk files, not RAM
num_MC = 200                  # Monte Carlo repetitions per grid point
```

The window $\lbrack 0.05, 0.15\rbrack$ is the routing criterion. In R one `trex_biobank_screening_control()` sets the
window, the screening rule, the solver and the fallback target `tFDR`. The design matrix `X` stays in RAM, while only
the dummy matrices move to disk, into scratch files that the library manages itself.

---

## Methods Compared

The three routing outcomes of Algorithm 1 [[1]](#references), all with `screening_method = "TREX"`:

- **Screen-TRex Ordinary: TLARS**, the majority-vote rule ($\Phi_j > 0.5$).
- **Screen-TRex Bootstrap-CI: TLARS**, the bootstrap confidence-band rule (`R_boot = 1000` replicates).
- **T-Rex fallback: TLARS**, the classical T-Rex selector at `tFDR = 0.10`, used when neither screening rule
  produces an acceptable estimate or the accepted rule selected nothing.

Both estimates come from the same $K$ random experiments, because the Bootstrap-CI rule is applied to the result of
the Ordinary run. The library then takes the decision step of Algorithm 1 (`apply_decision_logic()` in
`trex_biobank_screening.cpp`):

- If exactly one estimate lies in the window, that rule is used.
- If both lie in the window, the rule with the larger estimate is used, and a tie goes to Bootstrap-CI.
- If neither lies in the window, the phenotype goes to the T-Rex fallback.
- If the rule that is taken selected nothing, the phenotype goes to the T-Rex fallback at `tFDR` as well (step 2.3
  of Algorithm 1).

Each MC trial of Part 2 builds the selector with `trex_biobank_screening_selector()`. The only change
against Demo 04 is `use_memory_mapping = TRUE`:

```r
library(TRexSelector)

ctrl <- trex_biobank_screening_control(
  tFDR = 0.10, lower_bound_FDR = 0.05, upper_bound_FDR = 0.15, R_boot = 1000L,
  solver_type = "TLARS", K = 20L, max_dummy_multiplier = 10L, use_max_T_stop = TRUE,
  lloop_strategy = "STANDARD", use_memory_mapping = TRUE,
  seed = -1L, verbose = FALSE
)
sel <- trex_biobank_screening_selector(X, Y, ctrl)
res <- sel$select()                   # matrix Y: one record per phenotype
res[[1]]$method_used                  # routing decision of phenotype 1
fdp <- metric_fdp(res[[1]]$selected_indices, true_supports[[1]])
tpp <- metric_tpp(res[[1]]$selected_indices, true_supports[[1]])
```

`.run_biobank_selector()` in [`../trex_scr_sim_utils.R`](../trex_scr_sim_utils.R) sets these fields. A vector `y`
(Part 1) returns one record instead of a list. The selector seed `-1L` draws the dummies from hardware entropy in every
trial, and the routing decision of each phenotype is read back from the `method_used` field of its record.

All reported FDR and TPR values are **conditional on routing**. They average only over the cases in which the
respective method was chosen, and the **Usage %** row states that share of all cases. A row with low usage is
therefore an average over few cases (Usage times 200 in Part 1, times 1,000 in Part 2), and a row with $0\%$ usage is
an average over an empty set that prints as zero, not a performance statement. The **Est. FDR** row of a screening
rule averages that rule's own estimate over *all* cases, because both estimates are computed for every phenotype. For
the fallback it is its target $0.10$.

---

## The Two Parts

- **Part 1, single phenotype.** One response per trial, $s = 10$ active variables, SNR sweep over
  $\lbrace0.1, 0.5, 1, 2, 5\rbrace$, 200 MC trials per grid point. Trial `mc = 0, ..., 199` at grid index `si` uses
  seed `1000 * (si - 1) + mc`, the C++ `1000 * snr_idx + mc`.
- **Part 2, $q = 5$ phenotypes sharing one $\boldsymbol{X}$.** $s = 5$ active variables per phenotype, the same SNR
  grid and 200 MC trials, hence $5 \times 200 = 1{,}000$ phenotype cases per SNR level.

---

## Output Files

Written to `simulation_results/data/`:

- `scr_biobank_mmap_snr_n300_p1000_s10.txt` / `.csv`, Part 1 with Usage %, FDR, TPR and estimated FDR per method and
  SNR level.
- `scr_biobank_mmap_multi_n300_p1000_q5_s5.txt` / `.csv`, Part 2 with the same metrics for the multi-phenotype study.

The file names and the comma-separated values (CSV) schema (`method,metric,snr,value`, with `Usage` as a fraction)
match the C++ and Python demos. Figures in Portable Network Graphics (PNG) and Portable Document Format (PDF) go to
`simulation_results/plots/`, produced by [`generate_plots.sh`](generate_plots.sh).

---

## Running the Demo

```bash
dir=R/trex_selector_methods/ad/trex_screening/demo_trex_scr_05_mc_sim_biobank_mmap
demo="$dir/demo_trex_scr_05_mc_sim_biobank_mmap.R"

Rscript "$demo"      # full run, TREX_NUM_WORKERS workers (default 8)
Rscript "$demo" 8    # 8 worker cores
```

MC trials run in parallel on a parallel socket (PSOCK) cluster of spawned R worker processes
([`../../../mc_runtime.R`](../../../mc_runtime.R)). The worker count is the first command-line argument, else
`TREX_NUM_WORKERS`, else 8, and `0` uses every core. Every finished grid cell (one SNR level of one part) is appended
to a cache in `simulation_results/cache/`, so a stopped run resumes where it left off, and a completed run removes the
cache. The script also sources [`../trex_scr_sim_utils.R`](../trex_scr_sim_utils.R). This is the **heaviest** demo of
the suite, because every phenotype runs the bootstrap rule with 1,000 replicates, every phenotype that falls back runs
a second selector, and all of them drive memory-mapped dummy files. The suite runner
[`../run_overnight.sh`](../run_overnight.sh) skips it under `SKIP_HEAVY=1`. The recorded reduced run with 25 MC
trials took 3 min 40 s with 8 workers, against 3 min 27 s for the in-memory Demo 04.

Afterwards, regenerate the figures from the CSV files with [`generate_plots.sh`](generate_plots.sh), which drives the
suite's ggplot2 plotting module [`../trex_scr_plt_utils.R`](../trex_scr_plt_utils.R) through `Rscript` (set `RSCRIPT`
to use another R installation).

---

## Simulation Results

The numbers and figures below are this R run's own results. They come from a reduced run with 25 MC trials per grid
point on library commit a4c623c8 (C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. R
draws its own random numbers, so they are not expected to match the
[C++ reference](../../../../../cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_05_mc_sim_biobank_mmap/README.md#simulation-results)
or the Python run exactly. With 25 cases per SNR level in Part 1 and 125 in Part 2, four Usage cells reach a binomial
$z$ above $2$ against C++, at two grid points. At $\mathrm{SNR} = 1$ in Part 1 Ordinary takes $48.0\%$ against
$84.0\%$ ($z = 2.69$) and Bootstrap-CI $44.0\%$ against $12.0\%$ ($z = 2.52$), where the in-memory C++ Demo 04 reads
$52.0\%$ and $40.0\%$. At $\mathrm{SNR} = 0.5$ in Part 2 R routes a single case to Ordinary ($0.8\%$ against
$6.4\%$, $z = 2.38$) and $92.8\%$ to the fallback against $82.4\%$ ($z = 2.49$), approximate because the five
phenotypes of a trial share one design. R Demo 04 also routes a single case to Ordinary at that level. Each pair
stems from one grid point, so the gaps give no clear evidence of a difference between the ports. The tables carry
no standard errors for the conditional FDR and TPR averages, and these rest on the cases each rule was chosen in, so
cells with low usage are noisy. Their mean absolute gap to C++ is $0.020$ (FDR) and $0.031$ (TPR) in Part 1 and
$0.014$ and $0.005$ in Part 2.

### Part 1, Single Phenotype ($s = 10$)

- **Routing behaves as in the in-memory run.** At $\mathrm{SNR} = 0.1$ all phenotypes ($100.0\%$) go to the
  classical T-Rex fallback, with neither screening estimate in the window and both above it on average ($0.413$
  Ordinary and $0.380$ Bootstrap-CI). At $\mathrm{SNR} = 1$ the split is $48.0\%$ Ordinary, $44.0\%$ Bootstrap-CI
  and $8.0\%$ fallback, and at $\mathrm{SNR} = 5$ Bootstrap-CI handles $80.0\%$ of all cases. From $\mathrm{SNR} = 2$
  on the fallback is never used.
- **The screening routes keep the FDR low once signal is present.** For $\mathrm{SNR} \ge 1$ the realized
  FDR is $0.063\text{–}0.116$ for Ordinary and $0.030\text{–}0.054$ for Bootstrap-CI, and TPR reaches $1.000$ for
  both at $\mathrm{SNR} = 5$. The Ordinary FDR of $0.103$ at $\mathrm{SNR} = 5$ rests on 5 cases (usage $20.0\%$).
- **The weak point is $\mathrm{SNR} = 0.5$, as in Demo 04.** The accepted cases realize an FDR of $0.246$ (Ordinary,
  6 cases) and $0.194$ (Bootstrap-CI, 3 cases) at a TPR of $0.567$ and $0.700$. C++ and Python route only 1 to 4
  cases to each rule here, so the spread between the ports is small-sample noise.
- **The fallback's TPR of $0.000$ at $\mathrm{SNR} = 2$ and $5$ is not a failure.** Its usage is $0.0\%$ at those
  points, so the conditional average is over an empty set and prints as zero. Where it is used it is the conservative
  option. At $\mathrm{SNR} = 0.5$ it takes $64.0\%$ of all cases at an FDR of $0.062$, below its target of $0.10$,
  and a TPR of $0.231$.
- **The estimates miss in both directions.** The Est. FDR row averages over all cases while the realized FDR covers
  only the routed ones, so the comparison is indicative. For $\mathrm{SNR} \ge 1$ Ordinary's estimate settles at
  $0.094\text{–}0.117$, above its realized FDR at $\mathrm{SNR} = 1$ and below it at $\mathrm{SNR} = 2$ and $5$
  ($0.094$ against $0.116$ at $\mathrm{SNR} = 2$). Bootstrap-CI's estimate of $0.050\text{–}0.076$ lies above its
  realized $0.030\text{–}0.054$.

TPR (conditional on routing), FDR (solid = realized, dashed = the rule's own estimate averaged over all cases, with
the fallback's dashed line at its target $0.10$ and the $\lbrack 0.05, 0.15\rbrack$ routing window shaded), and
per-method Usage % vs. SNR.

![Biobank Screen-TRex (memory-mapped), single phenotype: TPR/FDR/Usage vs SNR](simulation_results/plots/scr_biobank_mmap_snr_n300_p1000_s10.png)

### Part 2, Five Phenotypes Sharing One Design ($q = 5$, $s = 5$)

- **The fallback dominates, and more signal does not change that.** The classical T-Rex selector handles
  $84.0\%\text{–}100.0\%$ of all cases ($100.0\%$ at $\mathrm{SNR} = 0.1$, $88.8\%$ at $\mathrm{SNR} = 5$), with
  Ordinary at $0.8\%\text{–}5.6\%$ and Bootstrap-CI at $6.4\%\text{–}10.4\%$ for $\mathrm{SNR} \ge 0.5$. On average
  Ordinary's estimate sits above the upper edge of the window at $0.177\text{–}0.194$, and Bootstrap-CI's just above
  it at $0.154\text{–}0.162$ for $\mathrm{SNR} \ge 0.5$.
- **The rarely used screening routes are poorly calibrated.** For $\mathrm{SNR} \ge 0.5$ the realized FDR of the
  accepted cases is $0.286\text{–}0.349$ (Ordinary) and $0.297\text{–}0.305$ (Bootstrap-CI), about twice the upper
  edge of the window, although every accepted case had an estimate inside it. TPR is $1.000$ for both rules from
  $\mathrm{SNR} = 0.5$ on. With all five true variables found, one false selection gives a false discovery proportion
  (FDP) of $1/6 \approx 0.17$, so a realized FDR near $0.3$ cannot come from single false selections alone.
- **The fallback remains reliable on the bulk of the traffic.** Its realized FDR is $0.012\text{–}0.024$ against a
  target of $0.10$, with TPR rising $0.024 \to 1.000$ across the sweep.
- **Memory mapping changes the footprint, not the statistics.** Both R demos screen the same datasets, so they
  differ only in the random experiments, which the selector draws from hardware entropy (`seed = -1`), and in the
  storage mode. The Part 2 Ordinary route here reads Usage $0.0/0.8/5.6/4.0/3.2\%$, FDR
  $0.000/0.286/0.311/0.349/0.330$ and estimate $0.490/0.194/0.177/0.183/0.182$, against Demo 04's
  $0.0/0.8/3.2/1.6/0.8\%$, $0.000/0.286/0.308/0.286/0.375$ and $0.501/0.193/0.177/0.183/0.181$. The estimate rows of
  the two demos differ by at most $0.010$ in Part 2, and the routing shares by at most $4.8$ percentage points. The
  data are consistent with memory mapping leaving the statistics unchanged.

TPR (conditional on routing), FDR (solid = realized, dashed = the rule's own estimate averaged over all cases, with
the fallback's dashed line at its target $0.10$ and the $\lbrack 0.05, 0.15\rbrack$ routing window shaded), and
per-method Usage % vs. SNR.

![Biobank Screen-TRex (memory-mapped), five phenotypes: TPR/FDR/Usage vs SNR](simulation_results/plots/scr_biobank_mmap_multi_n300_p1000_q5_s5.png)

---

## References

1. Machkour, J., Muma, M., & Palomar, D. P., "False Discovery Rate Control for Fast Screening of
   Large-Scale Genomics Biobanks.", IEEE Statistical Signal Processing Workshop (SSP), 2023,
    pp. 666–670, IEEE.
    [DOI-Link](https://doi.org/10.1109/SSP53291.2023.10207957)
