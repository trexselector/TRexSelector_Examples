# Demo 05: Biobank Screen-TRex (Algorithm 1) — Memory-Mapped

## Purpose

The demo repeats the **Biobank Screen-TRex workflow** ("Algorithm 1") of demo 04 with
**memory-mapped dummy matrices** (`use_memory_mapping = true`), the storage mode intended for
biobank-scale problems where holding the dummy matrices in random-access memory (RAM) is infeasible.
The algorithm is unchanged. For every phenotype the selector derives two estimates of the false discovery rate (FDR)
from one Screen-TRex run, one for the **Screen-TRex Ordinary** majority-vote rule and one for
**Screen-TRex Bootstrap-CI**, whose threshold comes from a bootstrap confidence interval (CI). A screening result is
accepted only if its estimated FDR lies in the window $\lbrack 0.05, 0.15\rbrack$, and if neither estimate does, the
phenotype falls back to the **classical Terminating-Random Experiments (T-Rex) selector** at a target FDR of $0.10$.
It also falls back when the accepted rule selected nothing.
Demo 04 is the in-memory reference for every number reported here. The point of this demo is to show
that moving the dummy matrices to disk changes the memory footprint and not the statistics.
Screening returns a *candidate set*, and the FDR and the true positive rate (TPR) are evaluated on the individual
selected variables
(see [What is actually measured](../README.md#what-is-actually-measured-in-these-demos)).

---

## Data Generation Parameters (`datagen::SyntheticData`)

We consider the linear model:

```math
\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, \sigma_{\varepsilon}^2 \boldsymbol{I}_n)
```

- $\boldsymbol{y} \in \mathbb{R}^n$ is the response vector.
- $\boldsymbol{X} \in \mathbb{R}^{n \times p}$ is the design matrix.
- $\boldsymbol{\beta} \in \mathbb{R}^p$ is the coefficient vector, with $s$ nonzero entries.
- $\boldsymbol{\epsilon}$ is the noise vector, independent and identically distributed (i.i.d.) normal.
- $\sigma_{\varepsilon}^2$ is the noise variance, calibrated to a target linear signal-to-noise ratio (SNR) as the
   sample variance of $\boldsymbol{X}\boldsymbol{\beta}$ (divisor $n$) divided by the SNR.
- $n = 300$, $p = 1{,}000$, with $s = 10$ in Part 1 and $s = 5$ in Part 2 (high-dimensional, $p > n$).

The design matrix has **no correlation structure**:

```math
X_{ij} \sim \mathcal{N}(0,1) \quad \text{i.i.d.}
```

- The active support is drawn uniformly at random *per Monte Carlo (MC) trial*, so the results are not tied to
   one support pattern.
- All active coefficients are $\beta_j = 1$. The supports come from one random number generator (RNG) per SNR
   level, seeded at `24 + 1000 * snr_idx` in Part 1 and `77 + 1000 * snr_idx` in Part 2 and drawn trial after trial,
   so they stay apart from the design and noise draws. `datagen::SyntheticData` derives those from the trial seed,
   `1000 * snr_idx + mc` in Part 1.
- In Part 2 all $q = 5$ phenotypes of a trial share **one design matrix** $\boldsymbol{X}$ (seed
   `X_seed = 5000 * snr_idx + mc + 1`), while phenotype `k` receives its **own random support** and its own noise
   draw (seed `q * (num_MC * snr_idx + mc) + k + 1`). This is the biobank setting, where a single genotype matrix is
   screened against many traits.
- All seeds match Demo 04, so both demos screen the same datasets and differ only in the random experiments and
   the storage mode of the dummy matrices.

---

## Control Parameters

```text
K = 20                       # Random experiments per T-loop iteration
lower_bound_FDR = 0.05       # Lower edge of the acceptable estimated-FDR window
upper_bound_FDR = 0.15       # Upper edge of the acceptable estimated-FDR window
tFDR = 0.10                  # Target FDR of the classical T-Rex fallback
R_boot = 1000                # Bootstrap replicates (Bootstrap-CI rule only)
ci_grid_step = 0.001         # Bootstrap-CI threshold grid granularity
solver = TLARS               # T-Rex solver backend
use_memory_mapping = true    # Dummy matrices stored on disk (Boost memory-mapped files)
MC = 200                     # Monte Carlo repetitions per grid point
```

The only difference from demo 04 is `use_memory_mapping = true`. The window $\lbrack 0.05, 0.15\rbrack$ is the
routing criterion. A screening result is *accepted* only if the procedure's own estimated FDR lands inside it.

---

## Methods Compared

The three routing outcomes of Algorithm 1 [[1]](#references), all using `ScreeningMethod::TREX`:

- **Screen-TRex Ordinary** — the majority-vote rule ($\Phi_j > 0.5$).
- **Screen-TRex Bootstrap-CI** — the bootstrap confidence-band rule (`R_boot = 1000` replicates).
- **T-Rex fallback: TLARS** — the classical T-Rex selector at `tFDR = 0.10`, used when neither
   screening rule produces an acceptable estimate or the accepted rule selected nothing.

Both estimates come from the same $K$ random experiments, because the Bootstrap-CI rule is applied to the result of
the Ordinary run. The library then takes the decision step of Algorithm 1 (`apply_decision_logic()` in
`trex_biobank_screening.cpp`):

- If exactly one estimate lies in the window, that rule is used.
- If both lie in the window, the rule with the larger estimate is used, and a tie goes to Bootstrap-CI.
- If neither lies in the window, the phenotype goes to the T-Rex fallback.
- If the rule that is taken selected nothing, the phenotype goes to the T-Rex fallback at `tFDR` as well (step 2.3
   of Algorithm 1).

All reported FDR and TPR values are **conditional on routing**. They average only over the phenotypes that
were actually handled by the respective method. The additional **Usage %** row is unconditional and states
what fraction of all screenings each method took. A row with low usage therefore rests on few phenotypes (Usage
times 200 in Part 1, times 1,000 in Part 2), and a row with $0\%$ usage is an average over an empty set, not a
performance statement. The **Est. FDR** row of a screening rule averages that rule's own estimate over *all*
screenings, because both estimates are computed for every phenotype. For the fallback it is its target $0.10$.

---

## The Two Parts

- **Part 1 — single phenotype.** One response per trial, $s = 10$ active variables, SNR sweep over
   $\lbrace0.1, 0.5, 1, 2, 5\rbrace$, 200 MC trials per grid point.
- **Part 2 — $q = 5$ phenotypes sharing one $\boldsymbol{X}$.** $s = 5$ active variables per phenotype, the
   same SNR grid and 200 MC trials, hence $5 \times 200 = 1{,}000$ phenotype screenings per SNR level.

---

## Output Files

Written to `simulation_results/data/`:

- `scr_biobank_mmap_snr_n300_p1000_s10.txt` / `.csv` — Part 1: Usage %, FDR, TPR, and estimated FDR
   per method and SNR level.
- `scr_biobank_mmap_multi_n300_p1000_q5_s5.txt` / `.csv` — Part 2: the same metrics for the
   multi-phenotype study.

Figures in Portable Network Graphics (PNG) and Portable Document Format (PDF) go to `simulation_results/plots/`,
produced by `./generate_plots.sh`.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_screening/demo_trex_scr_05_mc_sim_biobank_mmap/demo_trex_scr_05_mc_sim_biobank_mmap
./generate_plots.sh   # render the figures below from the saved CSVs
```

---

## Simulation Results

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit a4c623c8 (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. Each SNR level thus holds 25 screenings in Part 1
and 125 in Part 2, and the case counts below follow from them.

### Part 1 — Single Phenotype ($s = 10$)

- **Routing follows the same pattern as in the in-memory run.** At $\mathrm{SNR} = 0.1$ all phenotypes
   ($100.0\%$) go to the classical T-Rex fallback, with neither screening estimate in the window and both above it
   on average ($0.393$ Ordinary, $0.313$ Bootstrap-CI). At $\mathrm{SNR} = 1$ the split is $84.0\%$ Ordinary /
   $12.0\%$ Bootstrap-CI / $4.0\%$ fallback, and at $\mathrm{SNR} = 5$ Bootstrap-CI handles $92.0\%$ of all
   screenings with the fallback never invoked from $\mathrm{SNR} = 2$ on. The largest Usage gaps to Demo 04 sit at
   $\mathrm{SNR} = 1$ (Ordinary $84.0\%$ against $52.0\%$, Bootstrap-CI $12.0\%$ against $40.0\%$), an approximate
   binomial $z$ of $2.43$ that treats the two runs as independent. Both demos screen the same datasets, and the
   tables cannot tell whether the gap comes from the random experiments of the two runs or from the storage path.
   The Python and R ports route $40.0\%$ and $44.0\%$ to Bootstrap-CI at $\mathrm{SNR} = 1$ in their own memory-mapped
   runs.
- **The screening routes keep the FDR low once signal is present.** For
   $\mathrm{SNR} \ge 1$ the realized FDR is $0.044\text{–}0.129$ for Ordinary and $0.000\text{–}0.047$ for
   Bootstrap-CI, with TPR reaching $1.000$ for both at $\mathrm{SNR} = 5$. The Ordinary value at
   $\mathrm{SNR} = 5$, $0.129$, rests on 2 cases (usage $8.0\%$). As in demo 04, $\mathrm{SNR} = 0.5$ is the weak
   point, where the accepted screenings realize an FDR of $0.293$ (Ordinary, 2 cases) and $0.250$ (Bootstrap-CI,
   3 cases), both small-sample averages.
- **The fallback's TPR of $0.000$ at $\mathrm{SNR} = 2$ and $5$ is not a failure.** Its usage is $0.0\%$ at
   those points. Nothing is routed to it, so the conditional average is over an empty set and prints as
   zero. Where it is used it is the conservative option. At $\mathrm{SNR} = 0.5$ (20 cases) its realized FDR is
   $0.025$ against a target of $0.10$, with a TPR of $0.160$.
- **The estimates mostly lie above the realized FDR.** The Est. FDR row averages over all cases while the realized
   FDR covers only the routed ones, so the comparison is indicative. For $\mathrm{SNR} \ge 1$ Ordinary's estimate
   settles at $0.095\text{–}0.116$ against a realized $0.044\text{–}0.129$ and lies below it only at
   $\mathrm{SNR} = 5$ (2 cases). Bootstrap-CI's estimate of $0.015\text{–}0.088$ lies above its realized
   $0.000\text{–}0.047$.

TPR (conditional on routing), FDR (solid = realized, dashed = the rule's own estimate averaged over all cases, with
the fallback's dashed line at its target $0.10$ and the $\lbrack 0.05, 0.15\rbrack$ routing window shaded), and
per-method Usage % vs. SNR.

![Biobank Screen-TRex (memory-mapped), single phenotype: TPR/FDR/Usage vs SNR](simulation_results/plots/scr_biobank_mmap_snr_n300_p1000_s10.png)

### Part 2 — Five Phenotypes Sharing One Design ($q = 5$, $s = 5$)

- **The fallback dominates, and more signal does not change that.** The classical T-Rex selector handles
   $82.4\%\text{–}100.0\%$ of all screenings ($100.0\%$ at $\mathrm{SNR} = 0.1$, $86.4\%$ at $\mathrm{SNR} = 5$),
   with Ordinary at $0.8\%\text{–}6.4\%$ and Bootstrap-CI at $7.2\%\text{–}14.4\%$ for $\mathrm{SNR} \ge 0.5$.
- **The rarely used screening routes are poorly calibrated.** For $\mathrm{SNR} \ge 0.5$ the realized FDR of
   the accepted screening results is $0.286\text{–}0.315$ (Ordinary, 1 to 8 cases per level) and
   $0.306\text{–}0.321$ (Bootstrap-CI), roughly twice the upper edge of the routing window, although every accepted
   case had an estimate inside it. Averaged over all cases the estimates are $0.179\text{–}0.188$ for Ordinary,
   above the upper edge of the window, and $0.140\text{–}0.168$ for Bootstrap-CI, around that edge. TPR is $1.000$
   for both rules from $\mathrm{SNR} = 1$ on. With all five true variables found, one false selection gives a false
   discovery proportion (FDP) of $1/6 \approx 0.17$, so a realized FDR near $0.3$ cannot come from single false
   selections alone.
- **The fallback remains reliable on the bulk of the traffic.** Its realized FDR is $0.004\text{–}0.025$ against
   a target of $0.10$, with TPR rising $0.010 \to 1.000$ across the sweep.
- **Memory mapping changes the footprint, and the tables show no systematic change in the statistics.** The Part 2
   Ordinary route here reads Usage $0.0/6.4/2.4/2.4/0.8\%$, FDR $0.000/0.315/0.315/0.286/0.286$ and estimate
   $0.565/0.188/0.179/0.183/0.182$, against demo 04's $0.0/5.6/6.4/2.4/1.6\%$,
   $0.000/0.311/0.297/0.286/0.286$ and $0.562/0.189/0.179/0.185/0.180$. In Part 2 the estimate rows of the two
   demos differ by at most $0.031$ and the routing shares by at most $4.0$ percentage points. The largest
   approximate binomial $z$ of a Part 2 Usage cell, treating the runs as independent and ignoring the shared design
   within a trial, is $1.54$ (Ordinary at $\mathrm{SNR} = 1$, 3 against 8 of 125 cases). Only the Part 1 split at
   $\mathrm{SNR} = 1$ reaches a $z$ above $2$. The tables carry no standard deviations, so the FDR differences of
   the small Ordinary route cannot be tested. Exact equality is not expected, because the selector is constructed
   with `seed = -1`, which the library resolves via `std::random_device`, so the two runs use different random
   experiments.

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
