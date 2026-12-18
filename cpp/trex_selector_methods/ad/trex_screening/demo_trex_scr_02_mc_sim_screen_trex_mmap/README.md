# Demo 02: Screen-TRex with Memory-Mapped Dummy Matrices

## Purpose

The demo shows that the **memory-mapped Screen-TRex workflow** reproduces the in-memory baseline while keeping the
dummy (D) matrices on disk instead of in random-access memory (RAM).
The study is the same experiment as [Demo 01](../demo_trex_scr_01_mc_sim_screen_trex/README.md) — same
independent and identically distributed (i.i.d.) Gaussian design, same signal-to-noise ratio (SNR) sweep, same two
thresholding rules (**Ordinary** and **Bootstrap-CI**, the latter built on a bootstrap confidence interval (CI)) —
with the single change `TRexControl::use_memory_mapping = true`.
The point of this demo is therefore *equivalence at a lower memory footprint*, not a different statistical
regime, because memory mapping is what makes very large $p$ feasible on machines that cannot hold the dummy
matrices in RAM.
Screening returns a *candidate set*, and the false discovery rate (FDR) and the true positive rate (TPR) are evaluated
on the individual selected variables
(see [What is actually measured](../README.md#what-is-actually-measured-in-these-demos)).

---

## Data Generation Parameters (`make_iid_dgp`)

We consider the linear model:

```math
\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, \sigma_{\varepsilon}^2 \boldsymbol{I}_n)
```

- $\boldsymbol{y} \in \mathbb{R}^n$ is the response vector.
- $\boldsymbol{X} \in \mathbb{R}^{n \times p}$ is the design matrix.
- $\boldsymbol{\beta} \in \mathbb{R}^p$ is the coefficient vector, with $s$ nonzero entries.
- $\boldsymbol{\epsilon}$ is the noise vector, i.i.d. normal.
- $\sigma_{\varepsilon}^2$ is the noise variance, calibrated to achieve a target linear SNR.
- $n = 300$, $p = 1{,}000$, $s = 10$ (high-dimensional, $p > n$).

The design matrix has **no correlation structure**:

```math
X_{ij} \sim \mathcal{N}(0,1) \quad \text{i.i.d.}
```

- The active support is drawn uniformly at random *per Monte Carlo (MC) trial*, so the results are not tied to
   one support pattern.
- All active coefficients are $\beta_j = 1$. The support draw uses its own random number generator (RNG) seed,
   the trial seed plus `500000`, so it stays independent of the design and noise draws.

---

## Control Parameters

```text
K = 20                       # Random experiments per T-loop iteration
use_memory_mapping = true    # Dummy (D) matrices backed by on-disk files, not RAM
R_boot = 1000                # Bootstrap replicates (Bootstrap-CI rule only)
ci_grid_step = 0.001         # Bootstrap-CI threshold grid granularity
solver = TLARS               # T-Rex solver backend
MC = 200                     # Monte Carlo repetitions per grid point
```

Note that Screen-TRex has **no target-FDR parameter**, because unlike the classical Terminating-Random Experiments
(T-Rex) selector, screening
thresholds the voting statistic instead of calibrating to a user-specified level.

---

## Methods Compared

Two Screen-TRex thresholding rules [[1]](#references), both using `ScreeningMethod::TREX`:

- **Screen-TRex Ordinary** — selects $\lbrace j : \Phi_j > 0.5 \rbrace$, a simple majority vote of the random
   experiments.
- **Screen-TRex Bootstrap-CI** — builds a bootstrap confidence band around the estimated FDR curve
   (`R_boot = 1000` replicates) and picks its threshold from that band.

Both report an **estimated FDR** alongside the realized FDR/TPR.

---

## The Sweep

A single **SNR sweep** over $\mathrm{SNR} \in \lbrace0.01, 0.1, 0.2, 0.5, 0.6, 1, 2, 5\rbrace$, 200 MC trials per
point, with a fresh design, support, and noise draw in every trial — identical to Demo 01 apart from the
memory-mapped dummy storage.

---

## Output Files

Written to `simulation_results/data/`:

- `scr_screen_trex_mmap_snr_n300_p1000.txt` / `.csv` — FDR, TPR, and estimated FDR per method and SNR level.

Figures in Portable Network Graphics (PNG) and Portable Document Format (PDF) go to `simulation_results/plots/`,
produced by `./generate_plots.sh`.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_screening/demo_trex_scr_02_mc_sim_screen_trex_mmap/demo_trex_scr_02_mc_sim_screen_trex_mmap
./generate_plots.sh   # render the figure below from the saved CSV
```

---

## Simulation Results

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit a4c623c8 (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

- **Memory mapping changes the memory footprint, not the statistical behaviour.** Across the sweep the
   memory-mapped curves track the in-memory Demo 01 curves. For $\mathrm{SNR} \ge 0.5$ the Ordinary rule's TPR and
   the FDR of both rules differ by at most $0.023$. The Bootstrap-CI TPR, the noisiest series of both demos, differs
   by up to $0.15$ ($0.116$ here vs. $0.268$ in Demo 01 at $\mathrm{SNR} = 0.5$). It is the same procedure on the
   same statistics — only the D matrices live on disk.
- **Exact equality is not expected.** Both demos screen the same datasets (same trial seeds) but use
   nondeterministic selector seeds (the library resolves `seed = -1` via `std::random_device`), so the two runs
   draw different random experiments. The tables carry no standard deviations, so the gaps cannot be tested
   against MC noise, but at their size they give no sign of a discrepancy in the memory-mapped path.
- **The baseline conclusions carry over unchanged.** Screening does not keep the FDR at the target at low SNR — at
   $\mathrm{SNR} \le 0.2$ the realized FDR runs between $0.30$ and $0.40$ with TPR $\le 0.128$ — and both
   rules become reliable from $\mathrm{SNR} \ge 0.5$, where the Ordinary rule's FDR falls to $0.12\text{–}0.13$
   and settles around $0.05\text{–}0.08$ while its TPR climbs $0.460 \to 1.000$.
- **Bootstrap-CI remains the conservative rule, with lower FDR and clearly less power.** Its FDR stays at or below
   $0.051$ for $\mathrm{SNR} \ge 0.5$, less than half the Ordinary rule's up to $\mathrm{SNR} = 2$ and close to it
   at $\mathrm{SNR} = 5$ ($0.049$ vs. $0.055$). It pays for this with a wide mid-sweep TPR gap ($0.212$ vs. $0.828$
   at $\mathrm{SNR} = 1$), while at $\mathrm{SNR} = 5$ both rules recover all ten active variables.
- **The internal FDR estimate lies above the realized FDR once signal is present.** From $\mathrm{SNR} = 0.2$ on it
   does so for both rules (e.g. $0.113$ vs. $0.080$ for Ordinary at $\mathrm{SNR} = 1$), with the widest gap at
   $\mathrm{SNR} = 0.2$ ($0.447$ vs. $0.300$ for Ordinary). At $\mathrm{SNR} = 0.01$ it lies just below the realized
   FDR for both rules ($0.353$ vs. $0.360$ and $0.313$ vs. $0.320$), and so does the Bootstrap-CI estimate at
   $\mathrm{SNR} = 0.1$ ($0.313$ vs. $0.347$).

TPR (left) and FDR (right) vs. SNR, one line per thresholding rule. On the FDR panel the solid
line is the realized FDR and the dashed line the procedure's own estimated FDR.

![Memory-mapped Screen-TRex on an i.i.d. design: TPR/FDR vs SNR](simulation_results/plots/scr_screen_trex_mmap_snr_n300_p1000.png)

---

## References

1. Machkour, J., Muma, M., & Palomar, D. P., "False Discovery Rate Control for Fast Screening of
   Large-Scale Genomics Biobanks.", IEEE Statistical Signal Processing Workshop (SSP), 2023,
    pp. 666–670, IEEE.
    [DOI-Link](https://doi.org/10.1109/SSP53291.2023.10207957)
