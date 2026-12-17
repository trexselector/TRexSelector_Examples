# Demo 02: Monte Carlo Simulation with Fixed Support

## Purpose

The demo evaluates the performance of the Terminating-Random Experiments (T-Rex) selector across a range of
**Signal-to-Noise Ratios (SNR)** with a fixed true support, and it compares many base solvers. The performance
measures are the false discovery rate (FDR) and the true positive rate (TPR). This is the foundational empirical
validation demo of the classical T-Rex algorithm.

---

## Data Generation Parameters

- **Sample size**: $n = 300$
- **Number of features**: $p = 1{,}000$
- **True support**: a set of **10 unique random indices** drawn once (before the Monte Carlo (MC) loop) from
  `std::mt19937 rng(24)` via a uniform distribution over $\lbrace0, \ldots, p-1\rbrace$. The same support
  is reused across every solver, SNR level, and MC trial. It is **not** the first 10 features.
- **True coefficients**: fixed $\beta_j = 1$ (`rnd_coef = false`)
- **SNR range**: $\lbrace0.1, 0.5, 1.0, 2.0, 5.0\rbrace$
- **Monte Carlo repetitions**: `num_MC = 200` trials per solver × SNR level
- **Data-generating process (DGP)**:
  $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$, $\boldsymbol{\epsilon} \sim N(0, \sigma^2 I_n)$

`main()` runs only the high-dimensional configuration ($n = 300$, $p = 1{,}000$), while the low-dimensional call
($n = 1{,}000$, $p = 300$) is compiled but guarded by `if (false)`.

---

## Control Parameters

```txt
K = 20                           # Random experiments per T-loop iteration
max_dummy_multiplier = 10        # Max dummies L = 10p
use_max_T_stop = true            # Cap T ≤ ceil(n/2)
dummy_distribution = normal()    # Dummy predictors drawn from N(0,1)
lloop_strategy = STANDARD        # Fresh i.i.d. dummy matrix per L-loop iteration
tloop_stagnation_stop = true     # Early exit when R_mat stagnates
tloop_max_stagnant_steps = 7     # Stagnation window (7 consecutive unchanged iterations)
opt_thresh = 0.75                # Optimization grid point
parallel_rnd_experiments = false # Sequential random experiments
use_memory_mapping = false       # In-memory data
tFDR = 0.1                       # Target FDR control level
```

The MC loop itself is parallelized with Open Multi-Processing (OpenMP) (`TREX_NUM_WORKERS` threads, default 8).

---

## Solvers Compared

The shared list `make_default_solvers_to_test()` in `trex_sim_utils.hpp` provides **14** terminating base solvers
for the T-Rex selector. Their selections are **not** identical, because each solver drives a different path or
pursuit algorithm, so FDR and TPR differ across solvers.

- **TLARS** — least-angle regression (LARS)
- **TLASSO** — lasso
- **TENET** — elastic net ($\lambda_2 = 0.1$)
- **TSTAGEWISE** — forward stagewise
- **TSTEPWISE** — forward stepwise
- **TOMP** — orthogonal matching pursuit
- **TGP** — gradient pursuit
- **TACGP** — approximate conjugate gradient pursuit
- **TMP** — matching pursuit
- **TAFS_rho_0.3**, **TAFS_rho_1.0** — adaptive forward stepwise ($\rho_{\text{afs}} = 0.3$ and $1.0$)
- **TNCGMP_v1**, **TNCGMP_v0** — norm-corrective generalized matching pursuit (two variants)
- **TOOLS** — orthogonal least-squares

---

## Output Files

Both files are written to `simulation_results/data/`. Stems are built from `n`, `p`, and
the stagnation window (`tloop_max_stagnant_steps = 7`), prefixed with `demo_trex_02_mc_sim_fixed_support_`.

### Main Result File

**`demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7.txt`**

Aligned tabular format showing FDR and TPR for each solver across SNR levels:

```txt
======================================================================
=== T-Rex Results (averaged over 25 Monte Carlo runs) ===
======================================================================

  SNR                          0.10      0.50      1.00      2.00      5.00
---------------------------------------------------------------------------

TLARS
  FDR                        0.0400    0.0000    0.0319    0.0382    0.0109
  TPR                        0.0000    0.1840    0.7400    0.9800    1.0000

TLASSO
  FDR                        0.0400    0.0000    0.0274    0.0686    0.0218
  ...

... (12 more solvers)
```

Only FDR and TPR rows are printed for this demo (Avg L and Avg T are not computed here).

### Tidy-Format CSV

**`demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7.csv`**

Long/stacked format for R/Python plotting. The header column order is **`solver,metric,snr,value`** (metric before snr):

```txt
solver,metric,snr,value
TLARS,FDR,0.100000,...
TLARS,TPR,0.100000,...
TLARS,FDR,0.500000,...
TLARS,TPR,0.500000,...
...
```

---

## Results Visualization

The suite-level plotting module [../trex_plt_utils.py](../trex_plt_utils.py) renders the tidy comma-separated values
(CSV) file three ways into `simulation_results/plots/`, the interactive one only on request.

### Overview (all 14 solvers)

FDR and TPR versus SNR, all solvers on one pair of panels:

![FDR and TPR versus SNR for all 14 solvers](simulation_results/plots/demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7_fdr_tpr_vs_snr.png)

*Left:* FDR stays below the target `tFDR = 0.1` (black dotted line) across all SNR levels for every solver.
*Right:* TPR rises from near-zero at SNR 0.1 to near-perfect recovery by SNR 2.0.

### Grouped 2×2 view (de-cluttered)

The same data with the solvers split into two halves (columns) and FDR/TPR on the two rows. Each panel carries only
about 7 curves, which is easier to read where they bunch up, and both FDR panels share a y-scale.

![FDR and TPR versus SNR, solvers split across a 2x2 grid](simulation_results/plots/demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7_fdr_tpr_vs_snr_grouped.png)

### Interactive (Plotly HTML, on request)

`..._fdr_tpr_vs_snr.html` is a self-contained interactive figure — hover for exact
values and **click a solver in the legend to isolate its curve** in both panels.
Open it directly in a browser (it is not rendered inline on GitHub).
The `.html` figures are off by default and never committed, since each embeds a full copy
of plotly.js (about 5 MB). Run `./generate_plots.sh --plotly` to produce them locally.

```bash
open simulation_results/plots/demo_trex_02_mc_sim_fixed_support_trex_results_n300_p1000_stagnation_window_7_fdr_tpr_vs_snr.html
```

Vector `.pdf` copies of both static figures sit alongside the `.png` files.

### Regenerating the figures

The wrapper picks up the local `.venv` of the repository, so no manual path or `activate` is needed. By default it
produces the two static views (overview and grouped), and `--plotly` adds the interactive `.html` page.

```bash
# From this demo folder:
./generate_plots.sh                 # overview + grouped (png+pdf)
./generate_plots.sh --plotly        # plus the interactive html (not committed)
./generate_plots.sh --plotly-cdn    # tiny html that loads plotly.js from a CDN
./generate_plots.sh --tfdr 0.05     # e.g. a different target-FDR line
```

As a one-time setup, the plotter needs `matplotlib`, plus `plotly` for `--plotly` (the
repo `.venv` already ships `pandas`), so run `pip install matplotlib plotly`.

The underlying `../trex_plt_utils.py` serves every demo of this suite. Demos 02–05, 07 and 13–15 call it on their
tidy CSV, demos 09, 10 and 12 use its `sweep` mode and demo 08 its `scalability` mode. It infers the row colours from
the data and writes the figures into the `simulation_results/plots/` sibling of a `data/` CSV. It can also be called
directly on another results file.

```bash
python ../trex_plt_utils.py path/to/results.csv --title "..." --legend-title "..." --formats png pdf
```

---

## Running the Demo

```bash
./build/debug/bin/trex_selector_methods/ad/trex_core/demo_trex_02_mc_sim_fixed_support/demo_trex_02_mc_sim_fixed_support
```

The MC loop runs 200 trials × 5 SNR levels × 14 solvers, so wall-clock time depends heavily on the machine and thread
count.

---

## Key Findings

The recorded numbers come from a reduced run with 25 Monte Carlo trials on library commit f4424a5f (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

### FDR Control

- FDR stays **below the target $\mathrm{tFDR} = 0.1$ for every solver at every SNR level**, at most $0.069$
  (TLASSO at SNR 2.0).
- At low SNR the solvers select very few variables, so a single trial with a false selection moves the FDR by up
  to $1/25 = 0.04$. This is the value of every solver at SNR 0.1, while at SNR 0.5 the FDR is at most $0.008$.

### Power

- **Weak signals** (SNR 0.1): low TPR (little detected).
- **Moderate signals** (SNR 0.5–1.0): TPR increases smoothly.
- **Strong signals** (SNR 2.0+): TPR approaches near-perfect recovery.

### Solver Comparison

- The 14 solvers do **not** produce identical selections, so FDR/TPR curves differ between them.
- **Two groups separate at moderate SNR.** At SNR 1.0 the four LARS-path solvers (TLARS, TLASSO, TENET,
  TSTAGEWISE) reach a TPR of $0.68\text{–}0.74$ at an FDR of $0.024\text{–}0.032$, while the ten pursuit and
  forward-selection solvers reach $0.81\text{–}0.85$ at $0.009\text{–}0.023$. By SNR 2.0 every solver recovers
  at least $96.8\%$ of the support.
- The demo compares the statistical behaviour of the base solvers under a shared DGP and FDR target.

---

## Interpretation Guide

**What to look for:**

1. **FDR constraint satisfaction**: Is FDR $\leq \mathrm{tFDR}$ across SNR levels for each solver?
2. **Power progression**: Does TPR increase monotonically with SNR?
3. **Solver differences**: How do the FDR/TPR curves diverge across the 14 solvers?

**Typical use case:**

- Baseline validation of the algorithm implementation.
- Comparison of base solvers within the T-Rex framework.
- Parameter tuning (varying $\mathrm{tFDR}$, $K$, stagnation window).
