# Demo 01: DA-TRex+AR1 on AR(1) Toeplitz Data (Python)

The following demo presents Monte-Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments
(T-Rex) selector (DA-TRex) with the correction for the first-order autoregressive (AR(1)) model, **DA-TRex+AR1**. It
compares the selector with the **classical (no-DA) T-Rex selector** on AR(1) Toeplitz data:

- $n=300$, $p=1{,}000$, $s=10$, amplitude $3.0$,
- target false discovery rate (FDR) $\mathrm{tFDR}=0.2$, $K=20$ random experiments, $\mathrm{MC}=200$ per grid point,
- solvers TLARS / TAFS / TOMP, plus TLARS_STAG, TLARS with the T-loop stagnation stop (see the
  [suite README](../README.md)).

Python port of the C++ demo
[cpp/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1](../../../../../cpp/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1/README.md),
with the same data-generating process (DGP), control parameters, sweep axes, console summaries, and result-file
naming. The numbers below are this Python run's own results. They agree with the C++ reference up to MC
noise, because the random number generator (RNG) streams are independent. Over the 1,152 FDR and true positive rate
(TPR) cells of the demo the mean gap $|P - C|$ to the C++ run is $0.019$, and 5 cells differ by more than three
combined MC standard errors.

The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for TAFS/TOMP, `0` for TLARS and
TLARS_STAG), which the [suite README](../README.md#da-trex-specific-concepts) explains.
TAFS additionally runs with its adaptive forward stepwise (AFS) shrinkage parameter `rho_afs = 0.3`
(`0` for TLARS, TLARS_STAG and TOMP), which is why the figures label it `TAFS (rho = 0.3)`.
With this tie-breaking, **the four DA solvers keep the FDR at or below the target in all but three cells of the three
parts**. The three exceptions sit at $\rho = 0.9$ in Part 3 and lie within the MC noise of 25 trials, TAFS at gap=50
($0.210$) and TAFS and TOMP in the Random-support column ($0.232$ and $0.279$, while Part 2 measures $0.15$ and $0.09$
for the same setting). At gap=100 and $\rho = 0.9$, where the greedy solvers keep power, TAFS and TOMP stay below the
target ($0.13$ each) and retain more power than DA-TLARS (TPR $0.68$ and $0.72$ vs. $0.48$).

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

---

## Setup — data generating process and selector configuration

**Linear model.** Each MC trial draws

```math
y = X\beta + \varepsilon, \qquad X \in \mathbb{R}^{n \times p},\; n = 300,\; p = 1{,}000,
```

where $\beta$ has $s = 10$ nonzero entries of amplitude $3.0$ on the support (placed by the `CappedSpread` or
`Random` policy, see the parts below) and $\varepsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)$ with
the noise variance calibrated to the target signal-to-noise ratio (SNR),
$\sigma^2 = \widehat{\mathrm{Var}}(X\beta) / \mathrm{SNR}$.

**Covariance model (AR(1) Toeplitz).** The generator `dgp_ar1_snr` draws the rows of $X$ independent and identically
distributed (i.i.d.) zero-mean Gaussian with autoregressive column dependence,

```math
X_{i,1} = \eta_{i,1}, \qquad
X_{i,j} = \rho\, X_{i,j-1} + \sqrt{1-\rho^2}\; \eta_{i,j}, \qquad
\eta_{i,j} \stackrel{\text{iid}}{\sim} \mathcal{N}(0,1),
```

so that

```math
\Sigma_{jk} = \rho^{|j-k|}
```

— neighboring columns are the strongest-correlated, decaying geometrically with index distance.

![Design-matrix correlation — AR(1) Toeplitz, rho=0.7, leading 150×150 block, natural order (no clustering)](../dgp_corr_plots/da_ar1.png)

Empirical Pearson correlation of an exemplary design drawn from this DGP (`dgp_ar1_snr`, seed 2026), in
**natural variable order — no hierarchical clustering**. The red band fading off the diagonal is the
$\rho^{|j-k|}$ decay, and only the leading 150×150 block of the $p=1{,}000$ design is shown so that band stays
legible. One figure per DGP lives in [`../dgp_corr_plots/`](../dgp_corr_plots/). Regenerate the whole suite
with [`../generate_corr_plots.sh`](../generate_corr_plots.sh) (shared plotter
[`../../../corr_plt_utils.py`](../../../corr_plt_utils.py)).

In the following we refer to a linear signal to noise ratio

```math
\mathrm{SNR} = \frac{\mathrm{Var}(X\beta)}{\sigma^2}
```

to assess the performance of the method.

---

## Running the Demo

```bash
python Python/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1/demo_trex_da_01_mc_sim_ar1.py
```

- The three parts are toggled by the `RUN_PART_*` flags at the top of the file (all `True`, mirroring the C++
  `if (true)` toggles). Reduce `NUM_MC` to preview.
- The file inserts its own folder and the parent suite directory into `sys.path`, so the shared `dgp_generators` /
  `da_sim_common` modules resolve in the demo *and* in the spawned workers. Run the demo as a file, not piped via
  `python -`.
- MC trials run in parallel through `concurrent.futures.ProcessPoolExecutor`, with one persistent pool per
  run of `TREX_NUM_WORKERS` worker processes (8 by default, every available core for `0`).
- Support and group indices are **0-based**.

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh), which drives the suite plotting module
[`../trex_da_plt_utils.py`](../trex_da_plt_utils.py) through the repo-root `.venv`
(`pip install matplotlib pandas plotly`):

```bash
./generate_plots.sh                 # this demo's full figure set
./generate_plots.sh --plotly        # plus the interactive html (not committed)
./generate_plots.sh <other.csv>     # just that CSV (default FDR/TPR mode)
./generate_plots.sh --formats png   # extra args pass through to the plotter
```

---

## Output Files

Data tables are written to `simulation_results/data/` (`.txt` pretty-printed, `.csv` tidy long format):

- `da_trex_mc_da_ar1_snr_capped.txt` / `.csv`
- `da_trex_mc_da_ar1_snr_random.txt` / `.csv`
- `da_trex_mc_da_ar1_rho_capped.txt` / `.csv`
- `da_trex_mc_da_ar1_rho_random.txt` / `.csv`
- `da_trex_mc_da_ar1_gap_rho.txt` / `.csv`

Figures in Portable Network Graphics (PNG) and Portable Document Format (PDF) go to `simulation_results/plots/`.
With `--plotly`, `./generate_plots.sh` also writes interactive Plotly `.html` pages for the per-CSV overviews. They
are not committed to the repository, since each embeds a full copy of plotly.js (about 5 MB).

---

## Part 1 — SNR sweep (at $\rho = 0.7$)

DA-TRex+AR1 vs. base T-Rex over $\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 1, 2, 5\rbrace$, CappedSpread vs. Random
support:

![SNR sweep by support placement](simulation_results/plots/da_trex_mc_da_ar1_snr_support_grid.png)

All four DA solvers keep the FDR at or below $\mathrm{tFDR}=0.2$ at every SNR (worst cell $0.18$, DA-TOMP at
$\mathrm{SNR}=0.2$ under CappedSpread support), while base T-Rex TLARS does not keep the FDR at the target from
$\mathrm{SNR}=0.5$ on (FDR $0.23\text{–}0.31$). The DA cost in TPR appears from $\mathrm{SNR}=0.5$ on and is largest
for TLARS at $\mathrm{SNR}=1$ and $2$. At $\mathrm{SNR}=1$ DA-TLARS reaches $0.54$ vs. base $0.86$ (CappedSpread) and
$0.50$ vs. $0.86$ (Random), and at $\mathrm{SNR}=2$ it is still $0.83$ vs. $1.00$ (CappedSpread) and $0.62$ vs.
$1.00$ under Random support, where the active variables are not kept apart by construction. The greedy solvers pay
less (TOMP $0.97$ vs. $0.99$ CappedSpread and $0.76$ vs. $0.97$ Random at $\mathrm{SNR}=2$). TLARS_STAG gives the same
FDR and TPR as TLARS within MC noise, in the DA rows and in the base rows.

---

## Part 2 — $\rho$ sweep (at $\mathrm{SNR} = 2$)

DA-TRex+AR1 vs. base T-Rex over $\rho \in \lbrace0.0, 0.1, \dots, 0.9\rbrace$.

![rho sweep by support placement](simulation_results/plots/da_trex_mc_da_ar1_rho_support_grid.png)

- **CappedSpread (max_gap = 20), left column:** the $\rho = 0.9$ point is the **collapse regime** for this support
  gap $20 < \kappa = 38$, so all active variables fall inside each other's correction windows and DA suppresses
  everything (TPR $= 0$). A residual FDR there would come from rare lone-survivor runs with a binary per-trial false
  discovery proportion (FDP), and in this run none of the four DA solvers raises one.
- **Random support, right column:** most actives stay isolated, so power persists to $\rho = 0.9$
  (TPR $0.32\text{–}0.35$ for the greedy DA solvers) while the FDR stays below the target ($0.09\text{–}0.15$). Base
  T-Rex TLARS climbs to $0.50$.
- **TLARS_STAG:** same power as DA-TLARS, while its T-loop stops after at most $5.9$ steps on average, where DA-TLARS
  averages up to $T \approx 42$ at $\rho = 0.9$. Its FDR is at most $0.10$ over both $\rho$ sweeps.

---

## Part 3 — 2D gap × $\rho$ study ($\mathrm{SNR} = 2$)

`CappedSpread(gap)` for gap $\in \lbrace100, 50, 20, 15, 10, 5, 1\rbrace$ plus a Random-support column, over the
full $\rho$ grid, per solver. The overlaid $\kappa$-boundary ($\kappa = \lceil \log \varepsilon / \log \rho \rceil$,
$\varepsilon = 0.02$) marks where active variables enter each other's DA correction windows, so below it TPR collapses
by construction.

![gap x rho study](simulation_results/plots/da_trex_mc_da_ar1_gap_rho.png)

- **Heatmaps (top row)** show the **mean over the four DA solvers** per (gap, $\rho$) cell, and the dashed
  $\kappa$-boundary is the DA correction-window threshold gap $= \lceil \log 0.02 / \log \rho \rceil$
  ($\varepsilon = 0.02$ = `rho_thresh_da`) — a property of the correction itself, identical for all four solvers.
- **Random-support baseline (bottom row)** shows one line per method. There TAFS and TOMP end at $0.23$ and $0.28$ at
  $\rho = 0.9$, above the target but within about 1.5 MC standard errors ($0.05$ at 25 trials), while Part 2
  measures $0.15$ and $0.09$ for the same setting with other random draws.
- **TPR heatmap** — the sharp $\kappa$-boundary cliff (gap $< \kappa \Rightarrow$ TPR $\approx 0$) is a structural
  property of the AR1 correction window, not a solver artifact. At $\rho = 0.9$ the mean true positive proportion
  (TPP) drops from $0.52$ and $0.60$ (gap $= 50/100$, above the boundary) to $0$ at gap $= 20$.
- **FDR heatmap** — with the exchangeable-tie band, the wide-gap / $\text{high-}\rho$ corner
  (gap $= 100/50$, $\rho = 0.9$) stays near the target for TAFS ($0.13/0.21$) and TOMP ($0.13/0.19$). Without the
  band, collinear shadows (distance-1 neighbors of true actives) pass the DA deflation under greedy winner-take-all
  selection.
- **Below the boundary** — where the support gap is smaller than $\kappa$, no true variable survives, and the four DA
  solvers raise false alarms in at most $4\,\%$ of the runs (one run in 25). At $\rho = 0.9$ (gap $\le 20$) only TAFS
  raises one, in one run at gap $= 20$.

---

## References

- Machkour, J., Muma, M., & Palomar, D. P., "FDR-Controlled Sparse Index Tracking with Autoregressive Stock
  Dependency Models", European Signal Processing Conference (EUSIPCO), 2024, pp. 2662–2666,
  [DOI link](https://ieeexplore.ieee.org/document/10715329).
