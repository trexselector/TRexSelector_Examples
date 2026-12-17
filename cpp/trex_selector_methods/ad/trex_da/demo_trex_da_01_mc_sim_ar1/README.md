# Demo 01: DA-TRex+AR1 on AR(1) Toeplitz Data

The following demo presents Monte-Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments
(T-Rex) selector (DA-TRex) with the correction for the first-order autoregressive (AR(1)) model, **DA-TRex+AR1**. It
compares the selector with the **classical (no-DA) T-Rex selector** on AR(1) Toeplitz data:

- $n=300$, $p=1{,}000$, $s=10$, amplitude $3.0$,
- target false discovery rate (FDR) $\mathrm{tFDR}=0.2$, $K=20$ random experiments, $\mathrm{MC}=200$ per grid point,
- solvers TLARS / TAFS / TOMP, plus TLARS_STAG, TLARS with the T-loop stagnation stop (see the
  [suite README](../README.md)).

The greedy solvers use *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for TAFS/TOMP, `0` for TLARS), which
the [suite README](../README.md#da-trex-specific-concepts) explains.
TAFS additionally runs with its adaptive forward stepwise (AFS) shrinkage parameter `rho_afs = 0.3`
(`0` for TLARS/TOMP), which is why the figures label it `TAFS (rho = 0.3)`.
With this tie-breaking, **the four DA solvers keep the FDR at or below the target in all but three cells of the three
parts**. The three exceptions lie within the MC noise of 25 trials, DA-TLARS_STAG at $\mathrm{SNR}=0.5$ under Random
support ($0.256$) and TAFS and TOMP at gap=50 and $\rho = 0.9$ ($0.222$ and $0.203$). At gap=100 and $\rho = 0.9$, where
the greedy solvers keep power, TAFS ($0.18$) and TOMP ($0.13$) stay below the target and retain more power than
DA-TLARS, with a true positive rate (TPR) of $0.61$ and $0.65$ against $0.36$.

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

**Covariance model (AR(1) Toeplitz).** The rows of $X$ are independent and identically distributed (i.i.d.)
zero-mean Gaussian with autoregressive column dependence,

```math
X_{i,1} = \eta_{i,1}, \qquad
X_{i,j} = \rho\, X_{i,j-1} + \sqrt{1-\rho^2}\; \eta_{i,j}, \qquad
\eta_{i,j} \stackrel{\text{iid}}{\sim} \mathcal{N}(0,1),
```

so that

```math
\Sigma_{jk} = \rho^{|j-k|}
```

Neighboring columns are the strongest-correlated, and the correlation decays geometrically with index distance.

In the following we refer to a linear signal to noise ratio

```math
\mathrm{SNR} = \frac{\mathrm{Var}(X\beta)}{\sigma^2}
```

to assess the performance of the method.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_da/demo_trex_da_01_mc_sim_ar1/demo_trex_da_01_mc_sim_ar1
```

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh).

---

## Output Files

Data tables are written to `simulation_results/data/` (`.txt` pretty-printed, `.csv` tidy long format):

- `da_trex_mc_da_ar1_snr_capped.txt` / `.csv`
- `da_trex_mc_da_ar1_snr_random.txt` / `.csv`
- `da_trex_mc_da_ar1_rho_capped.txt` / `.csv`
- `da_trex_mc_da_ar1_rho_random.txt` / `.csv`
- `da_trex_mc_da_ar1_gap_rho.txt` / `.csv`

Figures (`.png` and `.pdf`) go to `simulation_results/plots/`. With `--plotly`, `./generate_plots.sh` also writes
interactive Plotly `.html` pages for the per-CSV overviews. They are not committed to the repository, since each
embeds a full copy of plotly.js (about 5 MB).

---

## Part 1 — SNR sweep (at $\rho = 0.7$)

DA-TRex+AR1 vs. base T-Rex over $\mathrm{SNR} \in \lbrace0.1, 0.2, 0.5, 1, 2, 5\rbrace$, CappedSpread vs. Random
support:

![SNR sweep by support placement](simulation_results/plots/da_trex_mc_da_ar1_snr_support_grid.png)

The four DA solvers keep the FDR at or below $\mathrm{tFDR}=0.2$ at every SNR under CappedSpread support (at most
$0.13$). Under Random support DA-TLARS_STAG reaches $0.26$ at $\mathrm{SNR}=0.5$ (standard deviation (sd) $0.32$ over
25 trials, within MC noise of the target), and the other three stay at or below $0.20$. Base T-Rex TLARS does not
keep the FDR at the target from $\mathrm{SNR}=0.5$ on (FDR $0.23\text{–}0.35$). The DA cost in TPR appears from
$\mathrm{SNR}=0.5$ on and is largest for TLARS, peaking at $\mathrm{SNR}=1$ (DA $0.50$ vs. base $0.83$ CappedSpread,
$0.43$ vs. $0.85$ Random). At $\mathrm{SNR}=2$ it is still $0.79$ vs. $0.99$ (CappedSpread) and $0.62$ vs. $1.00$
under Random support, where the active variables are not kept apart by construction. The greedy solvers pay less
(TOMP $0.96$ vs. $0.97$ CappedSpread and $0.74$ vs. $0.97$ Random). TLARS_STAG gives the same FDR and TPR as TLARS
within MC noise.

---

## Part 2 — $\rho$ sweep (at $\mathrm{SNR} = 2$)

DA-TRex+AR1 vs. base T-Rex over $\rho \in \lbrace0.0, 0.1, \dots, 0.9\rbrace$.

![rho sweep by support placement](simulation_results/plots/da_trex_mc_da_ar1_rho_support_grid.png)

- **CappedSpread (max_gap = 20), left column:** the $\rho = 0.9$ point is the **collapse regime** for this support
  gap $20 < \kappa = 38$, so all active variables fall inside each other's correction windows, DA suppresses
  everything (TPR $\approx 0$), and the tiny residual FDR values are rare lone-survivor events (binary per-trial
  false discovery proportion (FDP) — hence the large sd in the tables).
- **Random support, right column:** most actives stay isolated, so power persists to $\rho = 0.9$
  (TPR $0.32\text{–}0.34$ for the greedy DA solvers) while the FDR stays below the target ($0.12\text{–}0.16$). Base
  T-Rex TLARS climbs to $0.55$.
- **TLARS_STAG:** same power as DA-TLARS, while its T-loop stops after at most $6.5$ steps on average, where DA-TLARS
  averages up to $T \approx 36$ at $\rho = 0.9$ (CappedSpread). Its FDR is at most $0.11$ over both $\rho$ sweeps.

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
- **Random-support baseline (bottom row)** shows one line per method.
- **TPR heatmap** — the sharp $\kappa$-boundary cliff (gap $< \kappa \Rightarrow$ TPR $\approx 0$) is a structural
  property of the AR1 correction window, not a solver artifact.
- **FDR heatmap** — with the exchangeable-tie band, the wide-gap / $\text{high-}\rho$ corner
  (gap $= 100/50$, $\rho = 0.9$) stays near the target for TAFS ($0.18/0.22$) and TOMP ($0.13/0.20$). The gap $= 50$
  values lie within the MC noise of 25 trials (sd $\approx 0.16$). Without the band, collinear shadows (distance-1
  neighbors of true actives) pass the DA deflation under greedy winner-take-all selection.
- **Below the boundary** — where the support gap is smaller than $\kappa$, no true variable survives, and the four DA
  solvers raise false alarms in at most $8\,\%$ of the runs (TAFS, at most $4\,\%$ for the other three). At
  $\rho = 0.9$ (gap $\le 20$) none of them raises one.

---

## References

- Machkour, J., Muma, M., & Palomar, D. P., "FDR-Controlled Sparse Index Tracking with Autoregressive Stock
  Dependency Models", European Signal Processing Conference (EUSIPCO), 2024, pp. 2662–2666,
  [DOI link](https://ieeexplore.ieee.org/document/10715329).
