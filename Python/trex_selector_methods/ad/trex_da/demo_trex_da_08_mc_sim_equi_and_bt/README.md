# Demo 08: DA-TRex+EQUI on Equicorrelated Data — 2D SNR × ρ Sweep (Python)

Monte-Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
the equicorrelation (EQUI) correction, **DA-TRex+EQUI**, against the **classical (no-DA) T-Rex selector** on
equicorrelated data. The demo runs one 2D sweep. For each signal-to-noise ratio (SNR) column in
$\lbrace0.5, 1, 2, 5\rbrace$, it runs a full $\rho$ sweep over $\lbrace0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.7, 0.9\rbrace$,
dense near $0$ to locate the DA suppression cliff.

Common configuration:

- $n=300$, $p=1{,}000$, $s=10$, amplitude $3.0$, `Random` support with a full redraw per trial,
- target false discovery rate (FDR) $\mathrm{tFDR}=0.2$, $K=20$ random experiments, $\mathrm{MC}=200$ per grid point,
- solvers TLARS / TAFS / TOMP with *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for the greedy solvers
  TAFS/TOMP, `0` for the path solver TLARS), plus TLARS_STAG (TLARS with the T-loop stagnation stop on, window 7),
- each with its base (no-DA) T-Rex comparison row, 8 method rows per grid point.

TAFS additionally runs with its adaptive forward stepwise (AFS) shrinkage parameter `rho_afs = 0.3` (`0` for
TLARS/TOMP), which is why the figures label it `TAFS (rho = 0.3)`.

Python port of the C++ demo
[cpp/trex_selector_methods/ad/trex_da/demo_trex_da_08_mc_sim_equi_and_bt](../../../../../cpp/trex_selector_methods/ad/trex_da/demo_trex_da_08_mc_sim_equi_and_bt/README.md),
with the same data-generating process (DGP), control parameters, sweep axes, console summaries, and result-file
naming. The folder name "equi_and_bt" matches C++, and the binary-tree (BT) method runs on block designs in
Demos 02–05. The numbers below are this Python run's own results. They agree with the C++ reference up to
MC noise, because the random number generator (RNG) streams are independent. Over the 512 FDR and true positive
rate (TPR) cells of the demo the mean gap $|P - C|$ to the C++ run is $0.014$, and no cell differs by more than three
combined MC standard errors.

> **Purpose**: Equicorrelation is the stress case of the `trex_da` framework — every column loads
> on one shared factor, so there is no "distance" to exploit the way the first-order autoregressive (AR(1)) model
> has, and **individual variable selection is structurally infeasible for any method**. The 2D layout shows three
> facts:
>
> 1. the DA suppression cliff sits at very small $\rho$,
> 2. it is SNR-independent, so signal strength never rescues it,
> 3. at $\rho = 0$ everything works, which anchors the comparison.
>
> DA-EQUI fails *safe* (selects nothing), while base T-Rex fails *unsafe* (FDR far above target).

---

## Setup — data generating process

### Sparse linear model and SNR control

Each MC trial draws

```math
\boldsymbol{y} = \boldsymbol{X} \boldsymbol{\beta} + \boldsymbol{\varepsilon},
\qquad \boldsymbol{\varepsilon} \sim \mathcal{N}(0,\,\sigma^2 \boldsymbol{I}_n),
\quad \boldsymbol{\varepsilon} \perp \boldsymbol{X},
```

with a **sparse coefficient vector** $\boldsymbol{\beta} \in \mathbb{R}^p$ whose support and
sparsity level are

```math
\mathcal{S} = \operatorname{supp}(\boldsymbol{\beta}) = \{j : \beta_j \neq 0\},
\qquad s = |\mathcal{S}| = 10 \ll p,
```

all active coefficients set to amplitude $3.0$, support placed by the `Random` policy with a full
redraw per trial (0-based indices). The noise variance is calibrated to the target signal-to-noise
ratio,

```math
\mathrm{SNR} = \frac{\operatorname{Var}(\boldsymbol{X} \boldsymbol{\beta})}{\sigma^{2}},
\qquad \sigma^2 = \widehat{\operatorname{Var}}(\boldsymbol{X}\boldsymbol{\beta}) / \mathrm{SNR}.
```

### Equicorrelation (`dgp_equi_snr`)

$n$ observations on $p$ predictors are generated through a **single latent factor model**:

```math
X_{i,j} = \sqrt{\rho}\, f_i + \sqrt{1-\rho}\, \eta_{i,j},
\qquad f_i \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0,1),
\quad \eta_{i,j} \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0,1),
```

with all variables mutually independent. Each row

```math
\boldsymbol{x}_i = (X_{i,1},\ldots,X_{i,p})^\top
```

is then an independent and identically distributed (i.i.d.) draw from a zero-mean Gaussian with **compound
symmetry** covariance

```math
\boldsymbol{\Sigma}_{\text{equi}} =
(1 - \rho) \, \boldsymbol{I}_p + \rho \, \mathbf{1}_p \mathbf{1}_p^{\top},
\qquad [\boldsymbol{\Sigma}_{\text{equi}}]_{jj} = 1 \;\forall j,
```

valid for $\rho \in \left(-\tfrac{1}{p-1},\, 1\right)$ (the demo uses $\rho \in [0, 0.9]$). The
eigenstructure is fully explicit:

```math
\begin{aligned}
\lambda_1 &= 1 + (p-1)\rho && \text{multiplicity 1 (eigenvector } \mathbf{1}_p/\sqrt{p}) \\
\lambda_2 &= 1 - \rho && \text{multiplicity } p-1
\end{aligned}
```

When $\rho \leq \rho_{\text{thr\_DA}}$ the single factor is negligible. As $\rho \to 1$ the $p-1$
minor eigenvalues collapse to zero, the predictor matrix becomes rank-1, and the regression is
unidentifiable — unlike AR(1), the correlation is *uniform* across all variable pairs, so there is
no isolation of actives by index distance. The shared factor puts every variable inside every
other variable's DA correction set, and the correction deflates all candidates at once.

![Design-matrix correlation — equicorrelated design](../dgp_corr_plots/da_equi.png)

Empirical Pearson correlation of an exemplary design drawn from this DGP ($\rho = 0.25$, $n=300$,
$p=1{,}000$, seed 2026), in **natural variable order — no hierarchical clustering**. It shows a uniform positive
wash over the *entire* matrix, with no structure to localize. Regenerate the per-DGP figures with
[`../generate_corr_plots.sh`](../generate_corr_plots.sh) (shared plotter
[`../../../corr_plt_utils.py`](../../../corr_plt_utils.py)).

### Sweep design

- **Outer loop (SNR columns)**: $\mathrm{SNR} \in \lbrace0.5, 1, 2, 5\rbrace$, one output file pair per
  column, disjoint seed blocks per column (statistically independent columns).
- **Inner sweep ($\rho$)**: $\rho \in \lbrace0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.7, 0.9\rbrace$ — front-loaded
  at small $\rho$, where the suppression cliff is expected somewhere in $(0, 0.1]$.

---

## Reference behavior

- **C++ 2D sweep** (the direct reference for this port): same cliff position and the same
  base-T-Rex failure pattern at $n=300$, $p=1{,}000$.

---

## Running the Demo

```bash
python Python/trex_selector_methods/ad/trex_da/demo_trex_da_08_mc_sim_equi_and_bt/demo_trex_da_08_mc_sim_equi_and_bt.py
```

- Reduce `NUM_MC` to preview.
- The file inserts its own folder and the parent suite directory into `sys.path`, so `dgp_generators` /
  `da_sim_common` resolve in the demo *and* in the spawned workers. Run it as a file, not piped via `python -`.
- MC trials run in parallel through `concurrent.futures.ProcessPoolExecutor` on `TREX_NUM_WORKERS` worker
  processes (default 8, and `0` uses every usable core, see `resolve_workers()` in
  [`../da_sim_common.py`](../da_sim_common.py)).

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh), which drives the suite plotting module
[`../trex_da_plt_utils.py`](../trex_da_plt_utils.py) through the repo-root `.venv`
(`pip install matplotlib pandas plotly`).

---

## Output Files

Data tables are written to `simulation_results/data/` (`.txt` pretty-printed, `.csv` tidy long
format), one pair per SNR column:

- `da_trex_mc_da_equi_rho_snr0p5.txt` / `.csv`
- `da_trex_mc_da_equi_rho_snr1.txt` / `.csv`
- `da_trex_mc_da_equi_rho_snr2.txt` / `.csv`
- `da_trex_mc_da_equi_rho_snr5.txt` / `.csv`

The single figure goes to `simulation_results/plots/`:

- `da_trex_mc_da_equi_rho_snr_grid.png` / `.pdf` — a 2×4 grid with rows = FDR / TPR,
  columns = SNR, and x-axis = $\rho$ on a square-root scale so the dense $\text{low-}\rho$ cliff region stays
  readable.

`./generate_plots.sh <csv>` renders a per-CSV overview of a single file on demand.

---

## Results

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

![Equi 2D sweep: rho by SNR](simulation_results/plots/da_trex_mc_da_equi_rho_snr_grid.png)

- **The DA suppression cliff sits at the first nonzero grid point, $\rho = 0.025$, in every SNR
  column.** At $\rho = 0$ all four DA solvers keep the FDR below the target (FDR $0.07\text{–}0.14$) with the power
  the SNR allows (TPR $0.30\text{–}0.37$ at SNR $0.5$, $0.87\text{–}0.95$ at SNR $1$, $1.00$ at SNR $2/5$). At
  $\rho = 0.025$ they are already dead (TPR $\leq 0.020$, FDR $\leq 0.026$, DA-TLARS almost always runs into the cap
  of $T = 150$ dummies), and from $\rho = 0.05$ on DA-TLARS, DA-TAFS and DA-TLARS_STAG select nothing, while DA-TOMP
  keeps its TPR at or below $0.004$. **Signal strength never moves the cliff** — it only
  changes how much power is lost at it. DA-EQUI works only where no correction is needed.
- **Base T-Rex TLARS fails unsafe from the same grid point**: FDR $0.35\text{–}0.39$ at
  $\rho = 0.025$, climbing monotonically to $0.91\text{–}0.97$ at $\rho = 0.9$ in every column — at
  SNR $5$, $\rho = 0.4$ it finds essentially all actives (TPR $0.99$) buried in garbage
  (FDR $0.815$).
- **High-SNR nuance on the greedy base side**: at SNR $= 5$, base TOMP keeps the FDR at or below the target at
  *every* $\rho$ (FDR $\leq 0.11$) with full power through $\rho = 0.2$ (TPR $\geq 0.988$, and $0.67$ at
  $\rho = 0.4$), and base TAFS is at/near the limit up to $\rho \approx 0.4$
  (FDR $0.12\text{–}0.24$). At lower SNR both violate early. At SNR $0.5$ base TAFS and base TOMP exceed the target
  from $\rho = 0.05$ on, and at SNR $1$ base TAFS does from $\rho = 0.1$ on and base TOMP at $\rho = 0.1\text{–}0.4$
  and $0.9$. So for moderate equicorrelation and strong signal, plain greedy T-Rex (TOMP) is the most reliable
  selector, while the DA-EQUI correction selects almost nothing there. Base TAFS is usable as well where the signal
  is strong and $\rho$ small (FDR at most $0.179$ with TPR at least $0.996$ at SNR $5$, $\rho \leq 0.2$, and at most
  $0.130$ with TPR at least $0.98$ at SNR $2$, $\rho \leq 0.1$).
- **TLARS_STAG matches TLARS in both rows.** With the stagnation stop, FDR and TPR differ from TLARS by at most
  $0.018$ and $0.024$, while the T-loop of the DA row stops after about $8$ steps instead of running into the cap of
  $150$, and the base row's median $T$ drops from $43$ to $10$.
- **DA-TOMP raises false alarms at high $\rho$ and low SNR.** At SNR $0.5$ its FDR is $0.24$ at $\rho = 0.7$ and
  $0.28$ at $\rho = 0.9$, while it finds essentially no true variable there (TPR $\leq 0.004$). At $\rho = 0.9$
  the rate falls with the SNR to $0.24$, $0.08$ and $0.08$ at SNR $1$, $2$ and $5$. In all these cells the
  per-run false discovery proportion (FDP) is either $0$ or $1$, so `sd_FDR` matches
  $\sqrt{\mathrm{FDR}\,(1 - \mathrm{FDR})}$. The C++ README explains this
  [false-alarm plateau of
  DA-TOMP](../../../../../cpp/trex_selector_methods/ad/trex_da/demo_trex_da_08_mc_sim_equi_and_bt/README.md#the-false-alarm-plateau-of-da-tomp)
  (a lone winner passes the EQUI correction, and exchangeable tie-breaking holds its rate near the target). With 25
  runs these cells carry an MC standard error of about $0.09$, so the $0.24$ and $0.28$ lie within noise of the
  target.

**Bottom line**: equicorrelation defeats individual variable selection for the DA framework —
DA-EQUI fails *safe* (selects nothing for any $\rho \geq 0.025$, regardless of SNR, apart from the false-alarm
plateau of DA-TOMP above), base T-Rex TLARS fails *unsafe* (FDR up to $0.97$). The demo's value is documenting this
boundary of the method precisely.
