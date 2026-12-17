# Demo 08: DA-TRex+EQUI on Equicorrelated Data — 2D SNR × ρ Sweep

Monte-Carlo (MC) results for the dependency-aware (DA) Terminating-Random Experiments (T-Rex) selector (DA-TRex) with
the equicorrelation (EQUI) correction, **DA-TRex+EQUI**, against the **classical (no-DA) T-Rex selector** on
equicorrelated data. The demo runs one 2D sweep. For each signal-to-noise ratio (SNR) column in
$\lbrace0.5, 1, 2, 5\rbrace$, it runs a full $\rho$ sweep over $\lbrace0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.7, 0.9\rbrace$,
dense near $0$ to locate the DA suppression cliff.

Common configuration:

- $n=300$, $p=1{,}000$, $s=10$, amplitude $3.0$, `Random` support with a full redraw per trial,
- target false discovery rate (FDR) $\mathrm{tFDR}=0.2$, $K=20$ random experiments, $\mathrm{MC}=200$ per grid point,
- solvers TLARS / TAFS / TOMP with *exchangeable tie-breaking* (`exch_tie_alpha = 0.25` for the greedy solvers
  TAFS/TOMP, `0` for the path solver TLARS), plus TLARS_STAG (TLARS with the T-loop stagnation stop, window 7),
- each with its base (no-DA) T-Rex comparison row, 8 method rows per grid point.

TAFS additionally runs with its adaptive forward stepwise (AFS) shrinkage parameter `rho_afs = 0.3` (`0` for
TLARS/TOMP), which is why the figures label it `TAFS (rho = 0.3)`.

The R and Python versions live in the folders of the same name
([R](../../../../../R/trex_selector_methods/ad/trex_da/demo_trex_da_08_mc_sim_equi_and_bt/),
[Python](../../../../../Python/trex_selector_methods/ad/trex_da/demo_trex_da_08_mc_sim_equi_and_bt/)).

> **Purpose**: Equicorrelation is the stress case of the `trex_da` framework — every column loads
> on one shared factor, so there is no "distance" to exploit the way the first-order autoregressive (AR(1)) model has,
> and **individual variable selection is structurally infeasible for any method**. The 2D layout shows three facts:
>
> 1. the DA suppression cliff sits at very small $\rho$,
> 2. it is SNR-independent, so signal strength never rescues it,
> 3. at $\rho = 0$ everything works, which anchors the comparison.
>
> DA-EQUI fails *safe* (selects nothing), while base T-Rex fails *unsafe* (FDR far above target).
>
> **Scope note**: the binary-tree (BT) method runs on block designs in Demos 02–05.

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
redraw per trial. The noise variance is calibrated to the target SNR,

```math
\mathrm{SNR} = \frac{\operatorname{Var}(\boldsymbol{X} \boldsymbol{\beta})}{\sigma^{2}},
\qquad \sigma^2 = \widehat{\operatorname{Var}}(\boldsymbol{X}\boldsymbol{\beta}) / \mathrm{SNR}.
```

### Equicorrelation (`dgp_equi`)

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

is then an independent and identically distributed (i.i.d.) draw from a zero-mean Gaussian with **compound symmetry**
covariance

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

### Sweep design

- **Outer loop (SNR columns)**: $\mathrm{SNR} \in \lbrace0.5, 1, 2, 5\rbrace$, one output file pair per
  column, disjoint seed blocks per column (statistically independent columns).
- **Inner sweep ($\rho$)**: $\rho \in \lbrace0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.7, 0.9\rbrace$ — front-loaded
  at small $\rho$, where the suppression cliff is expected somewhere in $(0, 0.1]$.

---

## Running the Demo

```bash
./build/release/bin/trex_selector_methods/ad/trex_da/demo_trex_da_08_mc_sim_equi_and_bt/demo_trex_da_08_mc_sim_equi_and_bt
```

Afterwards, regenerate the figures from the comma-separated values (CSV) files with
[`generate_plots.sh`](generate_plots.sh).

---

## Output Files

Data tables are written to `simulation_results/data/` (`.txt` pretty-printed, `.csv` tidy long
format), one pair per SNR column:

- `da_trex_mc_da_equi_rho_snr0p5.txt` / `.csv`
- `da_trex_mc_da_equi_rho_snr1.txt` / `.csv`
- `da_trex_mc_da_equi_rho_snr2.txt` / `.csv`
- `da_trex_mc_da_equi_rho_snr5.txt` / `.csv`

The single figure goes to `simulation_results/plots/`:

- `da_trex_mc_da_equi_rho_snr_grid.png` / `.pdf` — a 2×4 grid with rows = FDR / true positive rate (TPR),
  columns = SNR, and x-axis = $\rho$ on a square-root scale so the dense $\text{low-}\rho$ cliff region stays
  readable.

`./generate_plots.sh <csv>` renders a per-CSV overview of a single file on demand.

---

## Results

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit `f4424a5f` (C++ 1.1.0,
R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

![Equi 2D sweep: rho by SNR](simulation_results/plots/da_trex_mc_da_equi_rho_snr_grid.png)

- **The DA suppression cliff sits at the first nonzero grid point, $\rho = 0.025$, in every SNR
  column.** At $\rho = 0$ all four DA solvers keep the FDR below the target (FDR $0.05\text{–}0.18$) with the power
  the SNR allows (TPR $0.33\text{–}0.46$ at SNR $0.5$, $0.80\text{–}0.94$ at SNR $1$, $1.00$ at SNR $2/5$). At
  $\rho = 0.025$ they are already dead (TPR $0$, TLARS consuming all $T = 150$ dummies), and from $\rho = 0.05$ on
  the TPR stays at or below $0.004$. **Signal strength never moves
  the cliff** — it only changes how much power is lost at it. DA-EQUI works only where no
  correction is needed.
- **Base T-Rex TLARS fails unsafe from the same grid point**: FDR $0.37\text{–}0.42$ at
  $\rho = 0.025$, climbing almost monotonically to $0.92\text{–}0.97$ at $\rho = 0.9$ in every column — at
  SNR $5$, $\rho = 0.4$ it finds essentially all actives (TPR $0.98$) buried in garbage
  (FDR $0.83$).
- **High-SNR nuance on the greedy base side**: at SNR $= 5$, base TOMP keeps the FDR at or below the target at
  *every* $\rho$ (FDR $\le 0.11$) with full power through $\rho = 0.2$ (TPR $\ge 0.988$, and $0.64$ at
  $\rho = 0.4$), and base TAFS stays near the limit from $\rho = 0.1$ to $0.4$ (FDR $0.15\text{–}0.19$). At lower
  SNR both violate early. At SNR $0.5$ base TAFS exceeds the target from $\rho = 0.05$ on and base TOMP from
  $\rho = 0.1$ ($0.158$ at $\rho = 0.05$), and at SNR $1$ base TAFS does from $\rho = 0.1$ and base TOMP from
  $\rho = 0.2$. So for moderate equicorrelation and strong signal, plain greedy T-Rex (TOMP) is the most reliable
  selector, while the DA-EQUI correction selects almost nothing there.
- **TLARS_STAG matches TLARS in both rows.** With the stagnation stop, FDR and TPR differ from TLARS by at most
  $0.05$, while the T-loop of the DA row stops after at most $8$ steps instead of running into the cap of $150$, and
  the base row's median $T$ drops from $56$ to $10$.
- **DA-TOMP raises false alarms at high $\rho$ and low SNR.** At $\rho = 0.9$ its FDR is $0.20$, $0.24$ and $0.16$
  at SNR $0.5$, $1$ and $2$ (and $0$ at SNR $5$), and at SNR $0.5$ it is $0.20$ at $\rho = 0.7$ as well, while it
  finds no true variable there. With 25 runs each of these cells carries an MC standard error of about $0.08$. The
  next section explains this false-alarm plateau, which sits at about the target level.

**Bottom line**: equicorrelation defeats individual variable selection for the DA framework —
DA-EQUI fails *safe* (selects nothing for any $\rho \ge 0.025$, regardless of SNR, apart from the false-alarm
plateau of DA-TOMP below), base T-Rex TLARS fails *unsafe* (FDR up to $0.97$). The demo's value is documenting this
boundary of the method precisely.

---

## The false-alarm plateau of DA-TOMP

Where DA-TOMP finds no true variable (TPR $\approx 0$), every run selects either nothing or only null variables, so
its false discovery proportion (FDP) is $0$ or $1$. The FDR is then the share of runs with a false alarm, which is
why `sd_FDR` matches $\sqrt{\mathrm{FDR}\,(1 - \mathrm{FDR})}$ in these cells. Three facts explain where these false
alarms come from and why their rate levels off near the target.

### 1. A lone winner passes the EQUI correction

DA-EQUI deflates the voting share $\Phi_j$ of every variable by its distance to the nearest share of all other
variables (the penalty $\Psi$ of Definition 1 in the T-Rex+DA paper):

```math
\Phi_j^{\mathrm{DA}} = \frac{\Phi_j}{2 - \Delta_j},
\qquad
\Delta_j = \min_{k \neq j} \lvert \Phi_j - \Phi_k \rvert \in [0, 1].
```

A variable can only be selected if its deflated share exceeds the voting threshold, which is at least $1/2$:

```math
\frac{\Phi_j}{2 - \Delta_j} > \frac{1}{2}
\quad\Longleftrightarrow\quad
\Phi_j + \frac{\Delta_j}{2} > 1 .
```

Variables with similar shares have $\Delta_j \approx 0$ and would need $\Phi_j > 1$, which is impossible. This is the
suppression cliff, because the $10$ true variables carry similar shares. A *lone winner* is the opposite case. One
variable is chosen in all $K$ experiments ($\Phi_j = 1$) and no other in any ($\Phi_k = 0$), so $\Delta_j = 1$, the
deflation is the identity, and $\Phi_j^{\mathrm{DA}} = 1$ passes every threshold.

### 2. TOMP produces lone winners at high $\rho$

With $\boldsymbol x_k = \sqrt{\rho}\,\boldsymbol f + \sqrt{1-\rho}\,\boldsymbol\eta_k$, the score of a real column in
TOMP's first step is

```math
c_k = \boldsymbol{x}_k^{\top}\boldsymbol{y}
= \sqrt{\rho}\,\boldsymbol{f}^{\top}\boldsymbol{y} + \sqrt{1-\rho}\,\boldsymbol{\eta}_k^{\top}\boldsymbol{y}.
```

The first term is the same for every real column and lifts all of them far above the dummies, which are independent
of $\boldsymbol{y}$. The order among the real columns comes from the second term alone, so the $1{,}000$ columns are
nearly exchangeable, and the top one is a null variable in most runs. The $K = 20$ experiments of one run share
$\boldsymbol{X}$ and $\boldsymbol{y}$ and differ only in their dummies, so all of them make the same first pick
$j^\star$. Once TOMP has projected $\boldsymbol x_{j^\star}$ out, the shared factor is largely gone from the
residual. At low SNR the remaining real columns no longer beat the best of the dummies, so the next entry is a dummy
and the experiment ends. The result is $\Phi_{j^\star} = 1$ with all other shares $0$, the lone winner of fact 1. At
higher SNR the residual still carries the true signal, more real columns get votes, and the lone winner disappears,
which is why the effect fades with the SNR.

### 3. Exchangeable tie-breaking keeps the rate near the target

With `exch_tie_alpha` $= \alpha > 0$, TOMP treats a real column $k$ as tied with the top column $j^{\star}$ when the
two are correlated by at least $0.5$ and the score gap lies within $\alpha$ standard deviations of its ranking noise,

```math
c_{j^\star} - \lvert c_k \rvert \le \alpha\,\hat\sigma_r\,\lVert \boldsymbol x_{j^\star} - \boldsymbol x_k \rVert,
\qquad \hat{\sigma}_r = \lVert \boldsymbol{r} \rVert / \sqrt{n},
```

and picks one member of the tie set at random. Every experiment draws its own pick, so the votes spread over several
columns, all $\Delta_j$ stay small, and fact 1 rejects them. A lone winner now survives only when the top score leads
the runner-up by more than the band. For $m$ exchangeable scores in units of their standard deviation, extreme value
theory gives $\sqrt{2 \ln m}\,(X_{(1)} - X_{(2)}) \to \mathrm{Exp}(1)$, and the band is $\sqrt{2}\,\alpha$ in these
units, so

```math
P(\text{lone winner}) \approx P\left(X_{(1)} - X_{(2)} > \sqrt{2}\,\alpha\right)
\approx \exp\left(-2\alpha\sqrt{\ln m}\right).
```

For $\alpha = 0.25$ and $m \approx 1{,}000$ this is $0.27$ (a direct simulation of $1{,}000$ normal scores gives
$0.30$), and for $\alpha = 0$ it is $1$. Neither $\rho$ nor the SNR enter, so the rate levels off into a plateau once
the first pick dominates. The plateau is close to the target $\mathrm{tFDR} = 0.2$ by coincidence. Its level is set by
$\alpha$ and $p$, not by the target, and a wider band such as $\alpha = 0.5$ would lower it to about $0.07$. The
plateau cells of the demo (false alarms in $16\text{–}24\,\%$ of the runs) lie a little under the bound, because an
isolated top column is necessary for a lone winner but does not guarantee it.
