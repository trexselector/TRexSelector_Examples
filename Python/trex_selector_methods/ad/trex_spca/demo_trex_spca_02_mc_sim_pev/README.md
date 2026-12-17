# Demo 02: Cumulative Explained Variance of T-Rex SPCA (Python)

## Purpose

While Demo 01 asks whether the false discovery rate (FDR) of the loading support is controlled, this demo asks two
other questions. **What proportion of variance does the selected support actually explain, and where does a
non-sparse method's apparent advantage come from?**

It runs all four sweeps of **Fig. 3** of [[1]](#references) — cumulative explained variance under the
paper's Definition 1 — and reports the conventional total-variance normalization alongside it so the two can
be compared directly.
The pairing is the point. Under one denominator ordinary principal component analysis (PCA) looks best, under the
other its overshoot past 100 % exposes the variance it takes from null variables, and both readings are computed
from the very same explained variance.

This demo is the Python counterpart of
[`cpp/trex_selector_methods/ad/trex_spca/demo_trex_spca_02_mc_sim_pev/`](../../../../../cpp/trex_selector_methods/ad/trex_spca/demo_trex_spca_02_mc_sim_pev/README.md)
with the same data-generating process (DGP), sweeps, measurement definitions and output-file naming. Support
indices here are **0-based** (Python convention).

The Definition-1 denominator is the **Signal + Mixed explained variance (EV) of the data** — the variance carried
by the true active variables, fixed per dataset and shared by all methods. This convention reproduces the
published panels' qualitative behaviour (curves *rising* with the signal-to-noise ratio (SNR) from ≈40 %, ordinary
PCA overshooting far past 100 %, the methods that aim to control the FDR staying below 100 %). Normalizing each method
by its **own** Signal + Mixed EV ("Definition 1 as printed") instead is structurally ≥ 100 % for null-capturing methods
and inverts the SNR trend, so the published curves are unreachable under it. Digit-level coincidence with the
paper's Fig. 3 remains impossible either way, because the
paper's exact normalization cannot be reconstructed from its text (see
[the dedicated section below](#relation-to-the-papers-fig-3)).

---

## Data Generation Parameters (`generate_sparse_factor_model`)

The sparse $M$-factor model of
[demo 01](../demo_trex_spca_01_mc_sim/README.md#data-generation-parameters-generate_sparse_factor_model),
unchanged:

```math
\boldsymbol{X} = \boldsymbol{Z}\boldsymbol{V}^\top + \boldsymbol{E}
```

- $n = 50$, $p = 100$, $M = 3$ true factors, $\sigma_m \in \lbrace5, 3, 1\rbrace$.
- $p_1 = 10$ active loadings of value $0.9$ per factor, drawn without replacement from a **shared pool** of
   `overlap_pool_size` $= 30$ candidates, so factor supports partially coincide. Unlike demo 01 (which
   mirrors Fig. 2 at $p_1 = 5$), this demo mirrors Fig. 3 and therefore defaults to $p_1 = 10$.
- All methods see the same **center-only** $\boldsymbol{X}$ (covariance-PCA footing).

---

## Control Parameters

```text
tFDR = 0.10           # Target FDR (swept in Part 4)
lambda2 = -1          # < 0 selects the ridge penalty by k-fold CV (0 = none, > 0 = fixed)
scaling = L2          # Per-component selector scaling mode
MC = 200              # Monte Carlo repetitions per grid point
base_seed = 42        # Per-grid-point seed band, derived from the swept value
```

As in demo 01, only the **data** is seeded deterministically, while each trial's dummies come from hardware
entropy (selector seed $-1$), which is what makes the Monte Carlo estimate valid. A re-run therefore
reproduces results to within Monte Carlo noise, not exactly. There is one Python-specific detail. The cpp demo
stores the per-grid-point seed offset in an `unsigned int`, which silently wraps the negative offsets the
SNR sweep produces — the Python port mirrors that wrap explicitly (`% 2**32`), since numpy rejects
negative seeds.

---

## Methods Compared

Identical to [demo 01](../demo_trex_spca_01_mc_sim/README.md#methods-compared): **OrdPCA**, **OraclePCA**,
and the four Terminating-Random Experiments (T-Rex) sparse principal component analysis (SPCA) variants crossing
`TENET`/`TENET_AUG` with `ACTIVE_SET`/`THRESHOLDED`.

The metrics are those of [demo 01](../demo_trex_spca_01_mc_sim/README.md#metrics) — classical EV, corrected
to the adjusted EV of [[3]](#references), reported as `PEV` (total-variance share), `PEVsig`
(Definition 1) and `PEVsigmix` (the method's own Sig + Mix part, where OrdPCA's is the paper's
"Ordinary PCA (Sig + Mix)" reference curve). As in demo 01, realized FDR is evaluated on the support of the
first principal component (PC1) only, and FDR *control* is assumed for PC1 only, because the overlapping factor
supports make later components' ground truth ambiguous.

---

## The Sweeps

Each part varies **one** axis and holds the rest at their defaults, namely 3 extracted principal components (PCs),
SNR $= 0$ dB, $p_1 = 10$ and $\mathrm{tFDR} = 0.10$.

| Part | Axis | Grid |
| --- | --- | --- |
| 1 | Number of **extracted** PCs | $\lbrace1, 3, 5, 10, 20, 30, 40, 49\rbrace$ |
| 2 | SNR (dB) | $\lbrace-10, -7, -5, -3, 0, 3, 5, 7, 10\rbrace$ |
| 3 | Number of true active loadings $p_1$ | $\lbrace1, 5, 10, 15, 20, 25, 30\rbrace$ |
| 4 | Target FDR | $\lbrace0.01, 0.05, 0.10, 0.15, \ldots, 0.50\rbrace$ |
| 5 | Realized FDR / true positive rate (TPR) **heatmaps** over the full target-FDR $\times$ SNR grid | $11 \times 9$ points, PC1 support, two selector responses |

Notes on the grids:

- **Part 1 varies only how many components are *extracted*.** The data keeps its $M = 3$ true factors
   throughout, so every component beyond the third is null by construction and can contribute nothing but
   Null EV. That is exactly what makes the panel diagnostic.
- **Part 1 stops at 49, not at 50.** $\boldsymbol{X}$ is centered, so
   $\operatorname{rank}(\boldsymbol{X}) \leq n - 1 = 49$ and a 50th component carries no variance at all —
   asking the per-PC selector to regress on that null direction throws outright, because its response vector
   is constant. 49 is the largest attainable PC count on an $n = 50$ design, not a safety margin.
- **Part 3 is bounded above by the overlap pool.** Each factor draws its support from a shared pool of 30
   candidates, so $p_1 \leq 30$.
- **Only the T-Rex variants respond to Part 4.** The two PCA baselines never see `tFDR`, so they are reported
   as flat reference lines.
- **Parts 2–4 are displayed as cumulative proportion of explained variance (PEV) only.** Their extraction is
   held at the $M = 3$ true factors, so what they show is the cumulative PEV of PCs 1–3 under both
   normalizations — the tables carry nothing else. Support-recovery metrics belong to demo 01's sweep. Here they
   remain in the comma-separated values (CSV) files as the data record but are not displayed.
- **Part 5 is the support-recovery counterpart of Part 4**, run over the full 2D grid instead of the 0 dB
   slice, and only for PC1. Each trial runs the per-PC selector for grouped variable selection (GVS) with the
   elastic net (EN), T-Rex+GVS(EN) (`tsn.TRexGVSSelector`, the same configuration `tsn.TRexSPCASelector`
   uses internally), twice on the same data: once on the **plug-in response** $y = \boldsymbol{X} v_1$ (what
   T-Rex SPCA actually regresses on) and once on the **oracle response** $y = z_1$, the true factor scores. The
   pairing isolates the mechanism behind the FDR overshoot at loose targets — see the caveat section below.

---

## Output Files

Written to `simulation_results/data/`, one pair per sweep:

- `demo_trex_spca_02_mc_sim_pev_pcs.txt` / `.csv`
- `demo_trex_spca_02_mc_sim_pev_snr.txt` / `.csv`
- `demo_trex_spca_02_mc_sim_pev_loadings.txt` / `.csv`
- `demo_trex_spca_02_mc_sim_pev_tfdr.txt` / `.csv`
- `demo_trex_spca_02_mc_sim_pev_fdr_heatmap.csv` — Part 5 (`response,metric,tfdr,snr_db,value`)

The `pcs` table carries FDR, TPR, `PEV` (total-variance normalization), `PEVsig` (Definition 1) and
`PEVsigmix` (the method's Sig + Mix part) per method, while the `snr`, `loadings` and `tfdr` **tables are
restricted to the cumulative-PEV rows** (PCs 1–3). Every CSV still records all five metrics.

Figures in Portable Network Graphics (PNG) and Portable Document Format (PDF) go to `simulation_results/plots/`,
produced by `./generate_plots.sh` via the shared suite plotting module
[`../trex_spca_plt_utils.py`](../trex_spca_plt_utils.py), which combines all four sweeps into one panel figure
per normalization:

- `demo_trex_spca_02_mc_sim_pev_signal.png` — cumulative PEV under Definition 1.
- `demo_trex_spca_02_mc_sim_pev_total.png` — cumulative PEV as a share of the total variance.
- `demo_trex_spca_02_mc_sim_pev_fdr_heatmap.png` — Part 5: realized FDR / TPR heatmaps, both responses.

---

## Running the Demo

```bash
cd Python/trex_selector_methods/ad/trex_spca/demo_trex_spca_02_mc_sim_pev
python demo_trex_spca_02_mc_sim_pev.py            # full run (200 trials per point, 8 workers)
python demo_trex_spca_02_mc_sim_pev.py 12         # 12 workers (0 = all usable cores)
./generate_plots.sh                               # render the figures from the saved CSVs
```

`TREX_SPCA_NUM_MC=<k>` overrides the Monte Carlo count for quick pilot runs (e.g. `TREX_SPCA_NUM_MC=10`),
and `TREX_SPCA_PARTS` selects which parts run (default `12345`, while `TREX_SPCA_PARTS=5`, for example,
reruns only the FDR/TPR heatmap sweep) — the same environment switches as the cpp executable.

Run the demo inside an environment that carries `trexselector` (e.g. the `trex-dev` conda environment
or the repo `.venv`). It parallelizes trials via `concurrent.futures.ProcessPoolExecutor` (spawn), so run it
**as a real `.py` file**, not via `python -` / piped stdin. It uses `TREX_NUM_WORKERS` worker processes (default 8,
and `0` uses every usable core, see `resolve_workers()` in [`../trex_spca_sim_utils.py`](../trex_spca_sim_utils.py)).
The optional first command-line interface (CLI) argument overrides that count and goes through the same
`resolve_workers()`.

The PC-count sweep is the most expensive part, because extracting 49 components means 49 independent T-Rex
selections per trial. The recorded run (all five parts, 25 Monte Carlo (MC) trials per grid point) took about
11 min on 8 workers.

---

## Simulation Results

The recorded numbers come from a reduced run with 25 MC trials per grid point on library commit f4424a5f
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200.

### Cumulative PEV under Definition 1

- **Panel (a) is the clearest statement in this suite.** The data has three true factors, so every component
   past the third can only add Null EV — and that is exactly what the curves show. Ordinary PCA climbs from
   $64.8\%$ at one PC past the $100\%$ line between five and ten PCs to $163.7\%$ at 49. By the time it has
   extracted 49 components it is reporting almost two thirds more variance than the true active variables carry.
   Its dashed Sig + Mix decomposition saturates at $107.8\text{–}108.0\%$ — everything between the solid and dashed
   curves is Null EV. OraclePCA reaches $116.6\%$ and even overtakes the dashed reference (crossover
   between 10 and 20 PCs). It is an oracle only about the support *size* $p_1$. A plausible reading is that on the
   components beyond the third, which carry no factor, its $\text{top-}p_1$ thresholding keeps mostly null variables
   (on average about 21 of the 100 variables are active) and the renormalization hands them full weight, so knowing
   the cardinality does not protect against thresholding noise. The four T-Rex variants flatten out by
   three-to-five PCs and stay there ($79.3\text{–}79.5\%$ `ACTIVE_SET`, $85.5\text{–}85.7\%$ `THRESHOLDED` at 49),
   declining to claim variance that is not theirs even when handed 46 components they do not need. The data do not
   record the supports on the extra components, so whether the selector returns (near-)empty supports there is not
   measured.
- **Panel (b) rises with SNR, as in the published Fig. 3(b).** At $-10$ dB the true active columns are
   dominated by noise that no 3-component method can capture, so everything sits low: $41.7\text{–}47.0\%$ for
   the T-Rex variants, $48.5\%$ for OraclePCA, $72.7\%$ for ordinary PCA. Ordinary PCA's dashed Sig + Mix curve
   sits at $52.0\%$ there, so $20.6$ points of its $24.1$-point lead over OraclePCA are Null EV. With rising SNR
   the `THRESHOLDED` variants and OraclePCA converge toward the line ($92.5\text{–}93.1\%$ and $94.5\%$ at
   $+10$ dB), the `ACTIVE_SET` variants level off at $80.9\text{–}84.0\%$ from $+5$ dB up (the ridge-refit
   loadings' known variance gap), and ordinary PCA's solid and dashed curves merge at $98.8\%$ — at high SNR there
   is hardly any null variance left to harvest.
- **Panel (c) is non-monotone.** All methods start near
   $100\%$ at $p_1 = 1$ (ordinary PCA at $106.7\%$, again split by its dashed curve at $103.8\%$), sag to a
   minimum around $p_1 = 10\text{–}20$ ($73.4\text{–}73.5\%$ `ACTIVE_SET`, $77.8\text{–}77.9\%$ `THRESHOLDED`,
   $80.0\%$ OraclePCA, $85.6\%$ ordinary), and recover toward $p_1 = 30$. At $p_1 = 1$ the union of the factor
   supports holds at most three variables, and at $p_1 = 30$ every factor's support is the whole overlap pool, so
   the three supports coincide. The middle of the range is where support selection actually matters.
- **Panel (d) shows the price of a strict target.** The two ordinary-PCA references are `tFDR`-blind and sit flat
   up to Monte Carlo noise ($90.4\text{–}91.3\%$ solid, $88.5\text{–}89.2\%$ dashed). The T-Rex variants pay most at
   the strictest target ($60.0\text{–}60.1\%$ `ACTIVE_SET` / $63.7\%$ `THRESHOLDED` at $\mathrm{tFDR} = 0.01$).
   The step to $\mathrm{tFDR} = 0.05$ adds $14.4\text{–}16.2$ points, and the range from $0.05$ to $0.50$ adds
   $7.0\text{–}8.7$ more ($76.1\text{–}76.2 \to 81.4\text{–}82.0\%$ and $81.1\text{–}81.2 \to 88.6\%$ from
   $\mathrm{tFDR} = 0.10$ to $0.50$). Loosening the target buys captured variance slowly — and pays for it in
   realized FDR (see the caveat below).

![T-Rex SPCA: cumulative PEV (Definition 1)](simulation_results/plots/demo_trex_spca_02_mc_sim_pev_signal.png)

### The same variance, normalized by the total variance

Read through the conventional denominator, the ranking of the methods stays the same, but nothing marks ordinary
PCA's surplus as Null EV, and the story becomes "sparsity costs variance":

- In panel (a) ordinary PCA rises to exactly $100.0\%$ at 49 PCs — with $n - 1 = 49$ components it spans the
   whole centered row space and reproduces the data completely. The T-Rex variants saturate at $47\text{–}52\%$
   after about five components and then stop, which is the same flatness as before seen from the other side.
   They add only $1.1\text{–}1.6$ points after five components.
- The gap between the two figures at $p_1 = 10$, 49 PCs is the whole argument in two numbers. Ordinary PCA
   explains $100\%$ of the total variance, and $163.7\%$ of the variance that belongs to the true active
   variables.

![T-Rex SPCA: cumulative PEV as a share of the total variance](simulation_results/plots/demo_trex_spca_02_mc_sim_pev_total.png)

### Agreement with the cpp reference

Panel for panel and grid point for grid point, the Python numbers agree with the cpp reference up to the Monte
Carlo noise of independent draws. Across all four sweep tables the PEV readings differ by $0.006$ on average (at
most $0.028$) and the realized FDR by $0.020$ (at most $0.107$). The part-5 heatmaps differ by $0.027$ on average
per FDR cell (at most $0.115$) and by at most $0.024$ per TPR cell outside the low-TPR corner
($\mathrm{tFDR} = 0.01$ at $-10$ and $-7$ dB, up to $0.044$). The 49-PC Definition-1 endpoints land within about
one percentage point for every method ($163.7$ vs. $164.8\%$ ordinary PCA, $116.6$ vs. $116.7\%$ oracle,
$79.3\text{–}79.5$ vs. $79.8\text{–}80.2\%$ `ACTIVE_SET`, $85.5\text{–}85.7$ vs. $85.4\text{–}85.7\%$
`THRESHOLDED`), and the total-variance panel closes on $100.0\%$ in both. Exact per-trial agreement is impossible
by construction, because numpy's permuted congruential generator (PCG64) and C++ `std::mt19937` draw different
numbers. See the
[cpp demo-02 README](../../../../../cpp/trex_selector_methods/ad/trex_spca/demo_trex_spca_02_mc_sim_pev/README.md)
for the reference tables.

### Relation to the paper's Fig. 3

The paper's text does not pin down the normalization behind its plotted curves — no constructible
denominator reproduces all published anchors, so digit-level agreement with Fig. 3 is not attainable from
the paper alone. (A self-normalized reading of Definition 1 is ruled out entirely, because it is $\geq 100\%$
by construction for null-capturing methods and inverts the SNR trend.) This demo therefore uses the fixed
active-column denominator throughout, which reproduces the figure's qualitative content: curves rising
with SNR, ordinary PCA's Null-EV overshoot past $100\%$, the T-Rex variants staying below $100\%$, and the
same ranking, read as a cost of sparsity under one normalization and as harvested Null EV under the other.

### A caveat on FDR at loose targets

Part 5 maps the realized FDR and TPR of PC1's support over the **full** (target FDR $\times$ SNR) grid —
25 MC trials per cell in the recorded run, same datasets across each row's targets. The FDR panels show the
realized FDR on a red scale from $0$, and whether a cell is in control is read against its column's target. Each
configuration is run for two selector responses, and the pairing is a controlled test of the mechanism suspected
behind the overshoot:

- **plug-in response** $y = \boldsymbol{X} v_1$ — the ordinary PC1, exactly what T-Rex SPCA regresses on.
   The regression's own true support is **dense** ($v_1$ is nonzero on every variable), while the scoring truth
   is the sparse factor-model support.
- **oracle response** $y = z_1$ — the true factor scores (unobservable in practice). Here the regression
   truth is no longer dense. The population regression of $z_1$ on $\boldsymbol{X}$ has its coefficients in the
   span of $\boldsymbol{V}$, so its support lies within the union of the factor supports and need not coincide with
   $\mathcal S_1$ while the supports overlap. Selector-level control and factor-model scoring therefore come much
   closer, though they need not coincide.

![T-Rex SPCA: realized FDR / TPR heatmaps](simulation_results/plots/demo_trex_spca_02_mc_sim_pev_fdr_heatmap.png)

What the grid shows:

- **Under the plug-in response the realized FDR overshoots already at the strict targets, and from
   $\mathrm{tFDR} = 0.25$ at every SNR.**
   At $\mathrm{tFDR} = 0.05$ the realized FDR is $0.014\text{–}0.132$, above target at four of the nine SNR
   points, and at $0.10$ it is $0.047\text{–}0.194$, above target at $-3$ dB and from $+3$ dB up, with the largest
   excursions at the high-SNR end. At $0.15$ and $0.20$ eight of the nine points exceed the target (all but
   $-5$ dB), and from $\mathrm{tFDR} = 0.25$ the exceedance is systematic at every SNR, $+0.04$ to $+0.15$ at
   $0.25$, growing to $+0.05$ to $+0.19$ at $0.50$ (realized $0.552\text{–}0.688$). The excess is present at every
   SNR, so low SNR is not its cause.
- **Under the oracle response the overshoot vanishes.** With the true factor as response, the realized FDR stays
   **at or below target in 97 of the 99 cells** (e.g. $0.045\text{–}0.100$ against $0.15$,
   $0.090\text{–}0.170$ against $0.20$ and $0.425\text{–}0.491$ against $0.50$). The two exceptions sit at
   $+3$ dB and lie at most $0.003$ above their targets ($0.353$ against $0.35$, $0.402$ against $0.40$). The two
   responses share the data and the selector, so the comparison attributes the plug-in overshoot to the response.
   A plausible reading is the **evaluation mismatch**, a dense-truth regression scored against a sparse truth,
   rather than a failure of the selector.
- **TPR is a non-issue except in the strict-target / low-SNR corner.** It is $\geq 0.968$ everywhere outside
   the $\mathrm{tFDR} = 0.01$ and $0.05$ columns, and inside them it dips only at low SNR, where the selector keeps
   too few variables ($0.600$ plug-in / $0.468$ oracle at $-10$ dB and $0.948$ oracle at $-7$ dB for
   $\mathrm{tFDR} = 0.01$, $0.944$ oracle at $-10$ dB for $0.05$). Panel (d) runs at $0$ dB, where the PC1 TPR of
   the T-Rex variants is $1.000$ even at $\mathrm{tFDR} = 0.01$, so its PEV dip at the strictest target does not
   come from this corner.

**Consequences.** At this suite's default $\mathrm{tFDR} = 0.10$ the realized PC1 FDR exceeds the target at several
   SNR points, by up to about $0.09$ in the heatmap ($0.194$ at $+7$ dB). The FDR rows of the SNR sweep, drawn on
   other datasets, exceed it at five or six of the nine points per variant and reach $0.216\text{–}0.232$ at
   $+3$ dB.
   Loosening the target is a poor trade under factor-model scoring, because from $0.10$ to $0.50$ it
   buys five to six PEV points (panel (d), `ACTIVE_SET`) while the realized factor-model FDR climbs roughly
   linearly to $0.55\text{–}0.69$.
The general lesson is that the FDR control the selector aims at is conditional.
**T-Rex SPCA aims to control the FDR of the regression it is handed, and that transfers to the factor model
only insofar as the plug-in PC is a faithful proxy for the factor** (see also demo 01's union-FDR
section for the same condition read across components).

---

## References

1. Machkour, J., Breloy, A., Muma, M., Palomar, D. P., & Pascal, F., "Sparse PCA with False Discovery Rate Controlled
   Variable Selection.", IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2024,
   pp. 9716–9720, IEEE.
   [DOI-Link](https://doi.org/10.1109/ICASSP48485.2024.10448237)
2. Machkour, J., Muma, M., & Palomar, D. P., "False Discovery Rate Control for Grouped Variable Selection
   in High-Dimensional Linear Models using the T-Knock Filter.", European Signal Processing Conference (EUSIPCO), 2022,
    pp. 892–896, European Association for Signal Processing (EURASIP).
    [DOI-Link](https://doi.org/10.23919/EUSIPCO55093.2022.9909883)
3. Zou, H., Hastie, T., & Tibshirani, R., "Sparse Principal Component Analysis.", Journal of Computational
   and Graphical Statistics, vol. 15, no. 2, 2006, pp. 265–286, Taylor & Francis.
   [DOI-Link](https://doi.org/10.1198/106186006X113430)
