# Demo 01: Single-Run T-Rex Selector (Python)

## Purpose

The demo shows a single run of the classical Terminating-Random Experiments (T-Rex) selector, the usage of its
application programming interface (API) and the resulting console and file output, in two contrasting scenarios.

1. **High-dimensional** ($p > n$): a moderate sample with many predictors.
2. **Low-dimensional** ($n > p$): a large sample with moderate predictors.

This is not a Monte Carlo study. The results come from a single random seed and are no population averages (Demos
02–07 give those). The demo is the Python port of
[cpp/trex_selector_methods/ad/trex_core/demo_trex_01_single_run](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_01_single_run/README.md)
and uses `TRexSelector` of `trexselector`.

---

## Data Generation Parameters

Both scenarios use the shared Gaussian data-generating process (DGP) `dgp_gauss_snr`

```math
\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, \sigma^2 \boldsymbol{I}_n),
```

with an independent and identically distributed (i.i.d.) standard-normal design $\boldsymbol{X}$ (independent
columns). The design carries **no correlation structure**, and its empirical column-correlation matrix is essentially
the identity.

![Design-matrix correlation of the shared i.i.d. Gaussian DGP (natural order, no clustering)](../dgp_corr_plots/trex_gauss.png)

- Fixed true support (0-based): $\mathcal{S}^\ast = \lbrace4, 27, 42, 43, 128, 149\rbrace$ ($s = 6$)
- Fixed coefficients $\beta_j = 1$ (`rnd_coef=False`). As in C++, the `rnd_coef`
  path selects a fixed hardcoded vector $\lbrace-0.4, -0.25, -0.8, 1.1, 2.5, -1.2\rbrace$
  that mimics random coefficients, so it is not a random draw.
- Signal-to-noise ratio (SNR) $= 1.0$, target false discovery rate (FDR) level $\mathrm{tFDR} = 0.1$
- **Scenario A — High-dimensional** ($p > n$): $n = 150$, $p = 300$ (run first, as in C++)
- **Scenario B — Low-dimensional** ($n > p$): $n = 5{,}000$, $p = 1{,}000$
- The seeds mirror C++ (data seed `58`, selector seed `42`), but the random number generator (RNG) streams differ
  across languages. The drawn data, and hence the exact selection, are therefore not bit-identical to the C++
  output.

---

## Control Parameters

```text
solver_type           = TLARS      # Base solver (least-angle regression)
K                     = 20         # Random experiments per T-loop iteration
max_dummy_multiplier  = 10         # Max L = 10 x p
use_max_T_stop        = True       # Cap T <= ceil(n/2)
dummy_distribution    = normal()   # Dummy predictors drawn from N(0,1)
lloop_strategy        = STANDARD   # Fresh i.i.d. dummies each L-loop iteration
tloop_stagnation_stop = False      # No stagnation early-exit
tFDR                  = 0.1        # Target FDR control level
```

---

## Output Files

The demo writes to the console and to a file, as the C++ `print_dual` pattern does, one `.txt` per scenario in
`simulation_results/data/` with the stem `d01_trex_basic_n{n}_p{p}.txt`.

- `d01_trex_basic_n150_p300.txt` (high-dimensional)
- `d01_trex_basic_n5000_p1000.txt` (low-dimensional)

Each file records the data/calibration header, then the C++-style selection
block with the selected indices, the false discovery proportion (FDP), the true
positive proportion (TPP), the sparsely-printed `Phi_prime` and `Phi_mat`
(nonzero entries with indices), `FDP_hat_mat`, `R_mat`, and the voting grid.

---

## Recorded Results

The recordings come from a single run on library commit f4424a5f (C++ 1.1.0, R 2.1.0, Python 1.1.0). They are one
seed and no average, and the table counts true positives (TP) and false positives (FP) among the selected variables.

| Scenario | Calibration | Selected | TP | FP | FDP | TPP |
| --- | --- | --- | --- | --- | --- | --- |
| A — high-dim ($n{=}150$, $p{=}300$) | $T_{\text{stop}} = 41$, $L = 10$ | 6 | 5 | 1 | 0.1667 | 0.8333 |
| B — low-dim ($n{=}5{,}000$, $p{=}1{,}000$) | $T_{\text{stop}} = 2$, $L = 2$ | 6 | 6 | 0 | 0.0000 | 1.0000 |

- The **low-dimensional** case is easy, as all six actives are recovered with no
  false positive after only $T_{\text{stop}} = 2$ T-loop steps.
- The **high-dimensional** case recovers five of the six actives and admits a
  single false positive (index 64), for FDP $= 1/6 \approx 0.167$ on this seed.
  Being a one-shot run, FDP can exceed the target $\mathrm{tFDR} = 0.1$ on an individual
  draw, while the Monte Carlo demos show that the *average* FDR stays at or below the target.
- The numbers differ from the C++ recording, which recovers four of six on its seed, because NumPy's pseudo-random
  number generator (PRNG) produces a different draw. The qualitative behaviour is the same.

---

## Running

```bash
python Python/trex_selector_methods/ad/trex_core/demo_trex_01_single_run/demo_trex_01_single_run.py
```

The demo runs a single seed in one process, without `multiprocessing`.
