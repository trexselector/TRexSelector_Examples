# ==============================================================================
# demo_trex_14_mc_sim_fixed_designs.py
# ==============================================================================
#
# Classical T-Rex selector demo — Monte Carlo simulation on ten fixed designs,
# each kept fixed while only the noise varies.
#
# Mirrors:
#  cpp/trex_selector_methods/ad/trex_core/demo_trex_14_mc_sim_fixed_designs/demo_trex_14_mc_sim_fixed_designs.cpp.
#
# Demo 02 draws a new X in every trial, so its FDR is the FDR averaged over
# random designs. Demo 13 keeps one X. This demo keeps ten designs d = 1..10,
# each drawn from its own X seed in every trial, so every design gets its own
# FDR and TPR. The mean over the designs estimates the random-design FDR of
# demo 02, and the min and max show whether every single design keeps the FDR.
#
# Data and selector as in demos 02 and 13: n = 300, p = 1,000, s = 10 unit
# coefficients on demo 02's support (make_support_random(s, p, seed=24)),
# Normal predictors and noise, SNR in {0.1, 0.5, 1, 2, 5} with
# SNR = var(X beta) / sigma^2 (ddof = 1, as dgp_gauss_snr), tFDR = 0.1,
# K = 20, max_dummy_multiplier = 10, Normal dummies, STANDARD L-loop,
# use_max_T_stop, stagnation stop with window 7, opt_thresh = 0.75. Solvers
# TLARS, TOMP and TAFS (rho_afs = 0.3), TREX_SOLVERS selects a subset.
#
# Seeds: design d draws X with np.random.default_rng(700023 + d) in every
# trial, the X that dgp_gauss_snr draws with that seed, so design 1 is demo
# 13's design. Draw mc (0-based) of design d at SNR index si draws the noise
# with the seed 24 + 10000 * (d - 1) + 1000 * si + mc and seeds the selector
# with it, so design 1 repeats demo 13's trials.
#
# Trials: TREX_NUM_MC sets the noise draws per design (default 100), the ten
# designs stay, so one cell (solver, SNR, design) holds TREX_NUM_MC trials.
#
# Output (simulation_results/data/): the table of the mean over the designs
# with min and max in
# demo_trex_14_mc_sim_fixed_designs_trex_results_n300_p1000_stagnation_window_7.txt
# and the tidy CSV of the same stem with the columns solver, design, metric,
# snr, value (FDR and TPR per design). Every finished cell is cached, so a
# stopped run resumes.
#
# ==============================================================================

import os
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from support_generators import make_support_random  # noqa: E402
from trex_sim_common import (  # noqa: E402
    SOLVERS_DEFAULT,
    _get_executor,
    _make_trex_ctrl_from_dict,
    resolve_num_mc,
    resolve_workers,
    selected_solvers,
)
import cell_cache  # noqa: E402  (family folder, on sys.path via trex_sim_common)
import solver_filter  # noqa: E402

# ==============================================================================
# Global parameters
# ==============================================================================

_OUT_DIR     = os.path.join(_THIS_DIR, "simulation_results", "data")
_NUM_WORKERS = resolve_workers()
_NUM_DRAWS   = resolve_num_mc(100)   # TREX_NUM_MC: noise draws per design

N_OBS          = 300
P_VARS         = 1000
S_TRUE         = 10
NUM_DESIGNS    = 10
X_SEED_FIRST   = 700_024  # X seed of design 1 (demo 13's design)
SEED_OFFSET    = 24       # noise seeds of design 1 as demos 02 and 13
DESIGN_STRIDE  = 10_000   # noise-seed offset between designs
STAGNANT_STEPS = 7        # stagnation window as demo 02
TFDR           = 0.1

SNR_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0]

# TLARS, TOMP and TAFS_rho_0.3 of demo 02's list
_SOLVERS = [s for s in SOLVERS_DEFAULT if s["name"] in ("TLARS", "TOMP", "TAFS_rho_0.3")]

# Demo 02 configuration, every option explicit (C++ reference)
_BASE_CTRL = dict(
    K                        = 20,
    max_dummy_multiplier     = 10,
    use_max_T_stop           = True,
    opt_thresh               = 0.75,
    lloop_strategy           = "STANDARD",
    dummy_distribution       = dict(type="NORMAL"),
    tloop_stagnation_stop    = True,
    tloop_max_stagnant_steps = STAGNANT_STEPS,
    parallel_rnd_experiments = False,
    use_memory_mapping       = False,
)


# ==============================================================================
# Data of one design, one trial and one cell
# ==============================================================================

def _design_X(d):
    """X of design d (1-based), the same matrix in every call."""
    return np.random.default_rng(X_SEED_FIRST + d - 1).standard_normal((N_OBS, P_VARS))


def _trial_fixed_design(task):
    """One trial: X from the design's X seed, noise and selector from the trial seed.

    Module-level so the spawned workers can resolve it (the child re-imports
    this file as __mp_main__). Returns (FDP, TPP).
    """
    import trexselector as tsn
    from trexselector import metrics

    X = _design_X(task["design"])
    signal = X[:, task["support"]].sum(axis=1)               # coefficients 1
    sigma = np.sqrt(np.var(signal, ddof=1) / task["snr"])    # as dgp_gauss_snr
    y = signal + np.random.default_rng(task["trial_seed"]).standard_normal(N_OBS) * sigma

    ctrl = _make_trex_ctrl_from_dict(task)
    ctrl.tFDR = TFDR
    ctrl.seed = int(task["trial_seed"])
    ctrl.verbose = False
    sel = tsn.TRexSelector(np.asfortranarray(X), y, ctrl)
    sel.select()
    return (metrics.fdp(sel.selected_indices, task["support"]),
            metrics.tpp(sel.selected_indices, task["support"]))


def _run_cell(solver, snr, design, base_seed, support, num_draws, num_workers):
    """Mean FDP and TPP over the noise draws of one design (a resumable cell)."""
    label = f"SNR={snr:.2f} design={design} [{solver['name']}]"
    tasks = [
        dict(design=design, trial_seed=base_seed + mc, snr=snr, support=support,
             solver_name=solver["solver_name"], lambda2=solver["lambda2"],
             rho_afs=solver["rho_afs"], ncgmp_variant=solver["ncgmp_variant"], **_BASE_CTRL)
        for mc in range(num_draws)
    ]

    def compute():
        print(f"  {label} — Running {num_draws} MC trials ...", flush=True)
        if num_workers > 1:
            res = list(_get_executor(num_workers, len(tasks)).map(_trial_fixed_design, tasks))
        else:
            res = [_trial_fixed_design(t) for t in tasks]
        return {"mean_FDR": float(np.mean([r[0] for r in res])),
                "mean_TPR": float(np.mean([r[1] for r in res]))}

    out = cell_cache.cached(f"trex_fixed|{label}|{cell_cache.digest(tasks)}", compute)
    print(f"  {label} — done.  mean_TPR={out['mean_TPR']:.3f}  mean_FDR={out['mean_FDR']:.3f}\n",
          flush=True)
    return out


# ==============================================================================
# Output: summary table (console + .txt) and tidy CSV
# ==============================================================================

def _summary(cells, key):
    """Mean, min and max of one metric over the designs of one SNR."""
    v = [c[key] for c in cells]
    return float(np.mean(v)), min(v), max(v)


def save_results(solvers, results, num_draws):
    """Print the summary table and write the .txt and .csv files.

    results[solver_name][si][d] is the _run_cell() dict of one cell.
    """
    os.makedirs(_OUT_DIR, exist_ok=True)
    stem = (f"demo_trex_14_mc_sim_fixed_designs_trex_results_n{N_OBS}_p{P_VARS}"
            f"_stagnation_window_{STAGNANT_STEPS}{solver_filter.file_suffix()}")
    metric_w, col_w = 23, 10
    lines = [
        "",
        "=" * 78,
        f"=== T-Rex Results over {NUM_DESIGNS} fixed designs ({num_draws} noise draws each) ===",
        f"    mean over the designs with min and max, n = {N_OBS}, p = {P_VARS}, s = {S_TRUE}, tFDR = {TFDR:g}",
        "=" * 78,
        "",
        f"  {'SNR':<{metric_w}}" + "".join(f"{s:>{col_w}.2f}" for s in SNR_VALUES),
        "-" * (2 + metric_w + col_w * len(SNR_VALUES)),
    ]
    for solver in solvers:
        res = results[solver["name"]]
        lines += ["", solver["name"]]
        for metric in ("FDR", "TPR"):
            summ = [_summary(cells, f"mean_{metric}") for cells in res]
            for i, stat in enumerate(("mean", "min", "max")):
                label = f"{metric} {stat}"
                lines.append(f"  {label:<{metric_w}}" + "".join(f"{s[i]:>{col_w}.4f}" for s in summ))
    lines.append("")
    text = "\n".join(lines) + "\n"
    print(text)

    txt_path = os.path.join(_OUT_DIR, f"{stem}.txt")
    with open(txt_path, "w") as fh:
        fh.write(text)
    print(f"[Info] TXT saved to: {txt_path}")

    csv_path = os.path.join(_OUT_DIR, f"{stem}.csv")
    with open(csv_path, "w") as fh:
        fh.write("solver,design,metric,snr,value\n")
        for solver in solvers:
            res = results[solver["name"]]
            for d in range(NUM_DESIGNS):
                for si, snr in enumerate(SNR_VALUES):
                    cell = res[si][d]
                    fh.write(f"{solver['name']},{d + 1},FDR,{snr:.6f},{cell['mean_FDR']:.6f}\n")
                    fh.write(f"{solver['name']},{d + 1},TPR,{snr:.6f},{cell['mean_TPR']:.6f}\n")
    print(f"[Info] CSV saved to: {csv_path}\n")


# ==============================================================================
# MC simulation — ten fixed designs
# ==============================================================================

def trx_14_fixed_designs(num_draws=_NUM_DRAWS, num_workers=_NUM_WORKERS):
    """FDR and TPR over the SNR grid on each of the ten fixed designs."""
    print(f"\n{'=' * 70}")
    print("MC Simulation — ten fixed designs  |  TLARS / TOMP / TAFS")
    print(f"  n = {N_OBS},  p = {P_VARS},  s = {S_TRUE},  designs = {NUM_DESIGNS},  "
          f"noise draws per design = {num_draws}  "
          f"[X_seed = {X_SEED_FIRST} .. {X_SEED_FIRST + NUM_DESIGNS - 1}]")

    support = [int(j) for j in make_support_random(S_TRUE, P_VARS, seed=24)]
    print(f"  True support (cardinality {S_TRUE}): {{{', '.join(str(j) for j in support)}}}")

    # The noise level depends on X and beta only: sd at SNR r is this value / sqrt(r) in every draw
    sd_1 = [np.std(_design_X(d)[:, support].sum(axis=1), ddof=1) for d in range(1, NUM_DESIGNS + 1)]
    print("  Noise sd at SNR 1 per design:"
          + "".join(f"  {d}: {s:.4f}" for d, s in enumerate(sd_1, start=1)) + "\n")

    # TREX_SOLVERS selects a subset (solver_filter.py), its tables get a suffix
    solvers = selected_solvers(_SOLVERS)

    results = {}
    for solver in solvers:
        print(f"{'=' * 60}\nSolver: {solver['name']}\n{'=' * 60}")
        res = []
        for si, snr in enumerate(SNR_VALUES):
            print(f"SNR = {snr:.1f}")
            cells = [
                _run_cell(solver, snr, d, SEED_OFFSET + DESIGN_STRIDE * (d - 1) + 1000 * si,
                          support, num_draws, num_workers)
                for d in range(1, NUM_DESIGNS + 1)
            ]
            f, t = _summary(cells, "mean_FDR"), _summary(cells, "mean_TPR")
            print(f"  SNR={snr:.2f} [{solver['name']}] over {NUM_DESIGNS} designs: "
                  f"FDR mean {f[0]:.3f} (min {f[1]:.3f}, max {f[2]:.3f}),  "
                  f"TPR mean {t[0]:.3f} (min {t[1]:.3f}, max {t[2]:.3f})\n", flush=True)
            res.append(cells)
        results[solver["name"]] = res

    save_results(solvers, results, num_draws)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print(f"Running with {_NUM_WORKERS} workers")
    trx_14_fixed_designs()
    print("\ndemo_trex_14_mc_sim_fixed_designs.py complete.")
