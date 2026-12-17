# ==============================================================================
# demo_trex_13_mc_sim_fixed_design.py
# ==============================================================================
#
# Classical T-Rex selector demo — Monte Carlo simulation on one fixed design:
# X is drawn once and kept, only the noise varies per trial.
#
# Mirrors:
#  cpp/trex_selector_methods/ad/trex_core/demo_trex_13_mc_sim_fixed_design/demo_trex_13_mc_sim_fixed_design.cpp.
#
# Demo 02 draws a new X in every trial, so its FDR and TPR average over designs
# and noise. Here every trial draws X from the same seed X_SEED, so all trials
# see the same matrix, the same signal X beta and, per SNR, the same noise level
# sigma^2 = var(X beta) / SNR (dgp_gauss_snr's calibration). Only the noise draw
# and the dummies of the selector change, and the FDR and TPR are those of this
# one design.
#
# Data and selector as in demo 02: n = 300, p = 1,000, s = 10 unit coefficients
# on demo 02's support (make_support_random(s, p, seed=24)), Normal predictors
# and noise, SNR in {0.1, 0.5, 1, 2, 5}, tFDR = 0.1, K = 20,
# max_dummy_multiplier = 10, Normal dummies, STANDARD L-loop, use_max_T_stop,
# stagnation stop with window 7, opt_thresh = 0.75. Solvers TLARS, TOMP and
# TAFS (rho_afs = 0.3), TREX_SOLVERS selects a subset. num_MC = 200 trials per
# cell, TREX_NUM_MC overrides it.
#
# Seeds: X comes from np.random.default_rng(X_SEED = 700,024) in every trial.
# Trial mc at SNR index i uses the data seed 24 + 1000 * i + mc for its noise
# (demo 02's seeds) and seeds the selector with it, so every cell is
# reproducible.
#
# Output (simulation_results/data/): the console table in
# demo_trex_13_mc_sim_fixed_design_trex_results_n300_p1000_stagnation_window_7.txt
# and the tidy CSV of the same stem with the columns solver, metric, snr, value
# (metrics FDR and TPR). Every finished cell is cached, so a stopped run resumes.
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
    print_solver_table,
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
_NUM_MC      = resolve_num_mc(200)   # TREX_NUM_MC for smoke runs

N_OBS          = 300
P_VARS         = 1000
S_TRUE         = 10
SEED_OFFSET    = 24        # data seeds as demo 02
X_SEED         = 700_024   # the fixed design
STAGNANT_STEPS = 7
TFDR           = 0.1
SNR_VALUES     = [0.1, 0.5, 1.0, 2.0, 5.0]

# Demo 02 configuration, every option explicit (C++ reference)
_BASE_CTRL = dict(
    K                        = 20,
    max_dummy_multiplier     = 10,
    use_max_T_stop           = True,
    dummy_distribution       = dict(type="NORMAL"),
    lloop_strategy           = "STANDARD",
    tloop_stagnation_stop    = True,
    tloop_max_stagnant_steps = STAGNANT_STEPS,
    parallel_rnd_experiments = False,
    opt_thresh               = 0.75,
    use_memory_mapping       = False,
)


# ==============================================================================
# Data: the fixed design and the noise of one trial
# ==============================================================================

def fixed_design():
    """The fixed design: i.i.d. N(0, 1) entries from X_SEED, the same matrix at every call."""
    return np.random.default_rng(X_SEED).standard_normal((N_OBS, P_VARS))


def noise_sd(X, support, snr):
    """Noise sd of dgp_gauss_snr: sqrt(var(X beta) / snr) with unit coefficients, ddof = 1."""
    return float(np.sqrt(np.var(X[:, support].sum(axis=1), ddof=1) / snr))


def _trial(args):
    """One trial (worker): the fixed X, new noise from the trial seed, the selector seeded with it."""
    import trexselector as tsn
    from trexselector import metrics

    support = args["support"]
    X = fixed_design()
    noise = np.random.default_rng(args["trial_seed"]).standard_normal(N_OBS)
    y = X[:, support].sum(axis=1) + noise_sd(X, support, args["snr"]) * noise

    ctrl = _make_trex_ctrl_from_dict(args)
    ctrl.tFDR = TFDR
    ctrl.seed = int(args["trial_seed"])
    ctrl.verbose = False
    sel = tsn.TRexSelector(np.asfortranarray(X), y, ctrl)
    sel.select()
    return metrics.fdp(sel.selected_indices, support), metrics.tpp(sel.selected_indices, support)


def run_cell(solver, snr, base_seed, support, num_MC, num_workers):
    """Mean FDR and TPR of one solver x SNR cell (resumable through the cell cache)."""
    label = f"SNR={snr:.2f} [{solver['name']}]"
    args_list = [
        dict(snr=snr, trial_seed=base_seed + mc, support=support,
             solver_name=solver["solver_name"], lambda2=solver["lambda2"],
             rho_afs=solver["rho_afs"], ncgmp_variant=solver["ncgmp_variant"], **_BASE_CTRL)
        for mc in range(num_MC)
    ]

    def compute():
        print(f"  {label} — Running {num_MC} MC trials ...")
        res = np.array(list(_get_executor(num_workers, len(args_list)).map(_trial, args_list)))
        return {"mean_FDR": float(res[:, 0].mean()), "mean_TPR": float(res[:, 1].mean())}

    out = cell_cache.cached(f"fixed_design|{label}|{cell_cache.digest(args_list)}", compute)
    print(f"  {label} — done.  mean_TPR={out['mean_TPR']:.3f}  mean_FDR={out['mean_FDR']:.3f}\n")
    return out


# ==============================================================================
# Output: console table (.txt) and tidy CSV
# ==============================================================================

def save_results(stem, num_MC, names, fdr_mat, tpr_mat):
    """Write the console table to <stem>.txt and the solver,metric,snr,value CSV to <stem>.csv."""
    os.makedirs(_OUT_DIR, exist_ok=True)
    txt_path = os.path.join(_OUT_DIR, f"{stem}.txt")
    with open(txt_path, "w") as fh:
        print_solver_table(names, SNR_VALUES, fdr_mat, tpr_mat, num_MC=num_MC, file=fh)
    print(f"[Info] Results saved to:     {txt_path}")

    csv_path = os.path.join(_OUT_DIR, f"{stem}.csv")
    with open(csv_path, "w") as fh:
        fh.write("solver,metric,snr,value\n")
        for i, name in enumerate(names):
            for j, snr in enumerate(SNR_VALUES):
                fh.write(f"{name},FDR,{snr:.6f},{fdr_mat[i, j]:.6f}\n")
                fh.write(f"{name},TPR,{snr:.6f},{tpr_mat[i, j]:.6f}\n")
    print(f"[Info] CSV results saved to: {csv_path}")


# ==============================================================================
# MC simulation — one fixed design
# ==============================================================================

def trx_13_mc_sim_fixed_design(num_MC=_NUM_MC, num_workers=_NUM_WORKERS):
    """FDR and TPR over the SNR grid on one fixed design."""
    print(f"\n{'=' * 70}")
    print("MC Simulation — one fixed design  |  TLARS / TOMP / TAFS")
    print(f"n = {N_OBS},  p = {P_VARS},  s = {S_TRUE},  num_MC = {num_MC}  [X fixed, X_SEED = {X_SEED}]")

    support = make_support_random(S_TRUE, P_VARS, seed=24).tolist()
    print(f"True support (cardinality {S_TRUE}): {{{', '.join(str(x) for x in support)}}}")
    X = fixed_design()
    sds = "  ".join(f"{snr:.1f}: {noise_sd(X, support, snr):.4f}" for snr in SNR_VALUES)
    print(f"Noise sd per SNR (the same in every trial):  {sds}\n")

    # TLARS, TOMP and TAFS_rho_0.3 of demo 02's list; TREX_SOLVERS selects a subset
    solvers = selected_solvers([s for s in SOLVERS_DEFAULT if s["name"] in ("TLARS", "TOMP", "TAFS_rho_0.3")])
    names = [s["name"] for s in solvers]
    fdr_mat = np.zeros((len(solvers), len(SNR_VALUES)))
    tpr_mat = np.zeros((len(solvers), len(SNR_VALUES)))

    for i, solver in enumerate(solvers):
        print(f"Solver: {solver['name']}")
        for j, snr in enumerate(SNR_VALUES):
            out = run_cell(solver, snr, SEED_OFFSET + 1000 * j, support, num_MC, num_workers)
            fdr_mat[i, j] = out["mean_FDR"]
            tpr_mat[i, j] = out["mean_TPR"]
        print()

    stem = (f"demo_trex_13_mc_sim_fixed_design_trex_results_n{N_OBS}_p{P_VARS}"
            f"_stagnation_window_{STAGNANT_STEPS}{solver_filter.file_suffix()}")
    save_results(stem, num_MC, names, fdr_mat, tpr_mat)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print(f"Running with {_NUM_WORKERS} workers")
    trx_13_mc_sim_fixed_design()
    print("\ndemo_trex_13_mc_sim_fixed_design.py complete.")
