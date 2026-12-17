# ==============================================================================
# demo_trex_15_mc_sim_noise_types.py
# ==============================================================================
#
# Classical T-Rex selector demo — Monte Carlo simulation under three noise
# types: Gaussian, Student t with 3 degrees of freedom and AR(1).
#
# Mirrors:
# cpp/trex_selector_methods/ad/trex_core/demo_trex_15_mc_sim_noise_types/demo_trex_15_mc_sim_noise_types.cpp
#
# Scenario of demo 02: n = 300, p = 1,000, the fixed support of s = 10 unit
# coefficients drawn with seed 24, Normal predictors redrawn per trial,
# tFDR = 0.1, SNR in {0.1, 0.5, 1, 2, 5}. Noise of unit marginal variance,
# scaled by sigma = sqrt(var(X beta) / SNR):
#  - gaussian: N(0, 1)
#  - t3:       Student t(3) draws times sqrt(1/3)
#  - ar1:      e_1 = z_1, e_i = 0.5 e_(i-1) + sqrt(0.75) z_i, z_i i.i.d. N(0, 1)
# Demo 02 is the Gaussian reference.
#
# Selector as in demo 02: K = 20, max_dummy_multiplier = 10, Normal dummies,
# STANDARD L-loop, use_max_T_stop, stagnation stop with a window of 7.
# Solvers TLARS, TOMP and TAFS_rho_0.3 (TREX_SOLVERS selects a subset).
#
# Seeds: trial m of SNR index i uses the data seed 24 + 1000 * i + m for every
# noise type and solver. X is drawn first from default_rng(seed) and the noise
# continues that generator, so the noise types share X and the signal of a
# trial and the Gaussian cells draw the data sets of demo 02. The selector is
# seeded with the same trial seed, so every cell is reproducible.
#
# Output (simulation_results/data/): demo_trex_15_mc_sim_noise_types.txt (one
# block per solver, an FDR and a TPR row per noise type) and the tidy CSV
# demo_trex_15_mc_sim_noise_types.csv with the columns
# solver, noise, metric, snr, value. Every finished cell is cached.
#
# ==============================================================================

import os
import sys

import numpy as np

import trexselector as tsn
from trexselector import metrics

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
_FILE_STEM   = "demo_trex_15_mc_sim_noise_types"
_NUM_WORKERS = resolve_workers()
_NUM_MC      = resolve_num_mc(200)   # TREX_NUM_MC for smoke runs

N_OBS       = 300
P_VARS      = 1000
S_TRUE      = 10
TFDR        = 0.1
SEED_OFFSET = 24   # as demo 02
AR1_RHO     = 0.5

SNR_VALUES   = [0.1, 0.5, 1.0, 2.0, 5.0]
NOISE_TYPES  = ["gaussian", "t3", "ar1"]
SOLVER_NAMES = ["TLARS", "TOMP", "TAFS_rho_0.3"]

# Selector control of demo 02, every option explicit (C++ reference)
_BASE_CTRL = dict(
    K                        = 20,
    max_dummy_multiplier     = 10,
    use_max_T_stop           = True,
    lloop_strategy           = "STANDARD",
    dummy_distribution       = dict(type="NORMAL"),
    tloop_stagnation_stop    = True,
    tloop_max_stagnant_steps = 7,
    opt_thresh               = 0.75,
    parallel_rnd_experiments = False,
    use_memory_mapping       = False,
)


# ==============================================================================
# Data generation and one trial
# ==============================================================================

def draw_noise(rng, noise, n):
    """Unit-variance noise of one type: gaussian, t3 or ar1 (stationary start)."""
    if noise == "t3":
        return rng.standard_t(3, n) * np.sqrt(1.0 / 3.0)
    z = rng.standard_normal(n)
    if noise == "ar1":
        e = np.empty(n)
        e[0] = z[0]
        for i in range(1, n):
            e[i] = AR1_RHO * e[i - 1] + np.sqrt(1.0 - AR1_RHO ** 2) * z[i]
        return e
    return z


def make_data(snr, noise, support, seed):
    """X with i.i.d. N(0, 1) entries and y = X beta + sigma e, sigma^2 = var(X beta) / snr.

    The variance uses ddof 1 as dgp_gauss_snr(), whose Gaussian draws this repeats.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N_OBS, P_VARS))
    signal = X[:, support] @ np.ones(len(support))
    sigma = np.sqrt(np.var(signal, ddof=1) / snr)
    return X, signal + sigma * draw_noise(rng, noise, N_OBS)


def _trial_worker(args):
    """One trial: data and selector seeded with the trial seed. Returns (FDP, TPP)."""
    seed = args["trial_seed"]
    X, y = make_data(args["snr"], args["noise"], args["support"], seed)
    ctrl = _make_trex_ctrl_from_dict(args)
    ctrl.tFDR = TFDR
    ctrl.seed = seed
    ctrl.verbose = False
    sel = tsn.TRexSelector(np.asfortranarray(X), y, ctrl)
    sel.select()
    return (metrics.fdp(sel.selected_indices, args["support"]),
            metrics.tpp(sel.selected_indices, args["support"]))


def run_cell(solver, noise, snr, base_seed, support, num_MC, num_workers):
    """Mean FDR and TPR of one (solver, noise, SNR) cell; trial m uses the seed base_seed + m."""
    label = f"SNR={snr:.2f} noise={noise} [{solver['name']}]"
    args_list = [dict(_BASE_CTRL, **solver, noise=noise, snr=snr, support=support, trial_seed=base_seed + mc)
                 for mc in range(num_MC)]

    def compute():
        print(f"  {label} — Running {num_MC} MC trials ...")
        res = np.array(list(_get_executor(num_workers, len(args_list)).map(_trial_worker, args_list)))
        return {"mean_FDR": float(np.mean(res[:, 0])), "mean_TPR": float(np.mean(res[:, 1]))}

    out = cell_cache.cached(f"trex_noise|{label}|{cell_cache.digest(args_list)}", compute)
    print(f"  {label} — done.  mean_TPR={out['mean_TPR']:.3f}  mean_FDR={out['mean_FDR']:.3f}\n")
    return out


# ==============================================================================
# Output: per-solver table (console + .txt) and tidy CSV
# ==============================================================================

def save_results(solvers, results, num_MC):
    """Print the per-solver tables and write the .txt and .csv files.

    results[solver_name][ni][si] is the run_cell() dict of one cell.
    """
    os.makedirs(_OUT_DIR, exist_ok=True)
    stem = _FILE_STEM + solver_filter.file_suffix()
    # Header ending with the dashed rule (merge_result_files.py reads this layout)
    lines = [
        "",
        "=" * 78,
        f"=== T-Rex FDR / TPR by noise type (mean over {num_MC} Monte Carlo trials) ===",
        f"    n = {N_OBS}, p = {P_VARS}, s = {S_TRUE}, tFDR = {TFDR}, K = 20, STANDARD L-loop, Normal dummies",
        "=" * 78,
        "",
        f"  {'SNR':<23}" + "".join(f"{snr:>10.2f}" for snr in SNR_VALUES),
        "-" * (25 + 10 * len(SNR_VALUES)),
    ]
    for solver in solvers:
        res = results[solver["name"]]
        lines += ["", solver["name"]]
        for ni, noise in enumerate(NOISE_TYPES):
            for metric in ("FDR", "TPR"):
                lines.append(f"  {metric + ' ' + noise:<23}"
                             + "".join(f"{cell['mean_' + metric]:>10.4f}" for cell in res[ni]))
    text = "\n".join(lines) + "\n\n"
    print(text, end="")

    txt_path = os.path.join(_OUT_DIR, f"{stem}.txt")
    with open(txt_path, "w") as fh:
        fh.write(text)
    print(f"[Info] TXT saved to: {txt_path}")

    csv_path = os.path.join(_OUT_DIR, f"{stem}.csv")
    with open(csv_path, "w") as fh:
        fh.write("solver,noise,metric,snr,value\n")
        for solver in solvers:
            res = results[solver["name"]]
            for ni, noise in enumerate(NOISE_TYPES):
                for si, snr in enumerate(SNR_VALUES):
                    key = f"{solver['name']},{noise},"
                    fh.write(f"{key}FDR,{snr:.6f},{res[ni][si]['mean_FDR']:.6f}\n")
                    fh.write(f"{key}TPR,{snr:.6f},{res[ni][si]['mean_TPR']:.6f}\n")
    print(f"[Info] CSV saved to: {csv_path}\n")


# ==============================================================================
# MC simulation — noise types over the SNR sweep
# ==============================================================================

def trx_15_noise_types(num_MC=_NUM_MC, num_workers=_NUM_WORKERS):
    """Run the noise type x SNR grid for every selected solver."""
    print(f"\n{'=' * 70}")
    print("MC Simulation — noise types (Gaussian, t(3), AR(1))  |  TLARS / TOMP / TAFS")
    print(f"n = {N_OBS},  p = {P_VARS},  s = {S_TRUE},  tFDR = {TFDR},  num_MC = {num_MC}  [new X per trial]")

    # Fixed support of demo 02, shared by all trials, noise types and solvers
    support = make_support_random(S_TRUE, P_VARS, seed=SEED_OFFSET).tolist()
    print(f"True support (cardinality {S_TRUE}): {{{', '.join(str(x) for x in support)}}}\n")

    # TREX_SOLVERS selects a subset (solver_filter.py), its tables get a suffix
    solvers = selected_solvers([s for s in SOLVERS_DEFAULT if s["name"] in SOLVER_NAMES])

    results = {}
    for solver in solvers:
        print(f"{'=' * 60}\nSolver: {solver['name']}\n{'=' * 60}")
        res = []
        for noise in NOISE_TYPES:
            print(f"Noise: {noise}")
            res.append([run_cell(solver, noise, snr, SEED_OFFSET + si * 1000, support, num_MC, num_workers)
                        for si, snr in enumerate(SNR_VALUES)])
        results[solver["name"]] = res
        print()

    save_results(solvers, results, num_MC)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print(f"Running with {_NUM_WORKERS} workers")
    trx_15_noise_types()
    print("\ndemo_trex_15_mc_sim_noise_types.py complete.")
