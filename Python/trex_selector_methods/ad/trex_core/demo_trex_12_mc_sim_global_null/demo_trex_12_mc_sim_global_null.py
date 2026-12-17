# ==============================================================================
# demo_trex_12_mc_sim_global_null.py
# ==============================================================================
#
# Classical T-Rex selector demo — the global null: y is pure noise, independent
# of X, for three base solvers (TLARS, TOMP, TAFS) over the target FDR.
#
# Mirrors:
#  cpp/trex_selector_methods/ad/trex_core/demo_trex_12_mc_sim_global_null/demo_trex_12_mc_sim_global_null.cpp.
#
# With no true variable every selection is false, so the FDR equals the share
# of trials that select anything (the family-wise error rate). The demo records
# that share (FDR) and the mean number of selected variables (NSEL) per solver
# and tFDR. Data, seeds, selector and output files: see README.md.
#
# ==============================================================================

import os
import sys
import time

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trex_sim_common import (  # noqa: E402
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
_FILE_STEM   = "demo_trex_12_mc_sim_global_null"
_NUM_WORKERS = resolve_workers()
_NUM_MC      = resolve_num_mc(200)   # TREX_NUM_MC for smoke runs

N_OBS       = 300
P_VARS      = 1000
SEED_OFFSET = 24  # as demos 02-09

TFDR_VALUES = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]

# Base solvers (rho_afs only meaningful for TAFS)
_SOLVERS = [
    dict(solver_name="TLARS", name="TLARS",        lambda2=0.0, rho_afs=0.0, ncgmp_variant=0),
    dict(solver_name="TOMP",  name="TOMP",         lambda2=0.0, rho_afs=0.0, ncgmp_variant=0),
    dict(solver_name="TAFS",  name="TAFS_rho_0.3", lambda2=0.0, rho_afs=0.3, ncgmp_variant=0),
]

# Demo 09 configuration, every option explicit (C++ reference).
# tloop_stagnation_stop = None is the tri-state AUTO (C++ nullopt).
_BASE_CTRL = dict(
    K                        = 20,
    max_dummy_multiplier     = 10,
    use_max_T_stop           = True,
    opt_thresh               = 0.75,
    lloop_strategy           = "STANDARD",
    dummy_distribution       = dict(type="NORMAL"),
    tloop_stagnation_stop    = None,    # AUTO (C++ nullopt)
    tloop_max_stagnant_steps = 5,
    parallel_rnd_experiments = False,
    use_memory_mapping       = False,
)


# ==============================================================================
# One trial (module level, so the spawned workers can import it)
# ==============================================================================

def _null_trial(args):
    """One global-null trial: draw X and y, run the selector, return its FDP, selection size, L, T and seconds."""
    import trexselector as tsn
    from trexselector import metrics

    start = time.perf_counter()
    rng = np.random.default_rng(args["trial_seed"])
    X = rng.standard_normal((args["n"], args["p"]))   # draw order of dgp_gauss_snr
    y = rng.standard_normal(args["n"])                 # pure noise, independent of X

    ctrl = _make_trex_ctrl_from_dict(args)
    ctrl.tFDR = args["tFDR"]
    ctrl.seed = int(args["trial_seed"])
    ctrl.verbose = False
    sel = tsn.TRexSelector(np.asfortranarray(X), y, ctrl)
    sel.select()

    # Empty true support: the FDP is 1 for any selection and 0 for none
    selected = list(sel.selected_indices)
    return {"fdp": metrics.fdp(selected, []), "nsel": len(selected),
            "L": sel.dummy_multiplier_L, "T": sel.T_stop, "sec": time.perf_counter() - start}


# ==============================================================================
# Monte Carlo cell (the helpers report no selection size, so the loop is here)
# ==============================================================================

def _sd(x):
    """Bessel-corrected standard deviation (0 for a single value, as in C++)."""
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def run_null_cell(solver, tfdr, num_MC, num_workers):
    """Run the trials of one (solver, tFDR) cell on the worker pool (resumable grid cell).

    Trial m (0-based) uses the seed SEED_OFFSET + m, the selector is seeded with it.
    Returns a dict with fdr, sd_fdr, nsel, sd_nsel, avg_L, avg_T and sec (mean seconds per trial).
    """
    label = f"tFDR={tfdr:.3f} [{solver['name']}]"
    args_list = [
        {
            "n": N_OBS, "p": P_VARS, "trial_seed": SEED_OFFSET + m, "tFDR": tfdr,
            "solver_name": solver["solver_name"], "lambda2": solver["lambda2"],
            "rho_afs": solver["rho_afs"], "ncgmp_variant": solver["ncgmp_variant"],
            **_BASE_CTRL,
        }
        for m in range(num_MC)
    ]

    def compute():
        print(f"  {label} — Running {num_MC} MC trials ...", flush=True)
        res = list(_get_executor(num_workers, len(args_list)).map(_null_trial, args_list))
        fdp, nsel = (np.array([r[k] for r in res], dtype=float) for k in ("fdp", "nsel"))
        return {
            "fdr": float(np.mean(fdp)), "sd_fdr": _sd(fdp),
            "nsel": float(np.mean(nsel)), "sd_nsel": _sd(nsel),
            "avg_L": float(np.mean([r["L"] for r in res])),
            "avg_T": float(np.mean([r["T"] for r in res])),
            "sec": float(np.mean([r["sec"] for r in res])),
        }

    out = cell_cache.cached(f"trex_null|{label}|{cell_cache.digest(args_list)}", compute)
    print(f"  {label} — done. FDR={out['fdr']:.3f}  NSEL={out['nsel']:.3f}  L={out['avg_L']:.2f}  "
          f"T={out['avg_T']:.2f}  ({out['sec']:.2f} s per trial)\n", flush=True)
    return out


# ==============================================================================
# Output: table (console + .txt) and tidy CSV
# ==============================================================================

def save_results(solvers, results, num_MC, file_stem):
    """Print the table and write the .txt and .csv files.

    results[solver_name][ti] is the run_null_cell() dict of one cell.
    """
    os.makedirs(_OUT_DIR, exist_ok=True)
    label_w, col_w = 16, 8
    lines = [
        "",
        "=" * 78,
        f"=== T-Rex under the global null: FDR and NSEL vs. target FDR (mean over {num_MC} trials) ===",
        f"    n = {N_OBS}, p = {P_VARS}, s = 0, y independent of X, K = 20, STANDARD L-loop, Normal dummies",
        "=" * 78,
        "",
        f"{'  tFDR':<{label_w}}" + "".join(f"{t:>{col_w}.3f}" for t in TFDR_VALUES),
        "-" * (label_w + col_w * len(TFDR_VALUES)),
    ]
    for solver in solvers:
        res = results[solver["name"]]
        lines += ["", solver["name"]]
        for label, key in (("FDR", "fdr"), ("NSEL", "nsel"), ("Avg L", "avg_L"), ("Avg T", "avg_T"),
                           ("sec/trial", "sec")):
            lines.append(f"{'  ' + label:<{label_w}}" + "".join(f"{cell[key]:>{col_w}.3f}" for cell in res))
    lines.append("")
    text = "\n".join(lines) + "\n"
    print(text)

    txt_path = os.path.join(_OUT_DIR, f"{file_stem}.txt")
    with open(txt_path, "w") as fh:
        fh.write(text)
    print(f"[Info] TXT saved to: {txt_path}")

    csv_path = os.path.join(_OUT_DIR, f"{file_stem}.csv")
    with open(csv_path, "w") as fh:
        fh.write("solver,tfdr,metric,mean,sd\n")
        for solver in solvers:
            for tfdr, cell in zip(TFDR_VALUES, results[solver["name"]]):
                key = f"{solver['name']},{tfdr:.6f},"
                fh.write(f"{key}FDR,{cell['fdr']:.6f},{cell['sd_fdr']:.6f}\n")
                fh.write(f"{key}NSEL,{cell['nsel']:.6f},{cell['sd_nsel']:.6f}\n")
    print(f"[Info] CSV saved to: {csv_path}\n")


# ==============================================================================
# MC simulation — FDR and NSEL vs. target FDR under the global null
# ==============================================================================

def trx_12_global_null(num_MC=_NUM_MC, num_workers=_NUM_WORKERS):
    """Sweep tFDR for TLARS, TOMP and TAFS on pure-noise responses."""
    print(f"\n{'=' * 70}")
    print("MC Simulation — global null (y independent of X)  |  TLARS / TOMP / TAFS")
    print(f"  n = {N_OBS},  p = {P_VARS},  s = 0,  num_MC = {num_MC}  [X and y redrawn per trial]")
    print(f"  tFDR grid: {len(TFDR_VALUES)} values\n")

    # TREX_SOLVERS selects a subset (solver_filter.py), its tables get a suffix
    solvers = selected_solvers(_SOLVERS)
    results = {}
    for solver in solvers:
        print(f"{'=' * 60}\nSolver: {solver['name']}\n{'=' * 60}")
        results[solver["name"]] = [run_null_cell(solver, tfdr, num_MC, num_workers) for tfdr in TFDR_VALUES]

    save_results(solvers, results, num_MC, _FILE_STEM + solver_filter.file_suffix())


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print(f"Running with {_NUM_WORKERS} workers")
    trx_12_global_null()
    print("\ndemo_trex_12_mc_sim_global_null.py complete.")
