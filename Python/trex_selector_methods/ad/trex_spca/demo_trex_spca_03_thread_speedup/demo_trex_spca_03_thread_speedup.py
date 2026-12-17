# ==============================================================================
# demo_trex_spca_03_thread_speedup.py
# ==============================================================================
#
# Thread speed-up of the T-Rex sparse PCA selector. Python counterpart of
# cpp demo_trex_spca_03_thread_speedup.cpp.
#
# Part 1 times one selection with the thread options of TRexSPCAControl at 1, 4
# and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and 8 worker processes
# (spawn) with the selector single-threaded inside each worker.
#
# Usage: python demo_trex_spca_03_thread_speedup.py
#   Env: TREX_NUM_MC - trial count of Part 2 (default 24)
# ==============================================================================

import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

import numpy as np  # noqa: E402

import trexselector as tsn  # noqa: E402
from trexselector.utils import get_max_threads  # noqa: E402

from trex_spca_sim_utils import (center_columns, evaluate_spca,  # noqa: E402
                                 generate_sparse_factor_model)


# ==============================================================================
# Settings
# ==============================================================================

# Scenario of demo 01 at its grid point SNR = 0 dB: three factors, three components
N_OBS = 50            # observations
P_VARS = 100          # variables
P1_ACTIVE = 5         # non-zero loadings per factor
NUM_FACTORS = 3       # factors of the data, components of the selector
POOL_SIZE = 30        # shared pool of the factor supports
SNR_DB = 0.0
TFDR = 0.1
SEED_OFFSET = 42      # trial mc: data and selector seed 42 + 1000 mc
SEED_BAND = 1000      # Part 1 uses the seed of trial 0
NUM_MC = 24           # Part 2 trials, full rounds on 4 and 8 workers
TIMED_RUNS = 3        # Part 1: median of 3 runs

THREAD_COUNTS = (1, 4, 8)

# name, outer (parallel_rnd_experiments + max_outer_threads), inner (max_inner_threads)
THREAD_OPTIONS = (
    ("max_inner_threads", False, True),
    ("max_outer_threads", True, False),
    ("outer + inner", True, True),
)


# ==============================================================================
# Thread options and helpers
# ==============================================================================

def trial_seed(mc):
    """Seed of trial mc (data and selector)."""
    return SEED_OFFSET + SEED_BAND * mc


def make_data(seed):
    """Centered data of one seed from the sparse factor model of the suite."""
    dat = generate_sparse_factor_model(n=N_OBS, p=P_VARS, p1=P1_ACTIVE, M=NUM_FACTORS, target_snr=SNR_DB,
                                       overlap_pool_size=POOL_SIZE, seed=seed)
    dat["X"] = center_columns(dat["X"])
    return dat


def make_control(seed, outer=False, inner=False, threads=1):
    """Selector control of the demo: the defaults of TRexSPCAControl (TENET_AUG, lambda2 by CV_1SE_CCD over
    1,000 values, K = 20, ACTIVE_SET), with threads threads on the chosen fields."""
    ctrl = tsn.TRexSPCAControl()
    ctrl.M = NUM_FACTORS
    ctrl.tFDR = TFDR
    ctrl.seed = seed
    ctrl.parallel_rnd_experiments = outer
    if outer:
        ctrl.max_outer_threads = threads
    if inner:
        ctrl.max_inner_threads = threads
    return ctrl


def run_selection(X, ctrl):
    """One selection on a Fortran-ordered copy (the selector centers X in place).

    Returns the selector and the wall time of construction and select(), the copy excluded.
    """
    X_run = np.array(X, order="F")
    start = time.perf_counter()
    sel = tsn.TRexSPCASelector(X_run, ctrl)
    sel.select()
    return sel, time.perf_counter() - start


def active_sets(sel):
    """Active set of each component, sorted."""
    return [sorted(int(i) for i in a) for a in sel.active_sets]


def median_seconds(X, ctrl):
    """Median wall time of TIMED_RUNS selections and the active sets of the last run."""
    times = []
    for _ in range(TIMED_RUNS):
        sel, seconds = run_selection(X, ctrl)
        times.append(seconds)
    return sorted(times)[TIMED_RUNS // 2], active_sets(sel)


# ==============================================================================
# Part 1: one selection with the thread options of TRexSPCAControl
# ==============================================================================

def part1_one_selection(out, rows):
    """Time one selection serially and with each thread option at 4 and 8 threads."""
    dat = make_data(trial_seed(0))
    seed = trial_seed(0)

    run_selection(dat["X"], make_control(seed))  # untimed warm-up run

    serial_seconds, reference = median_seconds(dat["X"], make_control(seed))
    part_rows = [dict(part=1, option="serial", threads=THREAD_COUNTS[0], seconds=serial_seconds, speedup=1.0,
                      selection="reference")]

    for name, outer, inner in THREAD_OPTIONS:
        for threads in THREAD_COUNTS[1:]:
            seconds, selected = median_seconds(dat["X"], make_control(seed, outer, inner, threads))
            part_rows.append(dict(part=1, option=name, threads=threads, seconds=seconds,
                                  speedup=serial_seconds / seconds,
                                  selection="same selection" if selected == reference else "DIFFERENT selection"))

    lines = [f"\nPart 1: one selection, median of {TIMED_RUNS} runs after one warm-up run",
             f"  {'option':<20}{'threads':>8}{'time [s]':>11}{'speed-up':>11}   selection",
             "  " + "-" * 68]
    for r in part_rows:
        lines.append(f"  {r['option']:<20}{r['threads']:>8}{r['seconds']:>11.2f}{r['speedup']:>11.2f}"
                     f"   {r['selection']}")
    out("\n".join(lines) + "\n")
    rows.extend(part_rows)


# ==============================================================================
# Part 2: Monte Carlo trials across workers
# ==============================================================================

def _trial(mc):
    """One trial: support FDP and TPP of the first component, PEV of all components (suite evaluator)."""
    seed = trial_seed(mc)
    dat = make_data(seed)
    sel, _ = run_selection(dat["X"], make_control(seed))
    m = evaluate_spca(dat["X"], np.asarray(sel.V), np.asarray(sel.Z), dat["V"])
    return m["fdr"], m["tpr"], m["pev"]


def _warm_up(_):
    """Keep a worker busy for a moment, so every worker of the pool starts."""
    time.sleep(0.2)
    return os.getpid()


def part2_mc_trials(num_mc, out, rows):
    """Run the trials on 1, 4 and 8 worker processes, the selector serial inside each worker.

    One worker runs the trials in this process. The pools of 4 and 8 workers start before the clock.
    """
    part_rows = []
    serial_seconds = 0.0
    for workers in THREAD_COUNTS:
        if workers == 1:
            start = time.perf_counter()
            results = [_trial(mc) for mc in range(num_mc)]
            seconds = time.perf_counter() - start
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                list(pool.map(_warm_up, range(workers)))
                start = time.perf_counter()
                results = list(pool.map(_trial, range(num_mc)))
                seconds = time.perf_counter() - start
        if workers == THREAD_COUNTS[0]:
            serial_seconds = seconds
        arr = np.asarray(results)
        part_rows.append(dict(part=2, option="trial workers", threads=workers, seconds=seconds,
                              speedup=serial_seconds / seconds, selection="", mean_fdp=arr[:, 0].mean(),
                              mean_tpp=arr[:, 1].mean(), mean_pev=arr[:, 2].mean()))

    lines = [f"\nPart 2: {num_mc} Monte Carlo trials, the selector single-threaded in each worker",
             f"  {'workers':>7}{'time [s]':>11}{'speed-up':>11}{'mean FDP':>11}{'mean TPP':>11}{'mean PEV':>11}",
             "  " + "-" * 62]
    for r in part_rows:
        lines.append(f"  {r['threads']:>7}{r['seconds']:>11.2f}{r['speedup']:>11.2f}{r['mean_fdp']:>11.4f}"
                     f"{r['mean_tpp']:>11.4f}{r['mean_pev']:>11.4f}")
    out("\n".join(lines) + "\n")
    rows.extend(part_rows)


# ==============================================================================
# Output: CSV of both tables
# ==============================================================================

def save_csv(path, rows):
    """Write the rows of both parts as a CSV (empty fields where a column does not apply)."""
    with open(path, "w") as csv:
        csv.write("part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp,mean_pev\n")
        for r in rows:
            means = (f"{r['mean_fdp']:.6f},{r['mean_tpp']:.6f},{r['mean_pev']:.6f}" if r["part"] == 2 else ",,")
            csv.write(f"{r['part']},{r['option']},{r['threads']},{r['seconds']:.4f},{r['speedup']:.4f},"
                      f"{r['selection']},{means}\n")


# ==============================================================================
# Main
# ==============================================================================

def main():
    folder = os.path.join(_THIS_DIR, "simulation_results", "data")
    os.makedirs(folder, exist_ok=True)
    stem = "demo_trex_spca_03_thread_speedup"
    txt = open(os.path.join(folder, stem + ".txt"), "w")

    def out(text):
        print(text, end="", flush=True)
        txt.write(text)

    # Trial count, TREX_NUM_MC for smoke runs
    env_mc = os.environ.get("TREX_NUM_MC", "").strip()
    num_mc = int(env_mc) if env_mc.isdigit() and int(env_mc) > 0 else NUM_MC

    out("Demo: T-Rex SPCA selector thread speed-up\n"
        f"n = {N_OBS}, p = {P_VARS}, M = {NUM_FACTORS} factors and components, p1 = {P1_ACTIVE}, "
        f"SNR = {SNR_DB:g} dB, tFDR = {TFDR:g}\n"
        "Selector: K = 20, TENET_AUG, lambda2 by CV_1SE_CCD over 1000 values, ACTIVE_SET\n"
        f"Thread counts 1, 4 and 8 (OpenMP can run {get_max_threads()} threads here)\n"
        "Rule: workers x inner threads <= cores (8 performance cores on the reference machine)\n")

    rows = []
    part1_one_selection(out, rows)
    part2_mc_trials(num_mc, out, rows)
    txt.close()

    save_csv(os.path.join(folder, stem + ".csv"), rows)
    print(f"\n[Info] Results saved to: {os.path.join(folder, stem)}.{{txt,csv}}")


if __name__ == "__main__":
    main()
