# ==============================================================================
# demo_trex_scr_08_biobank_thread_speedup.py
# ==============================================================================
#
# Thread speed-up of the biobank Screen-TRex selector (Algorithm 1).
#
# One selection screens q = 5 phenotypes that share one design matrix. Per
# phenotype the selector runs the screening (K experiments at T = 1, L = p) with
# its bootstrap confidence interval, and the T-Rex selector as fallback when
# neither FDR estimate lies in [0.05, 0.15].
#
#  - Part 1 times one selection with the thread options of the control at 1, 4
#    and 8 threads.
#  - Part 2 runs Monte Carlo trials on 1, 4 and 8 worker processes (spawn),
#    the selector single-threaded inside each worker.
#
# Mirrors:
#   cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_08_biobank_thread_speedup/
#       demo_trex_scr_08_biobank_thread_speedup.cpp
#
# The data come from NumPy's generator with the seeds of the C++ demo, so the
# numbers are comparable to the C++ ones, not identical. Supports are 0-based.
# ==============================================================================

import multiprocessing
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import trexselector as tsn
from trexselector import metrics
from trexselector.utils import get_max_threads

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SUITE_DIR = os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _SUITE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trex_scr_bb_common import _build_biobank_ctrl  # noqa: E402
from trex_scr_common import _make_response  # noqa: E402

_OUT_DIR = os.path.join(_THIS_DIR, "simulation_results", "data")

# Multi-phenotype study of demo 04: q phenotypes share one design matrix
N_OBS = 300
P_VARS = 1000
Q_PHENO = 5
S_TRUE = 5
SNR = 1.0
SEED_BASE = 1000      # trial t: data and selector seed 1000 + t, Part 1 is trial 0
TIMED_RUNS = 3        # Part 1: median of 3 runs
THREAD_COUNTS = (1, 4, 8)

# Part 1 options: (name, outer = parallel_rnd_experiments + max_outer_threads, inner = max_inner_threads)
THREAD_OPTIONS = (("max_inner_threads", False, True),
                  ("max_outer_threads", True, False),
                  ("outer + inner", True, True))


# ==============================================================================
# Data, control and selection
# ==============================================================================

def num_mc(value):
    """Monte Carlo trials: TREX_NUM_MC when set (smoke runs), else value."""
    n = os.environ.get("TREX_NUM_MC", "")
    return int(n) if n.isdigit() and int(n) > 0 else value


def make_trial(trial):
    """Draw trial t: X from the seed 1000 + t, the support and the noise of
    phenotype k from 500000 + q * seed + k and 600000 + q * seed + k.

    Returns (X, Y, supports) with X and Y in Fortran order (read zero-copy).
    """
    seed = SEED_BASE + trial
    X = np.asfortranarray(np.random.default_rng(seed).standard_normal((N_OBS, P_VARS)))
    Y = np.zeros((N_OBS, Q_PHENO), order="F")
    supports = []
    for k in range(Q_PHENO):
        phen = Q_PHENO * seed + k
        sup = np.sort(np.random.default_rng(500000 + phen).choice(P_VARS, size=S_TRUE, replace=False))
        beta = np.zeros(P_VARS)
        beta[sup] = 1.0
        Y[:, k] = _make_response(X, beta, SNR, np.random.default_rng(600000 + phen))
        supports.append(sup.tolist())
    return X, Y, supports


def make_control(seed):
    """The suite's biobank control (K = 20, R_boot = 1000, TLARS, STANDARD), serial.

    The seed (phenotype k runs with seed + k) makes a selection independent of the threads.
    """
    ctrl = _build_biobank_ctrl({"use_mmap": False, "K": 20, "R_boot": 1000,
                                "lower_bound_FDR": 0.05, "upper_bound_FDR": 0.15, "tFDR": 0.10})
    ctrl.seed = seed
    return ctrl


def with_threads(ctrl, outer, inner, threads):
    """ctrl with threads threads on the fields of one option."""
    ctrl.parallel_rnd_experiments = outer
    if outer:
        ctrl.max_outer_threads = threads
    if inner:
        ctrl.max_inner_threads = threads
    return ctrl


def run_selection(X, Y, ctrl):
    """Screen every phenotype on a copy of the data (the inner selectors standardize X in place).

    Returns (seconds, results): the wall time of construction and select(), the copy excluded.
    """
    Xc, Yc = X.copy(order="F"), Y.copy(order="F")
    start = time.perf_counter()
    results = tsn.TRexBiobankScreeningSelector(Xc, Yc, ctrl).select()
    return time.perf_counter() - start, results


def median_seconds(X, Y, ctrl):
    """Median wall time of TIMED_RUNS selections and the results of the last run."""
    times = []
    results = []
    for _ in range(TIMED_RUNS):
        seconds, results = run_selection(X, Y, ctrl)
        times.append(seconds)
    return sorted(times)[len(times) // 2], results


def selection_key(results):
    """Route and selected indices of every phenotype, to compare two runs."""
    return [(r.method_used, list(r.selected_indices)) for r in results]


def run_trial(trial):
    """One Monte Carlo trial, selector single-threaded: (FDP, TPP) per phenotype."""
    X, Y, supports = make_trial(trial)
    results = tsn.TRexBiobankScreeningSelector(X, Y, make_control(SEED_BASE + trial)).select()
    return [(metrics.fdp(list(r.selected_indices), sup), metrics.tpp(list(r.selected_indices), sup))
            for r, sup in zip(results, supports)]


def _wait_for_all(barrier):
    """Pool initializer: returns once every worker has started and imported the package."""
    barrier.wait()


def _pid(_):
    """Untimed task that starts the workers."""
    return os.getpid()


def start_pool(workers):
    """Spawn-context pool whose workers all run before the clock starts."""
    ctx = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                               initializer=_wait_for_all, initargs=(ctx.Barrier(workers),))
    list(pool.map(_pid, range(workers)))
    return pool


# ==============================================================================
# Part 1: one selection with the thread options of the control
# ==============================================================================

def part1_one_selection(out, csv_rows):
    """Time one selection (trial 0) serially and with each thread option at 4 and 8 threads."""
    X, Y, _ = make_trial(0)

    out(f"\nPart 1: one selection of {Q_PHENO} phenotypes, median of {TIMED_RUNS} runs after one warm-up run")
    out(f"  {'option':<20}{'threads':>8}{'time [s]':>11}{'speed-up':>11}   selection")
    out("  " + "-" * 68)

    def add_row(option, threads, seconds, speedup, selection):
        out(f"  {option:<20}{threads:>8}{seconds:>11.2f}{speedup:>11.2f}   {selection}")
        csv_rows.append(f"1,{option},{threads},{seconds:.4f},{speedup:.4f},{selection},,")

    run_selection(X, Y, make_control(SEED_BASE))  # untimed warm-up run

    serial_seconds, reference = median_seconds(X, Y, make_control(SEED_BASE))
    add_row("serial", THREAD_COUNTS[0], serial_seconds, 1.0, "reference")

    for name, outer, inner in THREAD_OPTIONS:
        for threads in THREAD_COUNTS[1:]:
            seconds, results = median_seconds(X, Y, with_threads(make_control(SEED_BASE), outer, inner, threads))
            add_row(name, threads, seconds, serial_seconds / seconds,
                    "same selection" if selection_key(results) == selection_key(reference)
                    else "DIFFERENT selection")

    # Which phenotypes the screening settled and which went to the fallback
    routes = Counter(r.method_used for r in reference)
    out("  Routes at 1 thread: " + ", ".join(f"{c} x {m}" for m, c in sorted(routes.items())))


# ==============================================================================
# Part 2: Monte Carlo trials across workers
# ==============================================================================

def part2_mc_trials(num_MC, out, csv_rows):
    """Run the trials on 1, 4 and 8 workers, the selector serial inside each worker.

    One worker runs in the main process. The 4- and 8-worker pools start before the clock.
    """
    out(f"\nPart 2: {num_MC} Monte Carlo trials of {Q_PHENO} phenotypes, "
        "the selector single-threaded in each worker")
    out(f"  {'workers':>7}{'time [s]':>11}{'speed-up':>11}{'mean FDP':>11}{'mean TPP':>11}")
    out("  " + "-" * 51)

    serial_seconds = 0.0
    for workers in THREAD_COUNTS:
        if workers == 1:
            start = time.perf_counter()
            per_trial = [run_trial(t) for t in range(num_MC)]
            seconds = time.perf_counter() - start
        else:
            with start_pool(workers) as pool:
                start = time.perf_counter()
                per_trial = list(pool.map(run_trial, range(num_MC)))
                seconds = time.perf_counter() - start
        if workers == THREAD_COUNTS[0]:
            serial_seconds = seconds

        # Sums in trial order, so the means do not depend on the worker count
        pairs = [pair for trial in per_trial for pair in trial]
        mean_fdp = sum(f for f, _ in pairs) / len(pairs)
        mean_tpp = sum(t for _, t in pairs) / len(pairs)
        out(f"  {workers:>7}{seconds:>11.2f}{serial_seconds / seconds:>11.2f}{mean_fdp:>11.4f}{mean_tpp:>11.4f}")
        csv_rows.append(f"2,trial workers,{workers},{seconds:.4f},{serial_seconds / seconds:.4f},,"
                        f"{mean_fdp:.6f},{mean_tpp:.6f}")


# ==============================================================================
# Main
# ==============================================================================

def main():
    """Header, Part 1, Part 2, then the tables to TXT and CSV."""
    os.makedirs(_OUT_DIR, exist_ok=True)
    stem = f"biobank_thread_speedup_n{N_OBS}_p{P_VARS}_q{Q_PHENO}"
    csv_rows = ["part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp"]

    with open(os.path.join(_OUT_DIR, stem + ".txt"), "w") as txt:
        def out(line):
            print(line, flush=True)
            txt.write(line + "\n")

        out("Demo: biobank Screen-TRex thread speed-up")
        out(f"n = {N_OBS}, p = {P_VARS}, q = {Q_PHENO} phenotypes sharing X, s = {S_TRUE}, SNR = {SNR:g}, "
            "K = 20, R_boot = 1000, TLARS, STANDARD L-loop")
        out(f"Thread counts 1, 4 and 8 (OpenMP can run {get_max_threads()} threads here)")
        out("Rule: workers x inner threads <= cores (8 performance cores on the reference machine)")

        part1_one_selection(out, csv_rows)
        part2_mc_trials(num_mc(24), out, csv_rows)

    with open(os.path.join(_OUT_DIR, stem + ".csv"), "w") as fh:
        fh.write("\n".join(csv_rows) + "\n")
    print(f"\n[Info] Results saved to simulation_results/data/{stem}.{{txt,csv}}")


if __name__ == "__main__":
    main()
