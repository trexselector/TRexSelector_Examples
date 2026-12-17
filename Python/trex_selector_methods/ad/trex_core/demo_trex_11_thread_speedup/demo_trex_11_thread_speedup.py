# ==============================================================================
# demo_trex_11_thread_speedup.py
# ==============================================================================
#
# Thread speed-up of the classical T-Rex selector.
# Mirrors:
# cpp/trex_selector_methods/ad/trex_core/demo_trex_11_thread_speedup/demo_trex_11_thread_speedup.cpp
#
# Demo content:
#  - Part 1 times one selection with the thread options of TRexControl at
#    1, 4 and 8 threads.
#  - Part 2 runs Monte Carlo trials on 1, 4 and 8 worker processes (spawn),
#    the selector single-threaded inside each worker.
#
# ==============================================================================

import multiprocessing
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import trexselector as tsn
from trexselector import metrics
from trexselector.utils import get_max_threads

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dgp_gauss_snr import dgp_gauss_snr  # noqa: E402
from support_generators import make_support_random  # noqa: E402

# ==============================================================================
# Settings
# ==============================================================================

# Scenario of demo 02 at its grid point SNR = 0.5, where the L-loop climbs to about L = 9
N_OBS = 300           # observations
P_VARS = 1000         # predictors
S_TRUE = 10           # true support cardinality
SNR = 0.5
TFDR = 0.1
DATA_SEED = 24        # Part 1 data
SELECTOR_SEED = 42    # Part 1 selector
SEED_OFFSET = 24      # Part 2: trial mc uses data and selector seed 24 + mc
TIMED_RUNS = 3        # Part 1: median of 3 runs

# Part 2 trials, full rounds on 4 and 8 workers (TREX_NUM_MC for smoke runs)
_env_mc = os.environ.get("TREX_NUM_MC", "")
NUM_MC = int(_env_mc) if _env_mc.isdigit() and int(_env_mc) > 0 else 24

THREAD_COUNTS = (1, 4, 8)

# Part 1 options: (name, outer = parallel_rnd_experiments + max_outer_threads, inner = max_inner_threads)
THREAD_OPTIONS = (
    ("max_inner_threads", False, True),
    ("max_outer_threads", True, False),
    ("outer + inner", True, True),
)

_OUT_DIR = os.path.join(_THIS_DIR, "simulation_results", "data")


# ==============================================================================
# Helpers
# ==============================================================================

def make_control(seed, outer=False, inner=False, threads=1):
    """Selector control: K = 20, TLARS and the STANDARD L-loop (the defaults), threads on the chosen fields."""
    ctrl = tsn.TRexControl()
    ctrl.K = 20
    ctrl.solver_type = tsn.TSolverType.TLARS
    ctrl.lloop_strategy = tsn.LLoopStrategy.STANDARD
    ctrl.tFDR = TFDR
    ctrl.seed = seed
    ctrl.verbose = False
    ctrl.parallel_rnd_experiments = outer
    if outer:
        ctrl.max_outer_threads = threads
    if inner:
        ctrl.max_inner_threads = threads
    return ctrl


def run_selection(X, y, ctrl):
    """One selection on a copy of the data (the selector standardizes X in place).

    Returns the wall time of construction and select(), the copy excluded, and the sorted selection.
    """
    X_run, y_run = np.array(X, order="F"), y.copy()
    start = time.perf_counter()
    selector = tsn.TRexSelector(X_run, y_run, ctrl)
    selector.select()
    seconds = time.perf_counter() - start
    return seconds, sorted(int(i) for i in selector.selected_indices)


def median_seconds(X, y, ctrl):
    """Median wall time of TIMED_RUNS selections, and the selection of the last run."""
    runs = [run_selection(X, y, ctrl) for _ in range(TIMED_RUNS)]
    return statistics.median(r[0] for r in runs), runs[-1][1]


def run_trial(mc, support):
    """One Monte Carlo trial, data and selector seeded with 24 + mc. Returns (FDP, TPP)."""
    seed = SEED_OFFSET + mc
    dat = dgp_gauss_snr(N_OBS, P_VARS, support, coefs=np.ones(S_TRUE), snr=SNR, seed=seed)
    _, selected = run_selection(dat["X"], dat["y"], make_control(seed))
    return metrics.fdp(selected, support), metrics.tpp(selected, support)


def _worker_pid(_):
    """Pid of a started worker, which imported the package at spawn. The sleep spreads the tasks over the workers."""
    time.sleep(0.1)
    return os.getpid()


def start_pool(workers):
    """Spawn a pool and wait until every worker has started, so the start-up stays off the clock."""
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
    pids = set()
    while len(pids) < workers:
        pids.update(pool.map(_worker_pid, range(workers)))
    return pool


# ==============================================================================
# Part 1: one selection with the thread options of TRexControl
# ==============================================================================

def part1_one_selection(support, out):
    """Time one selection serially and with each thread option at 4 and 8 threads."""
    dat = dgp_gauss_snr(N_OBS, P_VARS, support, coefs=np.ones(S_TRUE), snr=SNR, seed=DATA_SEED)
    X, y = dat["X"], dat["y"]

    out(f"\nPart 1: one selection, median of {TIMED_RUNS} runs after one warm-up run")
    out(f"  {'option':<20}{'threads':>8}{'time [s]':>11}{'speed-up':>11}   selection")
    out("  " + "-" * 68)
    rows = []

    def add_row(option, threads, seconds, speedup, selection):
        out(f"  {option:<20}{threads:>8}{seconds:>11.2f}{speedup:>11.2f}   {selection}")
        rows.append(dict(part=1, option=option, threads=threads, seconds=seconds, speedup=speedup,
                         selection=selection))

    run_selection(X, y, make_control(SELECTOR_SEED))  # untimed warm-up run

    serial_seconds, reference = median_seconds(X, y, make_control(SELECTOR_SEED))
    add_row("serial", THREAD_COUNTS[0], serial_seconds, 1.0, "reference")
    for name, outer, inner in THREAD_OPTIONS:
        for threads in THREAD_COUNTS[1:]:
            seconds, selected = median_seconds(X, y, make_control(SELECTOR_SEED, outer, inner, threads))
            add_row(name, threads, seconds, serial_seconds / seconds,
                    "same selection" if selected == reference else "DIFFERENT selection")
    return rows


# ==============================================================================
# Part 2: Monte Carlo trials across workers
# ==============================================================================

def part2_mc_trials(num_MC, support, out):
    """Run the trials on 1, 4 and 8 worker processes, the selector serial inside each worker."""
    trials = range(num_MC)
    supports = [[int(i) for i in support]] * num_MC

    out(f"\nPart 2: {num_MC} Monte Carlo trials, the selector single-threaded in each worker")
    out(f"  {'workers':>7}{'time [s]':>11}{'speed-up':>11}{'mean FDP':>11}{'mean TPP':>11}")
    out("  " + "-" * 51)
    rows = []
    serial_seconds = 0.0
    for workers in THREAD_COUNTS:
        if workers == 1:
            start = time.perf_counter()
            results = list(map(run_trial, trials, supports))   # one worker: in this process
            seconds = time.perf_counter() - start
        else:
            with start_pool(workers) as pool:                  # started before the clock
                start = time.perf_counter()
                results = list(pool.map(run_trial, trials, supports))
                seconds = time.perf_counter() - start
        if workers == THREAD_COUNTS[0]:
            serial_seconds = seconds
        r = dict(part=2, option="trial workers", threads=workers, seconds=seconds,
                 speedup=serial_seconds / seconds, selection="",
                 mean_fdp=float(np.mean([res[0] for res in results])),
                 mean_tpp=float(np.mean([res[1] for res in results])))
        rows.append(r)
        out(f"  {r['threads']:>7}{r['seconds']:>11.2f}{r['speedup']:>11.2f}"
            f"{r['mean_fdp']:>11.4f}{r['mean_tpp']:>11.4f}")
    return rows


# ==============================================================================
# Output: CSV of both tables
# ==============================================================================

def save_csv(path, rows):
    """Write the rows of both parts as a CSV (empty fields where a column does not apply)."""
    with open(path, "w") as f:
        f.write("part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp\n")
        for r in rows:
            means = f"{r['mean_fdp']:.6f},{r['mean_tpp']:.6f}" if r["part"] == 2 else ","
            f.write(f"{r['part']},{r['option']},{r['threads']},{r['seconds']:.4f},{r['speedup']:.4f},"
                    f"{r['selection']},{means}\n")


# ==============================================================================
# Main
# ==============================================================================

def main():
    os.makedirs(_OUT_DIR, exist_ok=True)
    stem = os.path.join(_OUT_DIR, f"demo_trex_11_thread_speedup_n{N_OBS}_p{P_VARS}")
    support = make_support_random(S_TRUE, P_VARS, seed=24)

    with open(stem + ".txt", "w") as txt:
        def out(line):
            print(line, flush=True)
            txt.write(line + "\n")

        out("Demo: T-Rex Selector thread speed-up")
        out(f"n = {N_OBS}, p = {P_VARS}, s = {S_TRUE}, SNR = {SNR}, tFDR = {TFDR}, K = 20, TLARS, STANDARD L-loop")
        out("True support: " + " ".join(str(int(i)) for i in support))
        out(f"Thread counts 1, 4 and 8 (OpenMP can run {get_max_threads()} threads here)")
        out("Rule: workers x inner threads <= cores (8 performance cores on the reference machine)")

        rows = part1_one_selection(support, out)
        rows += part2_mc_trials(NUM_MC, support, out)

    save_csv(stem + ".csv", rows)
    print(f"\n[Info] Results saved to: {stem}.{{txt,csv}}")


if __name__ == "__main__":
    main()
