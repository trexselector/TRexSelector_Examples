# ==============================================================================
# demo_trex_da_09_thread_speedup.py
# ==============================================================================
#
# Thread speed-up of the DA-TRex+BT selector (TRexDASelector, binary tree).
# Mirrors:
# cpp/trex_selector_methods/ad/trex_da/demo_trex_da_09_thread_speedup/demo_trex_da_09_thread_speedup.cpp
#
# Demo content:
#  - Part 1 times one selection with the thread options of TRexDAControl at
#    1, 4 and 8 threads.
#  - Part 2 runs Monte Carlo trials on 1, 4 and 8 worker processes (spawn),
#    the selector single-threaded inside each worker.
#  - The data follow demo 02: AR(1) blocks plus white-noise columns.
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
from trexselector.ml_methods.clustering import LinkageMethod
from trexselector.utils import get_max_threads

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dgp_generators import dgp_ar1_block_white_snr  # noqa: E402

# ==============================================================================
# Settings
# ==============================================================================

# Scenario of demo 02 at its base point: M = 5 AR(1) blocks of Q = 5 columns plus 975 white-noise columns
N_OBS = 300           # observations
N_BLOCKS = 5          # AR(1) blocks, one active variable each
P_AR = 25             # AR(1) columns (N_BLOCKS x 5)
P_WHITE = 975         # white-noise columns
AMPLITUDE = 1.0
RHO = 0.7
SNR = 2.0
TFDR = 0.1
NUM_RND_EXPERIMENTS = 20   # K
BASE_SEED = 2026      # trial mc uses data and selector seed 2026 + mc, Part 1 trial 0
TIMED_RUNS = 3        # Part 1: median of 3 runs

# One active variable per AR(1) block, at its first column (support policy OnePerBlock of demo 02)
SUPPORT = [b * (P_AR // N_BLOCKS) for b in range(N_BLOCKS)]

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
    """Selector control: BT with average linkage, K = 20, the STANDARD L-loop and the TLARS row of the suite
    (stagnation stop off), threads on the chosen fields."""
    ctrl = tsn.TRexDAControl()
    ctrl.da_method = tsn.DAMethod.BT
    ctrl.hc_linkage = LinkageMethod.AVERAGE
    ctrl.K = NUM_RND_EXPERIMENTS
    ctrl.max_dummy_multiplier = 10
    ctrl.use_max_T_stop = True
    ctrl.dummy_distribution = tsn.DummyDistribution.normal()
    ctrl.lloop_strategy = tsn.LLoopStrategy.STANDARD
    ctrl.tloop_stagnation_stop = False
    ctrl.tloop_max_stagnant_steps = 7
    ctrl.use_memory_mapping = False
    ctrl.solver_type = tsn.TSolverType.TLARS
    ctrl.solver_params.rho_afs = 0.0
    ctrl.solver_params.exch_tie_alpha = 0.0
    ctrl.tFDR = TFDR
    ctrl.seed = seed
    ctrl.verbose = False
    ctrl.parallel_rnd_experiments = outer
    if outer:
        ctrl.max_outer_threads = threads
    if inner:
        ctrl.max_inner_threads = threads
    return ctrl


def make_data(seed):
    """Data of one seed: demo 02's AR(1) blocks plus white noise, one active variable per block."""
    return dgp_ar1_block_white_snr(N_OBS, P_AR + P_WHITE, SUPPORT, amplitude=AMPLITUDE, p_ar=P_AR,
                                   p_white=P_WHITE, n_blocks=N_BLOCKS, rho=RHO, snr=SNR, seed=seed)


def run_selection(X, y, ctrl):
    """One selection on a copy of the data (the selector standardizes X in place).

    Returns the wall time of construction and select(), the copy excluded, and the sorted selection.
    """
    X_run, y_run = np.array(X, order="F"), y.copy()
    start = time.perf_counter()
    selector = tsn.TRexDASelector(X_run, y_run, ctrl)
    selector.select()
    seconds = time.perf_counter() - start
    return seconds, sorted(int(i) for i in selector.selected_indices)


def median_seconds(X, y, ctrl):
    """Median wall time of TIMED_RUNS selections, and the selection of the last run."""
    runs = [run_selection(X, y, ctrl) for _ in range(TIMED_RUNS)]
    return statistics.median(r[0] for r in runs), runs[-1][1]


def run_trial(mc):
    """One Monte Carlo trial, data and selector seeded with 2026 + mc. Returns (FDP, TPP)."""
    seed = BASE_SEED + mc
    dat = make_data(seed)
    _, selected = run_selection(dat["X"], dat["y"], make_control(seed))
    true_support = [int(i) for i in dat["true_support"]]
    return metrics.fdp(selected, true_support), metrics.tpp(selected, true_support)


def _worker_pid(_):
    """Pid of a started worker (the worker imported the package at spawn)."""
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
# Part 1: one selection with the thread options of TRexDAControl
# ==============================================================================

def part1_one_selection(out):
    """Time one selection serially and with each thread option at 4 and 8 threads."""
    dat = make_data(BASE_SEED)
    X, y = dat["X"], dat["y"]

    out(f"\nPart 1: one selection, median of {TIMED_RUNS} runs after one warm-up run")
    out(f"  {'option':<20}{'threads':>8}{'time [s]':>11}{'speed-up':>11}   selection")
    out("  " + "-" * 68)
    rows = []

    def add_row(option, threads, seconds, speedup, selection):
        out(f"  {option:<20}{threads:>8}{seconds:>11.2f}{speedup:>11.2f}   {selection}")
        rows.append(dict(part=1, option=option, threads=threads, seconds=seconds, speedup=speedup,
                         selection=selection))

    run_selection(X, y, make_control(BASE_SEED))  # untimed warm-up run

    serial_seconds, reference = median_seconds(X, y, make_control(BASE_SEED))
    add_row("serial", THREAD_COUNTS[0], serial_seconds, 1.0, "reference")
    for name, outer, inner in THREAD_OPTIONS:
        for threads in THREAD_COUNTS[1:]:
            seconds, selected = median_seconds(X, y, make_control(BASE_SEED, outer, inner, threads))
            add_row(name, threads, seconds, serial_seconds / seconds,
                    "same selection" if selected == reference else "DIFFERENT selection")
    return rows


# ==============================================================================
# Part 2: Monte Carlo trials across workers
# ==============================================================================

def part2_mc_trials(num_MC, out):
    """Run the trials on 1, 4 and 8 worker processes, the selector serial inside each worker."""
    trials = range(num_MC)

    out(f"\nPart 2: {num_MC} Monte Carlo trials, the selector single-threaded in each worker")
    out(f"  {'workers':>7}{'time [s]':>11}{'speed-up':>11}{'mean FDP':>11}{'mean TPP':>11}")
    out("  " + "-" * 51)
    rows = []
    serial_seconds = 0.0
    for workers in THREAD_COUNTS:
        if workers == 1:
            start = time.perf_counter()
            results = list(map(run_trial, trials))         # one worker: in this process
            seconds = time.perf_counter() - start
        else:
            with start_pool(workers) as pool:              # started before the clock
                start = time.perf_counter()
                results = list(pool.map(run_trial, trials))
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
    stem = os.path.join(_OUT_DIR, f"da_trex_thread_speedup_n{N_OBS}_p{P_AR + P_WHITE}")

    with open(stem + ".txt", "w") as txt:
        def out(line):
            print(line, flush=True)
            txt.write(line + "\n")

        out("Demo: DA-TRex+BT thread speed-up")
        out(f"n = {N_OBS}, p = {P_AR + P_WHITE} ({N_BLOCKS} AR(1) blocks, {P_AR} columns, rho = {RHO:g}, "
            f"plus {P_WHITE} white-noise columns), s = {N_BLOCKS}, SNR = {SNR:g}")
        out(f"tFDR = {TFDR:g}, K = {NUM_RND_EXPERIMENTS}, TLARS, STANDARD L-loop, BT with average linkage")
        out(f"Thread counts 1, 4 and 8 (OpenMP can run {get_max_threads()} threads here)")
        out("Rule: workers x inner threads <= cores (8 performance cores on the reference machine)")

        rows = part1_one_selection(out)
        rows += part2_mc_trials(NUM_MC, out)

    save_csv(stem + ".csv", rows)
    print(f"\n[Info] Results saved to: {stem}.{{txt,csv}}")


if __name__ == "__main__":
    main()
