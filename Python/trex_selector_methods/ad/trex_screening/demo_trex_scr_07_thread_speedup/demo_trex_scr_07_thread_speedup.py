# ==============================================================================
# demo_trex_scr_07_thread_speedup.py
# ==============================================================================
#
# Screen-TRex selector, demo 07: thread speed-up of TRexScreeningSelector.
#
# Part 1 times one selection serially and with each thread option of the
# selector at 4 and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and 8 worker processes
# (spawn context) with the selector single-threaded inside. The data model is
# the i.i.d. Gaussian design of demo 01 (n = 300, p = 1000).
#
# Mirrors:
#   cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_07_thread_speedup/
#       demo_trex_scr_07_thread_speedup.cpp
#
# Usage: TREX_NUM_MC=24 python demo_trex_scr_07_thread_speedup.py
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _PARENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trex_scr_common import _build_screen_ctrl, _build_screen_data, _build_trex_ctrl  # noqa: E402

_OUT_DIR = os.path.join(_THIS_DIR, "simulation_results", "data")

N, P, SUPPORT_SIZE, SNR, K = 300, 1000, 10, 1.0, 20
BASE_SEED = 24                      # trial mc: data and selector seed BASE_SEED + mc
THREAD_COUNTS = (1, 4, 8)
TIMED_RUNS = 3                      # Part 1: median of this many runs after one warm-up
_ENV_MC = os.environ.get("TREX_NUM_MC", "")
NUM_MC = int(_ENV_MC) if _ENV_MC.isdigit() and int(_ENV_MC) > 0 else 24

DGP_ARGS = {"dgp_kind": "iid", "n": N, "p": P, "support_size": SUPPORT_SIZE, "snr": SNR, "rnd_coef": False}
TREX_ARGS = {"solver": "TLARS", "K": K, "use_memory_mapping": False}
SCREEN_ARGS = {"screening_method": "TREX", "bootstrap": False}
# Thread options of Part 1: name, outer (parallel_rnd_experiments + max_outer_threads), inner (max_inner_threads)
SERIAL_OPTION = ("serial", False, False)
THREAD_OPTIONS = (("max_inner_threads", False, True),
                  ("max_outer_threads", True, False),
                  ("outer + inner", True, True))


# ==============================================================================
# Selector helpers
# ==============================================================================

def make_control(option, threads, seed):
    """Control of Ordinary Screen-TRex (TLARS, STANDARD dummies) with one thread option."""
    _, outer, inner = option
    ctrl = _build_trex_ctrl(TREX_ARGS, _build_screen_ctrl(SCREEN_ARGS))
    ctrl.parallel_rnd_experiments = outer
    ctrl.max_outer_threads = threads if outer else 1
    ctrl.max_inner_threads = threads if inner else 1
    ctrl.seed = seed
    ctrl.verbose = False
    return ctrl


def run_selection(dat, ctrl):
    """Run one selection on a copy of the data (the selector standardizes X in place).

    Returns the selected indices and the wall time of construction and select() in seconds.
    """
    X = np.array(dat["X"], order="F")
    y = np.array(dat["y"])
    start = time.perf_counter()
    selector = tsn.TRexScreeningSelector(X, y, ctrl)
    selector.select()
    seconds = time.perf_counter() - start
    return list(selector.selected_indices), seconds


def trial(mc):
    """One Monte Carlo trial (module level, so spawned workers can run it): FDP and TPP."""
    seed = BASE_SEED + mc
    dat = _build_screen_data({**DGP_ARGS, "trial_seed": seed})
    selected, _ = run_selection(dat, make_control(SERIAL_OPTION, 1, seed))
    support = list(dat["true_support"])
    return metrics.fdp(selected, support), metrics.tpp(selected, support)


def emit(lines, *texts):
    """Print lines to the console and keep them for the TXT file."""
    for text in texts:
        print(text, flush=True)
        lines.append(text)


def start_pool(workers):
    """Spawn pool whose workers have all started and imported the package (before the clock starts)."""
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(workers)
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=barrier.wait)
    list(pool.map(abs, range(workers)))
    return pool


# ==============================================================================
# Part 1: one selection, serial and each thread option at 4 and 8 threads
# ==============================================================================

def median_seconds(dat, ctrl):
    """Median wall time of the timed runs of one control, and the selected set of the last run."""
    runs = [run_selection(dat, ctrl) for _ in range(TIMED_RUNS)]
    return statistics.median(seconds for _, seconds in runs), runs[-1][0]


def part1_one_selection(lines, csv_rows):
    """Time one selection serially and with each thread option at 4 and 8 threads."""
    dat = _build_screen_data({**DGP_ARGS, "trial_seed": BASE_SEED})
    emit(lines, "", f"Part 1: one selection, median of {TIMED_RUNS} runs after one warm-up run",
         f"  {'option':<20}{'threads':>8}{'time [s]':>11}{'speed-up':>11}   selection", "  " + "-" * 68)

    def add_row(option, threads, seconds, speedup, selection):
        emit(lines, f"  {option:<20}{threads:>8}{seconds:>11.3f}{speedup:>11.2f}   {selection}")
        csv_rows.append(f"1,{option},{threads},{seconds:.4f},{speedup:.2f},{selection},,")

    serial_ctrl = make_control(SERIAL_OPTION, 1, BASE_SEED)
    run_selection(dat, serial_ctrl)                 # untimed warm-up run
    serial_seconds, reference = median_seconds(dat, serial_ctrl)
    add_row(SERIAL_OPTION[0], 1, serial_seconds, 1.0, "reference")

    for option in THREAD_OPTIONS:
        for threads in THREAD_COUNTS[1:]:
            seconds, selected = median_seconds(dat, make_control(option, threads, BASE_SEED))
            add_row(option[0], threads, seconds, serial_seconds / seconds,
                    "same selection" if selected == reference else "DIFFERENT selection")


# ==============================================================================
# Part 2: Monte Carlo trials on 1, 4 and 8 workers
# ==============================================================================

def part2_monte_carlo(lines, csv_rows):
    """Run the Monte Carlo trials on 1, 4 and 8 worker processes, the selector single-threaded inside."""
    emit(lines, "", f"Part 2: {NUM_MC} Monte Carlo trials, the selector single-threaded in each worker",
         f"  {'workers':>7}{'time [s]':>11}{'speed-up':>11}{'mean FDP':>11}{'mean TPP':>11}", "  " + "-" * 51)
    time_one_worker = 0.0
    for workers in THREAD_COUNTS:
        pool = start_pool(workers) if workers > 1 else None
        start = time.perf_counter()
        if pool is None:
            results = [trial(mc) for mc in range(NUM_MC)]
        else:
            results = list(pool.map(trial, range(NUM_MC)))
        seconds = time.perf_counter() - start
        if pool is not None:
            pool.shutdown()

        if workers == 1:
            time_one_worker = seconds
        mean_fdp = sum(fdp / NUM_MC for fdp, _ in results)
        mean_tpp = sum(tpp / NUM_MC for _, tpp in results)
        speedup = time_one_worker / seconds
        emit(lines, f"  {workers:>7}{seconds:>11.3f}{speedup:>11.2f}{mean_fdp:>11.4f}{mean_tpp:>11.4f}")
        csv_rows.append(f"2,trial workers,{workers},{seconds:.4f},{speedup:.2f},,{mean_fdp:.6f},{mean_tpp:.6f}")


# ==============================================================================
# Main
# ==============================================================================

def main():
    lines = []
    emit(lines, "=" * 70, "Demo: Screen-TRex thread speed-up", "=" * 70,
         f"Data: i.i.d. Gaussian, n = {N}, p = {P}, {SUPPORT_SIZE} active, SNR = {SNR:g}; "
         f"Ordinary Screen-TRex, TLARS, K = {K}",
         f"Threads: 1, 4, 8 ({os.cpu_count()} processors); workers x inner threads stay within "
         "the cores (8 on the reference machine)")
    csv_rows = ["part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp"]

    part1_one_selection(lines, csv_rows)
    part2_monte_carlo(lines, csv_rows)

    os.makedirs(_OUT_DIR, exist_ok=True)
    stem = os.path.join(_OUT_DIR, f"scr_thread_speedup_n{N}_p{P}")
    with open(stem + ".txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(stem + ".csv", "w") as fh:
        fh.write("\n".join(csv_rows) + "\n")
    print(f"\n[Info] Results saved to: {stem}.{{txt,csv}}")


if __name__ == "__main__":
    main()
