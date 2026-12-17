# ==============================================================================
# demo_trex_gvs_09_thread_speedup.py
# ==============================================================================
#
# Thread speed-up of T-Rex+GVS: one selection on 1, 4 and 8 threads, and Monte
# Carlo trials on 1, 4 and 8 workers. Mirrors
# cpp/trex_selector_methods/ad/trex_gvs/demo_trex_gvs_09_thread_speedup.
#
# Data: the Hastie DGP of demo 01 at its grid point SNR = 2, rho = 0.99 (n = 200,
#   p = 500, three active blocks of 50 variables).
# Selector: TENET with lambda2 rule CV_1SE_CCD, K = 20, tFDR = 0.1,
#   corr_max = 0.98, single linkage.
# Part 1 times one selection serially and with max_inner_threads,
#   max_outer_threads (parallel_rnd_experiments) and both at 4 and 8 threads:
#   one warm-up, then the median of 3 runs.
# Part 2 runs TREX_NUM_MC trials (default 24) on 1, 4 and 8 spawned worker
#   processes with a single-threaded selector. Each pool starts before the clock.
# Workers times inner threads stay within the cores. Indices are 0-based.
# ==============================================================================

import math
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

from gvs_sim_common import fmt_num, make_gvs_trex_control, num_mc  # noqa: E402
from trex_gvs_dgps import dgp_hastie_snr  # noqa: E402

OUT_DIR = os.path.join(_THIS_DIR, "simulation_results", "data")

# Scenario and selector settings (demo 01 values, as in the cpp demo)
CFG = dict(n=200, p=500, snr=2.0, rho=0.99, K=20, tFDR=0.1, corr_max=0.98,
           base_seed=2026, timed_runs=3, num_MC=num_mc(24))
THREAD_COUNTS = (1, 4, 8)
# Thread options of Part 1: (name, parallel_rnd_experiments + max_outer_threads, max_inner_threads)
THREAD_OPTIONS = (("max_inner_threads", False, True),
                  ("max_outer_threads", True, False),
                  ("outer + inner", True, True))


# ==============================================================================
# Selector helpers
# ==============================================================================

def make_data(seed):
    """Hastie data of the demo for one seed (rho -> sd_x as in demo 01), X in Fortran order."""
    sd_x = math.sqrt((1.0 - CFG["rho"]) / CFG["rho"])
    dat = dgp_hastie_snr(n=CFG["n"], p=CFG["p"], snr=CFG["snr"], sd_x=sd_x, seed=seed)
    dat["X"] = np.asfortranarray(dat["X"], dtype=np.float64)
    dat["y"] = np.asfortranarray(dat["y"], dtype=np.float64)
    return dat


def make_control(seed, outer=False, inner=False, threads=1):
    """GVS control of the suite (TENET, CV_1SE_CCD), seed = cv_seed = seed, threads on the chosen fields."""
    ctrl = make_gvs_trex_control(CFG["K"], tsn.TRexGVSControl())
    ctrl.gvs_type = tsn.GVSType.EN
    ctrl.lambda2_method = tsn.GVSLambda2Method.CV_1SE_CCD
    ctrl.corr_max = CFG["corr_max"]
    ctrl.hc_linkage = LinkageMethod.SINGLE
    ctrl.solver_type = tsn.TSolverType.TENET
    ctrl.tFDR = CFG["tFDR"]
    ctrl.seed = seed
    ctrl.cv_seed = seed
    ctrl.verbose = False
    ctrl.parallel_rnd_experiments = outer
    if outer:
        ctrl.max_outer_threads = threads
    if inner:
        ctrl.max_inner_threads = threads
    return ctrl


def run_selection(dat, ctrl):
    """One selection timed from construction to the end of select(): (seconds, sorted selection)."""
    start = time.perf_counter()
    selector = tsn.TRexGVSSelector(dat["X"], dat["y"], ctrl)
    selector.select()
    seconds = time.perf_counter() - start
    out = (seconds, sorted(selector.selected_indices))
    del selector
    return out


def median_seconds(dat, ctrl):
    """Median wall time of the timed runs and the selected set of every run."""
    runs = [run_selection(dat, ctrl) for _ in range(CFG["timed_runs"])]
    return statistics.median(r[0] for r in runs), [r[1] for r in runs]


def trial(mc):
    """One Monte Carlo trial (module level, so spawned workers can run it): FDP and TPP."""
    seed = CFG["base_seed"] + mc
    dat = make_data(seed)
    _, selected = run_selection(dat, make_control(seed))
    support = np.flatnonzero(dat["beta"]).tolist()
    return metrics.fdp(selected, support), metrics.tpp(selected, support)


def _wait_for_all(barrier):
    """Pool initializer: returns once every worker has started and imported the package."""
    barrier.wait()


def _pid(_):
    return os.getpid()


def start_pool(workers):
    """Spawn-context pool whose workers all run before the clock starts."""
    ctx = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                               initializer=_wait_for_all, initargs=(ctx.Barrier(workers),))
    list(pool.map(_pid, range(workers)))
    return pool


# ==============================================================================
# Part 1: one selection on 1, 4 and 8 threads
# ==============================================================================

def part_1_one_selection():
    """Time one selection serially (the reference) and with each thread option at 4 and 8 threads."""
    dat = make_data(CFG["base_seed"])
    base_seed = CFG["base_seed"]
    run_selection(dat, make_control(base_seed))  # untimed warm-up run
    serial_seconds, selections = median_seconds(dat, make_control(base_seed))
    reference = selections[0]
    rows = [dict(option="serial", threads=THREAD_COUNTS[0], seconds=serial_seconds, speedup=1.0,
                 selection="reference")]
    for name, outer, inner in THREAD_OPTIONS:
        for threads in THREAD_COUNTS[1:]:
            seconds, selections = median_seconds(dat, make_control(base_seed, outer, inner, threads))
            same = all(s == reference for s in selections)
            rows.append(dict(option=name, threads=threads, seconds=seconds, speedup=serial_seconds / seconds,
                             selection="same selection" if same else "DIFFERENT selection"))
    return rows


# ==============================================================================
# Part 2: Monte Carlo trials on 1, 4 and 8 workers
# ==============================================================================

def part_2_trials():
    """Run the trials on each worker count, the selector single-threaded in each worker."""
    num_trials = CFG["num_MC"]
    rows = []
    seconds_1 = 0.0
    for workers in THREAD_COUNTS:
        pool = start_pool(workers) if workers > 1 else None
        start = time.perf_counter()
        if pool is None:
            results = [trial(mc) for mc in range(num_trials)]
        else:
            results = list(pool.map(trial, range(num_trials)))
        seconds = time.perf_counter() - start
        if pool is not None:
            pool.shutdown()

        if workers == THREAD_COUNTS[0]:
            seconds_1 = seconds
        rows.append(dict(workers=workers, seconds=seconds, speedup=seconds_1 / seconds,
                         mean_fdp=float(np.mean([r[0] for r in results])),
                         mean_tpp=float(np.mean([r[1] for r in results]))))
    return rows


# ==============================================================================
# Tables and files
# ==============================================================================

def render_part_1(rows):
    """Part 1 table as text."""
    lines = [f"Part 1: one selection, median of {CFG['timed_runs']} runs after one warm-up run",
             f"  {'option':<20}{'threads':>8}{'time [s]':>11}{'speed-up':>11}   selection", "  " + "-" * 68]
    for r in rows:
        lines.append(f"  {r['option']:<20}{r['threads']:>8}{r['seconds']:>11.2f}{r['speedup']:>11.2f}"
                     f"   {r['selection']}")
    return "\n".join(lines) + "\n"


def render_part_2(rows):
    """Part 2 table as text."""
    lines = [f"Part 2: {CFG['num_MC']} Monte Carlo trials, the selector single-threaded in each worker",
             f"  {'workers':>7}{'time [s]':>11}{'speed-up':>11}{'mean FDP':>11}{'mean TPP':>11}", "  " + "-" * 51]
    for r in rows:
        lines.append(f"  {r['workers']:>7}{r['seconds']:>11.2f}{r['speedup']:>11.2f}"
                     f"{r['mean_fdp']:>11.4f}{r['mean_tpp']:>11.4f}")
    return "\n".join(lines) + "\n"


def save_results(header, part_1, part_2, rows_1, rows_2):
    """Write both tables to one TXT file and all rows to one CSV file in OUT_DIR."""
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.join(OUT_DIR, "gvs_thread_speedup")
    with open(stem + ".txt", "w") as fh:
        fh.write(header + "\n" + part_1 + "\n" + part_2)
    csv = ["part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp"]
    for r in rows_1:
        csv.append(f"1,{r['option']},{r['threads']},{r['seconds']:.4f},{r['speedup']:.4f},{r['selection']},,")
    for r in rows_2:
        csv.append(f"2,trial workers,{r['workers']},{r['seconds']:.4f},{r['speedup']:.4f},,"
                   f"{r['mean_fdp']:.6f},{r['mean_tpp']:.6f}")
    with open(stem + ".csv", "w") as fh:
        fh.write("\n".join(csv) + "\n")
    print(f"[Info] Results saved to: {stem}.{{txt,csv}}")


# ==============================================================================
# Main
# ==============================================================================

def main():
    header = ("Demo: T-Rex+GVS thread speed-up\n"
              f"Hastie DGP n = {CFG['n']}, p = {CFG['p']}, s = 150, SNR = {fmt_num(CFG['snr'])},"
              f" rho = {fmt_num(CFG['rho'])}, tFDR = {fmt_num(CFG['tFDR'])}, K = {CFG['K']},"
              f" TENET + CV_1SE_CCD, corr_max = {fmt_num(CFG['corr_max'])}\n"
              f"Thread counts 1, 4 and 8 (OpenMP can run {get_max_threads()} threads here)\n"
              "Rule: workers x inner threads <= cores (8 performance cores on the reference machine)\n")
    print(header, flush=True)

    rows_1 = part_1_one_selection()
    part_1 = render_part_1(rows_1)
    print(part_1, flush=True)

    rows_2 = part_2_trials()
    part_2 = render_part_2(rows_2)
    print(part_2, flush=True)

    save_results(header, part_1, part_2, rows_1, rows_2)


if __name__ == "__main__":
    main()
