# ==============================================================================
# demo_trex_11_thread_speedup.R
# ==============================================================================
#
# Thread speed-up of the classical T-Rex selector.
# The file mirrors:
# cpp/trex_selector_methods/ad/trex_core/demo_trex_11_thread_speedup/demo_trex_11_thread_speedup.cpp
#
# Demo content:
# ----------------------------------------------------------------
#
#  - Part 1 times one selection with the thread options of trex_control()
#    at 1, 4 and 8 threads.
#  - Part 2 runs Monte Carlo trials on 1, 4 and 8 PSOCK workers, the selector
#    single-threaded inside each worker.
#
# ==============================================================================

library(TRexSelector)
library(parallel)

# ==============================================================================
# Setup
# ==============================================================================

this_dir_ <- tryCatch(
  dirname(normalizePath(sys.frame(1L)$ofile)),
  error = function(e) {
    args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("--file=", args, value = TRUE)
    if (length(file_arg) > 0) dirname(normalizePath(sub("--file=", "", file_arg[1]))) else "."
  }
)
source(file.path(this_dir_, "..", "..", "..", "mc_runtime.R"))  # PSOCK workers (mc_map)
source(file.path(this_dir_, "..", "..", "..", "support_generators.R"))
source(file.path(this_dir_, "..", "trex_sim_utils.R"))           # dgp_gauss_snr, .resolve_num_mc


# ==============================================================================
# Settings
# ==============================================================================

# Scenario of demo 02 at its grid point SNR = 0.5, where the L-loop climbs to about L = 9
N_OBS <- 300L          # observations
P_VARS <- 1000L        # predictors
S_TRUE <- 10L          # true support cardinality
SNR <- 0.5
TFDR <- 0.1
DATA_SEED <- 24L       # Part 1 data
SELECTOR_SEED <- 42L   # Part 1 selector
SEED_OFFSET <- 24L     # Part 2: trial mc (1-based) uses data and selector seed 24 + mc - 1
NUM_MC <- .resolve_num_mc(24L)  # Part 2 trials, full rounds on 4 and 8 workers (TREX_NUM_MC for smoke runs)
TIMED_RUNS <- 3L       # Part 1: median of 3 runs

THREAD_COUNTS <- c(1L, 4L, 8L)

# Part 1 options: outer = parallel_rnd_experiments + max_outer_threads, inner = max_inner_threads
THREAD_OPTIONS <- list(
  list(name = "max_inner_threads", outer = FALSE, inner = TRUE),
  list(name = "max_outer_threads", outer = TRUE, inner = FALSE),
  list(name = "outer + inner", outer = TRUE, inner = TRUE)
)

TRUE_SUPPORT <- make_support_random(S_TRUE, P_VARS, seed = 24L)

OUT_DIR <- file.path(this_dir_, "simulation_results", "data")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)


# ==============================================================================
# Helpers
# ==============================================================================

#' Selector control: K = 20, TLARS and the STANDARD L-loop (the defaults), threads on the chosen fields.
make_control <- function(seed, outer = FALSE, inner = FALSE, threads = 1L) {
  trex_control(K = 20L, solver_type = "TLARS", lloop_strategy = "STANDARD", tFDR = TFDR, seed = seed,
               verbose = FALSE, parallel_rnd_experiments = outer,
               max_outer_threads = if (outer) threads else 1L,
               max_inner_threads = if (inner) threads else 1L)
}

#' One selection: wall time of construction and select(), and the sorted selection.
run_selection <- function(X, y, ctrl) {
  start <- proc.time()[["elapsed"]]
  sel <- trex_selector(X, y, trex_control = ctrl)
  sel$select()
  list(seconds = proc.time()[["elapsed"]] - start, selected = sort(sel$selected_indices))
}

#' Median wall time of TIMED_RUNS selections, and the selection of the last run.
median_seconds <- function(X, y, ctrl) {
  runs <- lapply(seq_len(TIMED_RUNS), function(r) run_selection(X, y, ctrl))
  list(seconds = median(vapply(runs, `[[`, 0.0, "seconds")), selected = runs[[TIMED_RUNS]]$selected)
}

#' One Monte Carlo trial, data and selector seeded with 24 + mc - 1. Returns c(FDP, TPP).
run_trial <- function(mc) {
  seed <- SEED_OFFSET + mc - 1L
  dat <- dgp_gauss_snr(N_OBS, P_VARS, TRUE_SUPPORT, coefs = rep(1.0, S_TRUE), snr = SNR, seed = seed)
  selected <- run_selection(dat$X, dat$y, make_control(seed))$selected
  c(FDP = metric_fdp(selected, TRUE_SUPPORT), TPP = metric_tpp(selected, TRUE_SUPPORT))
}


# ==============================================================================
# Part 1: one selection with the thread options of trex_control()
# ==============================================================================

#' Time one selection serially and with each thread option at 4 and 8 threads.
part1_one_selection <- function(out) {
  dat <- dgp_gauss_snr(N_OBS, P_VARS, TRUE_SUPPORT, coefs = rep(1.0, S_TRUE), snr = SNR, seed = DATA_SEED)

  out(sprintf("\nPart 1: one selection, median of %d runs after one warm-up run\n", TIMED_RUNS))
  out(sprintf("  %-20s%8s%11s%11s   selection\n", "option", "threads", "time [s]", "speed-up"))
  out(paste0("  ", strrep("-", 68L), "\n"))
  table_row <- function(option, threads, seconds, speedup, selection) {
    out(sprintf("  %-20s%8d%11.2f%11.2f   %s\n", option, threads, seconds, speedup, selection))
    data.frame(part = 1L, option = option, threads = threads, time_s = seconds, speedup = speedup,
               selection = selection, mean_fdp = NA_real_, mean_tpp = NA_real_)
  }

  run_selection(dat$X, dat$y, make_control(SELECTOR_SEED))  # untimed warm-up run

  serial <- median_seconds(dat$X, dat$y, make_control(SELECTOR_SEED))
  rows <- list(table_row("serial", THREAD_COUNTS[1L], serial$seconds, 1.0, "reference"))
  for (option in THREAD_OPTIONS) {
    for (threads in THREAD_COUNTS[-1L]) {
      timed <- median_seconds(dat$X, dat$y, make_control(SELECTOR_SEED, option$outer, option$inner, threads))
      rows[[length(rows) + 1L]] <- table_row(
        option$name, threads, timed$seconds, serial$seconds / timed$seconds,
        if (identical(timed$selected, serial$selected)) "same selection" else "DIFFERENT selection"
      )
    }
  }
  do.call(rbind, rows)
}


# ==============================================================================
# Part 2: Monte Carlo trials across workers
# ==============================================================================

#' Run the trials on 1, 4 and 8 PSOCK workers, the selector serial inside each worker.
part2_mc_trials <- function(num_MC, out) {
  out(sprintf("\nPart 2: %d Monte Carlo trials, the selector single-threaded in each worker\n", num_MC))
  out(sprintf("  %7s%11s%11s%11s%11s\n", "workers", "time [s]", "speed-up", "mean FDP", "mean TPP"))
  out(paste0("  ", strrep("-", 51L), "\n"))
  rows <- list()
  serial_seconds <- 0.0
  for (workers in THREAD_COUNTS) {
    # One worker runs in this process, more start their cluster before the clock
    if (workers > 1L) mc_map(seq_len(workers), function(i) Sys.getpid(), workers)
    start <- proc.time()[["elapsed"]]
    res <- do.call(rbind, mc_map(seq_len(num_MC), run_trial, workers))
    seconds <- proc.time()[["elapsed"]] - start
    if (workers == THREAD_COUNTS[1L]) serial_seconds <- seconds
    row <- data.frame(part = 2L, option = "trial workers", threads = workers, time_s = seconds,
                      speedup = serial_seconds / seconds, selection = "",
                      mean_fdp = mean(res[, "FDP"]), mean_tpp = mean(res[, "TPP"]))
    out(sprintf("  %7d%11.2f%11.2f%11.4f%11.4f\n", workers, row$time_s, row$speedup, row$mean_fdp, row$mean_tpp))
    rows[[length(rows) + 1L]] <- row
  }
  mc_stop_cluster()
  do.call(rbind, rows)
}


# ==============================================================================
# Main
# ==============================================================================

stem <- file.path(OUT_DIR, sprintf("demo_trex_11_thread_speedup_n%d_p%d", N_OBS, P_VARS))
txt_con <- file(paste0(stem, ".txt"), open = "w")
out <- .make_dual_out(txt_con)

out("Demo: T-Rex Selector thread speed-up\n")
out(sprintf("n = %d, p = %d, s = %d, SNR = %.1f, tFDR = %.1f, K = 20, TLARS, STANDARD L-loop\n",
            N_OBS, P_VARS, S_TRUE, SNR, TFDR))
out(paste0("True support: ", paste(TRUE_SUPPORT, collapse = " "), "\n"))
out(sprintf("Thread counts 1, 4 and 8 (OpenMP can run %d threads here)\n", trex_get_max_threads()))
out("Rule: workers x inner threads <= cores (8 performance cores on the reference machine)\n")

results <- rbind(part1_one_selection(out), part2_mc_trials(NUM_MC, out))
close(txt_con)

# Empty fields where a column does not apply, as in the C++ and Python CSV
results$time_s <- sprintf("%.4f", results$time_s)
results$speedup <- sprintf("%.4f", results$speedup)
results$mean_fdp <- ifelse(is.na(results$mean_fdp), "", sprintf("%.6f", results$mean_fdp))
results$mean_tpp <- ifelse(is.na(results$mean_tpp), "", sprintf("%.6f", results$mean_tpp))
write.csv(results, paste0(stem, ".csv"), row.names = FALSE, quote = FALSE)
cat(sprintf("\n[Info] Results saved to: %s.{txt,csv}\n", stem))
