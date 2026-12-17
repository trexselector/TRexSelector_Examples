# ==============================================================================
# demo_trex_spca_03_thread_speedup.R
# ==============================================================================
#
# Thread speed-up of the T-Rex sparse PCA selector. R counterpart of
# cpp demo_trex_spca_03_thread_speedup.cpp.
#
# Part 1 times one selection with the thread options of trex_spca_control() at
# 1, 4 and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and 8 PSOCK workers
# (mc_map() of mc_runtime.R) with the selector single-threaded inside each worker.
#
# Usage: Rscript demo_trex_spca_03_thread_speedup.R
#   Env: TREX_NUM_MC - trial count of Part 2 (default 24)
#
# Support indices are 1-based (R convention).
# ==============================================================================

library(TRexSelector)

this_dir_ <- tryCatch(
  dirname(normalizePath(sys.frame(1)$ofile)),
  error = function(e) {
    args <- commandArgs(trailingOnly = FALSE)
    flag <- grep("^--file=", args, value = TRUE)
    if (length(flag) > 0L)
      dirname(normalizePath(sub("^--file=", "", flag[1L]))) else "."
  }
)

source(file.path(this_dir_, "..", "..", "..", "mc_runtime.R"))
source(file.path(this_dir_, "..", "trex_spca_sim_utils.R"))


# ==============================================================================
# Settings
# ==============================================================================

# Scenario of demo 01 at its grid point SNR = 0 dB: three factors, three components
N_OBS <- 50L          # observations
P_VARS <- 100L        # variables
P1_ACTIVE <- 5L       # non-zero loadings per factor
NUM_FACTORS <- 3L     # factors of the data, components of the selector
POOL_SIZE <- 30L      # shared pool of the factor supports
SNR_DB <- 0.0
TFDR <- 0.1
SEED_OFFSET <- 42L    # trial mc: data and selector seed 42 + 1000 mc
SEED_BAND <- 1000L    # Part 1 uses the seed of trial 0
NUM_MC <- 24L         # Part 2 trials, full rounds on 4 and 8 workers
TIMED_RUNS <- 3L      # Part 1: median of 3 runs

THREAD_COUNTS <- c(1L, 4L, 8L)

# name, outer (parallel_rnd_experiments + max_outer_threads), inner (max_inner_threads)
THREAD_OPTIONS <- list(
  list(name = "max_inner_threads", outer = FALSE, inner = TRUE),
  list(name = "max_outer_threads", outer = TRUE, inner = FALSE),
  list(name = "outer + inner", outer = TRUE, inner = TRUE)
)


# ==============================================================================
# Thread options and helpers
# ==============================================================================

#' Seed of trial mc (data and selector).
trial_seed <- function(mc) SEED_OFFSET + SEED_BAND * mc

#' Elapsed wall time of this R process in seconds.
now_s <- function() proc.time()[["elapsed"]]

#' Centered data of one seed from the sparse factor model of the suite.
make_data <- function(seed) {
  dat <- generate_sparse_factor_model(n = N_OBS, p = P_VARS, p1 = P1_ACTIVE, M = NUM_FACTORS,
                                      target_snr = SNR_DB, overlap_pool_size = POOL_SIZE, seed = seed)
  dat$X <- center_columns(dat$X)
  dat
}

#' Selector control of the demo: the defaults of trex_spca_control() (TENET_AUG, lambda2 by
#' CV_1SE_CCD over 1,000 values, K = 20, ACTIVE_SET), with `threads` threads on the chosen fields.
make_control <- function(seed, outer = FALSE, inner = FALSE, threads = 1L) {
  trex_spca_control(tFDR = TFDR, M = NUM_FACTORS, seed = seed,
                    parallel_rnd_experiments = outer,
                    max_outer_threads = if (outer) threads else 1L,
                    max_inner_threads = if (inner) threads else 1L)
}

#' One selection on a copy of X (the selector centers X in place).
#'
#' @return list(sel, seconds): the selector and the wall time of construction and select(),
#'   the copy excluded.
run_selection <- function(X, ctrl) {
  X_run <- X + 0
  start <- now_s()
  sel <- trex_spca_selector(X_run, ctrl)
  sel$select()
  list(sel = sel, seconds = now_s() - start)
}

#' Active set of each component, sorted.
active_sets <- function(sel) lapply(sel$active_sets, function(a) sort(as.integer(a)))

#' Median wall time of TIMED_RUNS selections and the active sets of the last run.
median_seconds <- function(X, ctrl) {
  times <- numeric(TIMED_RUNS)
  for (r in seq_len(TIMED_RUNS)) {
    run <- run_selection(X, ctrl)
    times[r] <- run$seconds
  }
  list(seconds = stats::median(times), selected = active_sets(run$sel))
}


# ==============================================================================
# Part 1: one selection with the thread options of trex_spca_control()
# ==============================================================================

#' Time one selection serially and with each thread option at 4 and 8 threads.
#'
#' @param out Dual output (console and TXT file).
#' @return Data frame of the table rows.
part1_one_selection <- function(out) {
  seed <- trial_seed(0L)
  dat <- make_data(seed)

  run_selection(dat$X, make_control(seed))  # untimed warm-up run

  serial <- median_seconds(dat$X, make_control(seed))
  rows <- list(data.frame(part = 1L, option = "serial", threads = THREAD_COUNTS[1L],
                          seconds = serial$seconds, speedup = 1.0, selection = "reference"))
  for (opt in THREAD_OPTIONS) {
    for (threads in THREAD_COUNTS[-1L]) {
      timed <- median_seconds(dat$X, make_control(seed, opt$outer, opt$inner, threads))
      same <- identical(timed$selected, serial$selected)
      rows[[length(rows) + 1L]] <- data.frame(
        part = 1L, option = opt$name, threads = threads, seconds = timed$seconds,
        speedup = serial$seconds / timed$seconds,
        selection = if (same) "same selection" else "DIFFERENT selection"
      )
    }
  }
  rows <- do.call(rbind, rows)

  lines <- c(sprintf("\nPart 1: one selection, median of %d runs after one warm-up run", TIMED_RUNS),
             sprintf("  %-20s%8s%11s%11s   selection", "option", "threads", "time [s]", "speed-up"),
             paste0("  ", strrep("-", 68L)),
             sprintf("  %-20s%8d%11.2f%11.2f   %s", rows$option, rows$threads, rows$seconds, rows$speedup,
                     rows$selection))
  out(paste0(paste(lines, collapse = "\n"), "\n"))
  rows
}


# ==============================================================================
# Part 2: Monte Carlo trials across workers
# ==============================================================================

#' One trial: support FDP and TPP of the first component, PEV of all components (suite evaluator).
one_trial <- function(mc) {
  seed <- trial_seed(mc)
  dat <- make_data(seed)
  sel <- run_selection(dat$X, make_control(seed))$sel
  m <- evaluate_spca(dat$X, sel$V, sel$Z, dat$V)
  c(fdp = m$fdr, tpp = m$tpr, pev = m$pev)
}

#' Keep a worker busy for a moment, so every worker of the cluster starts.
warm_up <- function(i) {
  Sys.sleep(0.2)
  Sys.getpid()
}

#' Run the trials on 1, 4 and 8 PSOCK workers, the selector serial inside each worker.
#'
#' One worker runs the trials in this process (mc_map()). The clusters of 4 and 8 workers start
#' before the clock.
#'
#' @param num_mc Number of trials.
#' @param out    Dual output (console and TXT file).
#' @return Data frame of the table rows.
part2_mc_trials <- function(num_mc, out) {
  rows <- list()
  serial_seconds <- 0.0
  for (workers in THREAD_COUNTS) {
    if (workers > 1L) mc_map(seq_len(workers), warm_up, workers)
    start <- now_s()
    res <- do.call(rbind, mc_map(seq_len(num_mc) - 1L, one_trial, workers))
    seconds <- now_s() - start
    if (workers == THREAD_COUNTS[1L]) serial_seconds <- seconds
    rows[[length(rows) + 1L]] <- data.frame(
      part = 2L, option = "trial workers", threads = workers, seconds = seconds,
      speedup = serial_seconds / seconds, selection = "", mean_fdp = mean(res[, "fdp"]),
      mean_tpp = mean(res[, "tpp"]), mean_pev = mean(res[, "pev"])
    )
  }
  mc_stop_cluster()
  rows <- do.call(rbind, rows)

  lines <- c(sprintf("\nPart 2: %d Monte Carlo trials, the selector single-threaded in each worker", num_mc),
             sprintf("  %7s%11s%11s%11s%11s%11s", "workers", "time [s]", "speed-up", "mean FDP", "mean TPP",
                     "mean PEV"),
             paste0("  ", strrep("-", 62L)),
             sprintf("  %7d%11.2f%11.2f%11.4f%11.4f%11.4f", rows$threads, rows$seconds, rows$speedup,
                     rows$mean_fdp, rows$mean_tpp, rows$mean_pev))
  out(paste0(paste(lines, collapse = "\n"), "\n"))
  rows
}


# ==============================================================================
# Output: CSV of both tables
# ==============================================================================

#' Write the rows of both parts as a CSV (empty fields where a column does not apply).
save_csv <- function(path, part1, part2) {
  means <- sprintf("%.6f,%.6f,%.6f", part2$mean_fdp, part2$mean_tpp, part2$mean_pev)
  lines <- c("part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp,mean_pev",
             sprintf("%d,%s,%d,%.4f,%.4f,%s,,,", part1$part, part1$option, part1$threads, part1$seconds,
                     part1$speedup, part1$selection),
             sprintf("%d,%s,%d,%.4f,%.4f,%s,%s", part2$part, part2$option, part2$threads, part2$seconds,
                     part2$speedup, part2$selection, means))
  writeLines(lines, path)
}


# ==============================================================================
# Main
# ==============================================================================

main <- function() {
  folder <- file.path(this_dir_, "simulation_results", "data")
  dir.create(folder, showWarnings = FALSE, recursive = TRUE)
  stem <- "demo_trex_spca_03_thread_speedup"
  txt <- file(file.path(folder, paste0(stem, ".txt")), open = "w")
  on.exit(close(txt), add = TRUE)
  out <- function(text) {
    cat(text)
    cat(text, file = txt)
  }

  # Trial count, TREX_NUM_MC for smoke runs
  env_mc <- suppressWarnings(as.integer(Sys.getenv("TREX_NUM_MC", "")))
  num_mc <- if (is.na(env_mc) || env_mc < 1L) NUM_MC else env_mc

  out(paste0("Demo: T-Rex SPCA selector thread speed-up\n",
             sprintf("n = %d, p = %d, M = %d factors and components, p1 = %d, SNR = %g dB, tFDR = %g\n",
                     N_OBS, P_VARS, NUM_FACTORS, P1_ACTIVE, SNR_DB, TFDR),
             "Selector: K = 20, TENET_AUG, lambda2 by CV_1SE_CCD over 1000 values, ACTIVE_SET\n",
             sprintf("Thread counts 1, 4 and 8 (OpenMP can run %d threads here)\n", trex_get_max_threads()),
             "Rule: workers x inner threads <= cores (8 performance cores on the reference machine)\n"))

  part1 <- part1_one_selection(out)
  part2 <- part2_mc_trials(num_mc, out)

  save_csv(file.path(folder, paste0(stem, ".csv")), part1, part2)
  cat(sprintf("\n[Info] Results saved to: %s.{txt,csv}\n", file.path(folder, stem)))
}

main()
