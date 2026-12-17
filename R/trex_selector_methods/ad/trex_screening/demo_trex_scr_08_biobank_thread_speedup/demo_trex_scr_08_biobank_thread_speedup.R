# ==============================================================================
# demo_trex_scr_08_biobank_thread_speedup.R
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
#  - Part 2 runs Monte Carlo trials on 1, 4 and 8 PSOCK workers, the selector
#    single-threaded inside each worker.
#
# Mirrors:
#   cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_08_biobank_thread_speedup/
#       demo_trex_scr_08_biobank_thread_speedup.cpp
#
# The data come from R's generator with the seeds of the C++ demo, so the
# numbers are comparable to the C++ ones, not identical. Supports are 1-based.
#
# Usage: Rscript demo_trex_scr_08_biobank_thread_speedup.R
#   (TREX_NUM_MC sets the Monte Carlo trials of Part 2, default 24)
# ==============================================================================

library(TRexSelector)

this_dir_ <- tryCatch(
  dirname(normalizePath(sys.frame(1L)$ofile)),
  error = function(e) {
    args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("--file=", args, value = TRUE)
    if (length(file_arg) > 0) dirname(normalizePath(sub("--file=", "", file_arg[1]))) else "."
  }
)
source(file.path(this_dir_, "..", "..", "..", "mc_runtime.R"))  # PSOCK workers (mc_map)
source(file.path(this_dir_, "..", "trex_scr_sim_utils.R"))      # make_scr_trex_args, .make_response

OUT_DIR <- file.path(this_dir_, "simulation_results", "data")

# Multi-phenotype study of demo 04: q phenotypes share one design matrix
N_OBS <- 300L
P_VARS <- 1000L
Q_PHENO <- 5L
S_TRUE <- 5L
SNR <- 1.0
SEED_BASE <- 1000L    # trial t: data and selector seed 1000 + t, Part 1 is trial 0
TIMED_RUNS <- 3L      # Part 1: median of 3 runs
THREAD_COUNTS <- c(1L, 4L, 8L)

# Part 1 options: outer = parallel_rnd_experiments + max_outer_threads, inner = max_inner_threads
THREAD_OPTIONS <- list(list(name = "max_inner_threads", outer = FALSE, inner = TRUE),
                       list(name = "max_outer_threads", outer = TRUE, inner = FALSE),
                       list(name = "outer + inner", outer = TRUE, inner = TRUE))


# ==============================================================================
# Data, control and selection
# ==============================================================================

#' Monte Carlo trials: TREX_NUM_MC when set (smoke runs), else value.
num_mc <- function(value) {
  n <- suppressWarnings(as.integer(Sys.getenv("TREX_NUM_MC", "")))
  if (is.na(n) || n < 1L) value else n
}

#' Draw trial t: X from the seed 1000 + t, the support and the noise of
#' phenotype k from 500000 + q * seed + k - 1 and 600000 + q * seed + k - 1.
#'
#' @param trial Trial index (0-based, as in the C++ demo).
#' @return list(X, Y, supports) with 1-based supports.
make_trial <- function(trial) {
  seed <- SEED_BASE + as.integer(trial)
  set.seed(seed)
  X <- matrix(rnorm(N_OBS * P_VARS), N_OBS, P_VARS)
  Y <- matrix(0, N_OBS, Q_PHENO)
  supports <- vector("list", Q_PHENO)
  for (k in seq_len(Q_PHENO)) {
    phen <- Q_PHENO * seed + k - 1L
    set.seed(500000L + phen)
    sup <- sort(sample.int(P_VARS, S_TRUE))
    beta <- numeric(P_VARS)
    beta[sup] <- 1
    set.seed(600000L + phen)
    Y[, k] <- .make_response(X, beta, SNR)
    supports[[k]] <- sup
  }
  list(X = X, Y = Y, supports = supports)
}

#' The suite's biobank control (K = 20, R_boot = 1000, TLARS, STANDARD) with a
#' seed (phenotype k runs with seed + k - 1) and the thread fields of one option.
#'
#' @param seed    Selector seed, so a selection does not depend on the threads.
#' @param option  Element of THREAD_OPTIONS, NULL for the serial control.
#' @param threads Thread count of the option.
make_control <- function(seed, option = NULL, threads = 1L) {
  outer <- !is.null(option) && option$outer
  inner <- !is.null(option) && option$inner
  do.call(
    trex_biobank_screening_control,
    c(list(tFDR = 0.10, lower_bound_FDR = 0.05, upper_bound_FDR = 0.15, R_boot = 1000L),
      make_scr_trex_args(),
      list(seed = seed, verbose = FALSE, parallel_rnd_experiments = outer,
           max_outer_threads = if (outer) threads else 1L,
           max_inner_threads = if (inner) threads else 1L))
  )
}

#' Screen every phenotype on a copy of the data (the inner selectors standardize
#' X in place and restore it up to rounding).
#'
#' @return list(seconds, results): wall time of construction and select(), the copy excluded.
run_selection <- function(trial, ctrl) {
  X <- trial$X + 0
  Y <- trial$Y + 0
  invisible(gc(verbose = FALSE))
  start <- proc.time()[["elapsed"]]
  results <- trex_biobank_screening_selector(X, Y, ctrl)$select()
  list(seconds = proc.time()[["elapsed"]] - start, results = results)
}

#' Median wall time of TIMED_RUNS selections and the results of the last run.
median_seconds <- function(trial, ctrl) {
  runs <- lapply(seq_len(TIMED_RUNS), function(r) run_selection(trial, ctrl))
  list(seconds = median(vapply(runs, function(r) r$seconds, numeric(1))),
       results = runs[[TIMED_RUNS]]$results)
}

#' TRUE if two runs route and select alike for every phenotype.
same_selection <- function(a, b) {
  length(a) == length(b) && all(vapply(seq_along(a), function(k) {
    identical(a[[k]]$method_used, b[[k]]$method_used) &&
      identical(as.integer(a[[k]]$selected_indices), as.integer(b[[k]]$selected_indices))
  }, logical(1)))
}

#' One Monte Carlo trial, selector single-threaded: FDP and TPP per phenotype (2 x q).
run_trial <- function(trial) {
  d <- make_trial(trial)
  res <- trex_biobank_screening_selector(d$X, d$Y, make_control(SEED_BASE + trial))$select()
  vapply(seq_len(Q_PHENO), function(k) {
    c(metric_fdp(res[[k]]$selected_indices, d$supports[[k]]),
      metric_tpp(res[[k]]$selected_indices, d$supports[[k]]))
  }, numeric(2))
}


# ==============================================================================
# Part 1: one selection with the thread options of the control
# ==============================================================================

#' Time one selection (trial 0) serially and with each thread option at 4 and 8 threads.
#'
#' @param out      Dual output (console and TXT file).
#' @param csv_rows Environment whose `rows` receive the CSV lines.
part1_one_selection <- function(out, csv_rows) {
  trial <- make_trial(0L)

  out(sprintf("\nPart 1: one selection of %d phenotypes, median of %d runs after one warm-up run",
              Q_PHENO, TIMED_RUNS))
  out(sprintf("  %-20s%8s%11s%11s   selection", "option", "threads", "time [s]", "speed-up"))
  out(paste0("  ", strrep("-", 68L)))

  add_row <- function(option, threads, seconds, speedup, selection) {
    out(sprintf("  %-20s%8d%11.2f%11.2f   %s", option, threads, seconds, speedup, selection))
    csv_rows$rows <- c(csv_rows$rows,
                       sprintf("1,%s,%d,%.4f,%.4f,%s,,", option, threads, seconds, speedup, selection))
  }

  invisible(run_selection(trial, make_control(SEED_BASE)))  # untimed warm-up run

  serial <- median_seconds(trial, make_control(SEED_BASE))
  add_row("serial", THREAD_COUNTS[1L], serial$seconds, 1.0, "reference")

  for (option in THREAD_OPTIONS) {
    for (threads in THREAD_COUNTS[-1L]) {
      m <- median_seconds(trial, make_control(SEED_BASE, option, threads))
      add_row(option$name, threads, m$seconds, serial$seconds / m$seconds,
              if (same_selection(m$results, serial$results)) "same selection" else "DIFFERENT selection")
    }
  }

  # Which phenotypes the screening settled and which went to the fallback
  routes <- table(vapply(serial$results, function(r) r$method_used, character(1)))
  out(paste0("  Routes at 1 thread: ",
             paste(sprintf("%d x %s", as.integer(routes), names(routes)), collapse = ", ")))
}


# ==============================================================================
# Part 2: Monte Carlo trials across workers
# ==============================================================================

#' Run the trials on 1, 4 and 8 workers, the selector serial inside each worker.
#'
#' One worker runs in this R process. An untimed mc_map() call starts the PSOCK
#' cluster of 4 and 8 workers before the clock, and the timed call reuses it.
#'
#' @param num_mc_trials Number of trials.
#' @param out           Dual output (console and TXT file).
#' @param csv_rows      Environment whose `rows` receive the CSV lines.
part2_mc_trials <- function(num_mc_trials, out, csv_rows) {
  out(sprintf("\nPart 2: %d Monte Carlo trials of %d phenotypes, the selector single-threaded in each worker",
              num_mc_trials, Q_PHENO))
  out(sprintf("  %7s%11s%11s%11s%11s", "workers", "time [s]", "speed-up", "mean FDP", "mean TPP"))
  out(paste0("  ", strrep("-", 51L)))

  serial_seconds <- 0
  for (workers in THREAD_COUNTS) {
    if (workers > 1L) invisible(mc_map(seq_len(workers), function(i) Sys.getpid(), workers))
    start <- proc.time()[["elapsed"]]
    per_trial <- mc_map(seq_len(num_mc_trials) - 1L, run_trial, workers)
    seconds <- proc.time()[["elapsed"]] - start
    if (workers == THREAD_COUNTS[1L]) serial_seconds <- seconds

    # Sums in trial order, so the means do not depend on the worker count
    m <- do.call(cbind, per_trial)
    mean_fdp <- mean(m[1L, ])
    mean_tpp <- mean(m[2L, ])
    out(sprintf("  %7d%11.2f%11.2f%11.4f%11.4f", workers, seconds, serial_seconds / seconds, mean_fdp, mean_tpp))
    csv_rows$rows <- c(csv_rows$rows, sprintf("2,trial workers,%d,%.4f,%.4f,,%.6f,%.6f", workers, seconds,
                                              serial_seconds / seconds, mean_fdp, mean_tpp))
  }
  mc_stop_cluster()
}


# ==============================================================================
# Main
# ==============================================================================

dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
stem <- sprintf("biobank_thread_speedup_n%d_p%d_q%d", N_OBS, P_VARS, Q_PHENO)
txt <- file(file.path(OUT_DIR, paste0(stem, ".txt")), open = "w")
out <- function(line) {
  cat(line, "\n", sep = "")
  writeLines(line, txt)
}
csv_rows <- new.env()
csv_rows$rows <- "part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp"

out("Demo: biobank Screen-TRex thread speed-up")
out(sprintf("n = %d, p = %d, q = %d phenotypes sharing X, s = %d, SNR = %g, K = 20, R_boot = 1000, TLARS, %s",
            N_OBS, P_VARS, Q_PHENO, S_TRUE, SNR, "STANDARD L-loop"))
out(sprintf("Thread counts 1, 4 and 8 (OpenMP can run %d threads here)", trex_get_max_threads()))
out("Rule: workers x inner threads <= cores (8 performance cores on the reference machine)")

part1_one_selection(out, csv_rows)
part2_mc_trials(num_mc(24L), out, csv_rows)

close(txt)
writeLines(csv_rows$rows, file.path(OUT_DIR, paste0(stem, ".csv")))
cat(sprintf("\n[Info] Results saved to simulation_results/data/%s.{txt,csv}\n", stem))
