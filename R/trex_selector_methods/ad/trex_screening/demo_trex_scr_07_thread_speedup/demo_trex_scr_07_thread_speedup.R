# ==============================================================================
# demo_trex_scr_07_thread_speedup.R
# ==============================================================================
#
# Screen-TRex selector, demo 07: thread speed-up of trex_screening_selector().
#
# Part 1 times one selection serially and with each thread option of the
# selector at 4 and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and 8 PSOCK workers
# with the selector single-threaded inside. The data model is the i.i.d.
# Gaussian design of demo 01 (n = 300, p = 1000). Support indices are 1-based.
#
# Mirrors:
#   cpp/trex_selector_methods/ad/trex_screening/demo_trex_scr_07_thread_speedup/
#       demo_trex_scr_07_thread_speedup.cpp
#   Python/trex_selector_methods/ad/trex_screening/demo_trex_scr_07_thread_speedup/
#       demo_trex_scr_07_thread_speedup.py
#
# Usage: TREX_NUM_MC=24 Rscript demo_trex_scr_07_thread_speedup.R
# ==============================================================================

library(TRexSelector)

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
source(file.path(this_dir_, "..", "trex_scr_sim_utils.R"))

OUT_DIR <- file.path(this_dir_, "simulation_results", "data")

N <- 300L
P <- 1000L
SUPPORT_SIZE <- 10L
SNR <- 1.0
K <- 20L
BASE_SEED <- 24L                    # trial mc: data and selector seed BASE_SEED + mc
THREAD_COUNTS <- c(1L, 4L, 8L)
TIMED_RUNS <- 3L                    # Part 1: median of this many runs after one warm-up
NUM_MC <- suppressWarnings(as.integer(Sys.getenv("TREX_NUM_MC", "24")))
if (is.na(NUM_MC) || NUM_MC < 1L) NUM_MC <- 24L

# Thread options of Part 1: outer = parallel_rnd_experiments + max_outer_threads, inner = max_inner_threads
SERIAL_OPTION <- list(name = "serial", outer = FALSE, inner = FALSE)
THREAD_OPTIONS <- list(
  list(name = "max_inner_threads", outer = FALSE, inner = TRUE),
  list(name = "max_outer_threads", outer = TRUE,  inner = FALSE),
  list(name = "outer + inner",     outer = TRUE,  inner = TRUE)
)


# ==============================================================================
# Selector helpers
# ==============================================================================

#' Data of one trial: the i.i.d. design of demo 01.
make_data <- function(seed) {
  set.seed(seed + 500000L)                 # isolated support RNG
  sup <- sample.int(P, SUPPORT_SIZE)
  dgp_iid_snr(N, P, sup, rep(1, SUPPORT_SIZE), SNR, seed = seed)
}

#' Control of Ordinary Screen-TRex (TLARS, STANDARD dummies) with one thread option.
make_control <- function(option, threads, seed) {
  trex_args <- make_scr_trex_args()
  trex_args$K <- K
  do.call(trex_screening_control, c(
    list(screening_method = "TREX", use_bootstrap_ci = FALSE),
    trex_args,
    list(parallel_rnd_experiments = option$outer,
         max_outer_threads = if (option$outer) threads else 1L,
         max_inner_threads = if (option$inner) threads else 1L,
         seed = seed, verbose = FALSE)
  ))
}

#' Run one selection on a copy of X (the selector standardizes X in place).
#' Returns the selected indices and the wall time of construction and select().
run_selection <- function(dat, ctrl) {
  X <- dat$X + 0
  start <- proc.time()[["elapsed"]]
  sel <- trex_screening_selector(X, dat$y, ctrl)
  sel$select()
  list(selected = sel$selected_indices, seconds = proc.time()[["elapsed"]] - start)
}

#' One Monte Carlo trial: FDP and TPP.
trial <- function(mc) {
  seed <- BASE_SEED + mc
  dat <- make_data(seed)
  selected <- run_selection(dat, make_control(SERIAL_OPTION, 1L, seed))$selected
  c(fdp = metric_fdp(selected, dat$true_support), tpp = metric_tpp(selected, dat$true_support))
}

#' Print lines to the console and keep them for the TXT file.
emit <- function(out, ...) {
  text <- c(...)
  cat(text, sep = "\n")
  out$lines <- c(out$lines, text)
}


# ==============================================================================
# Part 1: one selection, serial and each thread option at 4 and 8 threads
# ==============================================================================

#' Median wall time of the timed runs of one control, and the selected set of the last run.
median_seconds <- function(dat, ctrl) {
  runs <- lapply(seq_len(TIMED_RUNS), function(r) run_selection(dat, ctrl))
  list(seconds = stats::median(vapply(runs, function(r) r$seconds, numeric(1))),
       selected = runs[[TIMED_RUNS]]$selected)
}

part1_one_selection <- function(out) {
  dat <- make_data(BASE_SEED)
  emit(out, "", sprintf("Part 1: one selection, median of %d runs after one warm-up run", TIMED_RUNS),
       sprintf("  %-20s%8s%11s%11s   selection", "option", "threads", "time [s]", "speed-up"),
       paste0("  ", strrep("-", 68L)))
  add_row <- function(option, threads, seconds, speedup, selection) {
    emit(out, sprintf("  %-20s%8d%11.3f%11.2f   %s", option, threads, seconds, speedup, selection))
    out$csv <- c(out$csv, sprintf("1,%s,%d,%.4f,%.2f,%s,,", option, threads, seconds, speedup, selection))
  }

  serial_ctrl <- make_control(SERIAL_OPTION, 1L, BASE_SEED)
  run_selection(dat, serial_ctrl)                 # untimed warm-up run
  serial <- median_seconds(dat, serial_ctrl)
  add_row(SERIAL_OPTION$name, 1L, serial$seconds, 1.0, "reference")

  for (option in THREAD_OPTIONS) {
    for (threads in THREAD_COUNTS[-1L]) {
      timed <- median_seconds(dat, make_control(option, threads, BASE_SEED))
      add_row(option$name, threads, timed$seconds, serial$seconds / timed$seconds,
              if (identical(timed$selected, serial$selected)) "same selection" else "DIFFERENT selection")
    }
  }
}


# ==============================================================================
# Part 2: Monte Carlo trials on 1, 4 and 8 workers
# ==============================================================================

part2_monte_carlo <- function(out) {
  emit(out, "", sprintf("Part 2: %d Monte Carlo trials, the selector single-threaded in each worker", NUM_MC),
       sprintf("  %7s%11s%11s%11s%11s", "workers", "time [s]", "speed-up", "mean FDP", "mean TPP"),
       paste0("  ", strrep("-", 51L)))
  time_one_worker <- 0
  for (workers in THREAD_COUNTS) {
    # The pool starts before the clock: mc_map() keeps the cluster of the warm-up call
    if (workers > 1L) mc_map(seq_len(workers), function(i) Sys.getpid(), workers)
    start <- proc.time()[["elapsed"]]
    res <- do.call(rbind, mc_map(0:(NUM_MC - 1L), trial, workers))
    seconds <- proc.time()[["elapsed"]] - start

    if (workers == 1L) time_one_worker <- seconds
    mean_fdp <- sum(res[, "fdp"] / NUM_MC)
    mean_tpp <- sum(res[, "tpp"] / NUM_MC)
    speedup <- time_one_worker / seconds
    emit(out, sprintf("  %7d%11.3f%11.2f%11.4f%11.4f", workers, seconds, speedup, mean_fdp, mean_tpp))
    out$csv <- c(out$csv, sprintf("2,trial workers,%d,%.4f,%.2f,,%.6f,%.6f", workers, seconds, speedup,
                                  mean_fdp, mean_tpp))
  }
  mc_stop_cluster()
}


# ==============================================================================
# Main
# ==============================================================================

out <- new.env()
out$lines <- character(0)
out$csv <- "part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp"
emit(out, strrep("=", 70L), "Demo: Screen-TRex thread speed-up", strrep("=", 70L),
     sprintf("Data: i.i.d. Gaussian, n = %d, p = %d, %d active, SNR = %g; Ordinary Screen-TRex, TLARS, K = %d",
             N, P, SUPPORT_SIZE, SNR, K),
     sprintf(paste("Threads: 1, 4, 8 (%d processors); workers x inner threads stay within the cores",
                   "(8 on the reference machine)"), parallel::detectCores()))

part1_one_selection(out)
part2_monte_carlo(out)

dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
stem <- file.path(OUT_DIR, sprintf("scr_thread_speedup_n%d_p%d", N, P))
writeLines(out$lines, paste0(stem, ".txt"))
writeLines(out$csv, paste0(stem, ".csv"))
cat(sprintf("\n[Info] Results saved to: %s.{txt,csv}\n", stem))
