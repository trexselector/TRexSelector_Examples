# =================================================================================
# demo_trex_gvs_09_thread_speedup.R
# =================================================================================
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
# Part 2 runs TREX_NUM_MC trials (default 24) on 1, 4 and 8 PSOCK workers with a
#   single-threaded selector. Each cluster starts before the clock.
# Workers times inner threads stay within the cores. Indices are 1-based.
#
# =================================================================================

library(TRexSelector)
library(parallel)

this_dir_ <- tryCatch(
  dirname(normalizePath(sys.frame(1)$ofile)),
  error = function(e) {
    args <- commandArgs(trailingOnly = FALSE)
    flag <- grep("^--file=", args, value = TRUE)
    if (length(flag) > 0L)
      dirname(normalizePath(sub("^--file=", "", flag[1L]))) else "."
  }
)

source(file.path(this_dir_, "..", "..", "..", "mc_runtime.R"))  # PSOCK workers
source(file.path(this_dir_, "..", "trex_gvs_dgps.R"))
source(file.path(this_dir_, "..", "trex_gvs_sim_common.R"))

OUT_DIR <- file.path(this_dir_, "simulation_results", "data")


# ==============================================================================
# Configuration
# ==============================================================================

# Scenario and selector settings (demo 01 values, as in the cpp demo)
CFG <- list(
  n          = 200L,
  p          = 500L,
  snr        = 2,
  rho        = 0.99,
  K          = 20L,
  tFDR       = 0.1,
  corr_max   = 0.98,
  base_seed  = 2026L,
  timed_runs = 3L,
  num_MC     = num_mc(24L)
)
THREAD_COUNTS <- c(1L, 4L, 8L)
# Thread options of Part 1: parallel_rnd_experiments + max_outer_threads (outer), max_inner_threads (inner)
THREAD_OPTIONS <- list(
  list(name = "max_inner_threads", outer = FALSE, inner = TRUE),
  list(name = "max_outer_threads", outer = TRUE,  inner = FALSE),
  list(name = "outer + inner",     outer = TRUE,  inner = TRUE)
)


# ==============================================================================
# Selector helpers
# ==============================================================================

#' Hastie data of the demo for one seed (rho -> sd_x as in demo 01).
make_data <- function(seed) {
  dgp_hastie_snr(n = CFG$n, p = CFG$p, snr = CFG$snr,
                 sd_x = sqrt((1 - CFG$rho) / CFG$rho), seed = seed)
}

#' GVS control of the suite (TENET, CV_1SE_CCD), seed = cv_seed = seed, threads
#' on the chosen fields. The base fields are those of the cpp make_gvs_trex_control().
make_control <- function(seed, outer = FALSE, inner = FALSE, threads = 1L) {
  args <- list(
    tFDR                     = CFG$tFDR,
    gvs_type                 = "EN",
    corr_max                 = CFG$corr_max,
    hc_linkage               = "SINGLE",
    lambda2_method           = "CV_1SE_CCD",
    cv_seed                  = as.integer(seed),
    solver_type              = "TENET",
    K                        = CFG$K,
    max_dummy_multiplier     = 10,
    use_max_T_stop           = TRUE,
    lloop_strategy           = "HCONCAT",
    tloop_stagnation_stop    = TRUE,
    tloop_max_stagnant_steps = 5,
    use_memory_mapping       = FALSE,
    seed                     = as.integer(seed),
    verbose                  = FALSE
  )
  args$parallel_rnd_experiments <- outer
  if (outer) args$max_outer_threads <- as.integer(threads)
  if (inner) args$max_inner_threads <- as.integer(threads)
  do.call(TRexSelector::trex_gvs_control, args)
}

#' One selection timed from construction to the end of select(): wall seconds
#' and the sorted selection.
run_selection <- function(dat, ctrl) {
  start <- proc.time()[["elapsed"]]
  sel <- TRexSelector::trex_gvs_selector(dat$X, dat$y, ctrl)
  sel$select()
  seconds <- proc.time()[["elapsed"]] - start
  list(seconds = seconds, selected = sort(sel$selected_indices))
}

#' Median wall time of the timed runs and the selected set of every run.
median_seconds <- function(dat, ctrl) {
  runs <- lapply(seq_len(CFG$timed_runs), function(r) run_selection(dat, ctrl))
  list(seconds = median(vapply(runs, `[[`, numeric(1L), "seconds")),
       selections = lapply(runs, `[[`, "selected"))
}

#' One Monte Carlo trial: FDP and TPP.
run_trial <- function(mc) {
  seed <- CFG$base_seed + mc - 1L
  dat <- make_data(seed)
  selected <- run_selection(dat, make_control(seed))$selected
  support <- which(dat$beta != 0)
  c(FDP = TRexSelector::metric_fdp(selected, support),
    TPP = TRexSelector::metric_tpp(selected, support))
}


# ==============================================================================
# Part 1: one selection on 1, 4 and 8 threads
# ==============================================================================

#' Time one selection serially (the reference) and with each thread option at
#' 4 and 8 threads.
part_1_one_selection <- function() {
  dat <- make_data(CFG$base_seed)
  run_selection(dat, make_control(CFG$base_seed))  # untimed warm-up run
  serial <- median_seconds(dat, make_control(CFG$base_seed))
  reference <- serial$selections[[1L]]
  rows <- list(list(option = "serial", threads = THREAD_COUNTS[1L], seconds = serial$seconds, speedup = 1,
                    selection = "reference"))
  for (option in THREAD_OPTIONS) {
    for (threads in THREAD_COUNTS[-1L]) {
      timed <- median_seconds(dat, make_control(CFG$base_seed, option$outer, option$inner, threads))
      same <- all(vapply(timed$selections, identical, logical(1L), reference))
      rows[[length(rows) + 1L]] <- list(
        option = option$name, threads = threads, seconds = timed$seconds,
        speedup = serial$seconds / timed$seconds,
        selection = if (same) "same selection" else "DIFFERENT selection"
      )
    }
  }
  rows
}


# ==============================================================================
# Part 2: Monte Carlo trials on 1, 4 and 8 workers
# ==============================================================================

#' Run the trials on each worker count, the selector single-threaded in each
#' worker. The PSOCK cluster starts (and loads the package) before the clock.
part_2_trials <- function() {
  rows <- list()
  seconds_1 <- 0
  for (workers in THREAD_COUNTS) {
    if (workers > 1L) .mc_cluster(workers)
    start <- proc.time()[["elapsed"]]
    results <- mc_map(seq_len(CFG$num_MC), run_trial, workers)
    seconds <- proc.time()[["elapsed"]] - start
    mc_stop_cluster()

    if (workers == THREAD_COUNTS[1L]) seconds_1 <- seconds
    rows[[length(rows) + 1L]] <- list(
      workers = workers, seconds = seconds, speedup = seconds_1 / seconds,
      mean_fdp = mean(vapply(results, `[[`, numeric(1L), "FDP")),
      mean_tpp = mean(vapply(results, `[[`, numeric(1L), "TPP"))
    )
  }
  rows
}


# ==============================================================================
# Tables and files
# ==============================================================================

#' Part 1 table as text.
render_part_1 <- function(rows) {
  lines <- c(
    sprintf("Part 1: one selection, median of %d runs after one warm-up run", CFG$timed_runs),
    sprintf("  %-20s%8s%11s%11s   selection", "option", "threads", "time [s]", "speed-up"),
    paste0("  ", strrep("-", 68L))
  )
  for (r in rows) {
    lines <- c(lines, sprintf("  %-20s%8d%11.2f%11.2f   %s", r$option, r$threads, r$seconds, r$speedup,
                              r$selection))
  }
  paste0(paste(lines, collapse = "\n"), "\n")
}

#' Part 2 table as text.
render_part_2 <- function(rows) {
  lines <- c(
    sprintf("Part 2: %d Monte Carlo trials, the selector single-threaded in each worker", CFG$num_MC),
    sprintf("  %7s%11s%11s%11s%11s", "workers", "time [s]", "speed-up", "mean FDP", "mean TPP"),
    paste0("  ", strrep("-", 51L))
  )
  for (r in rows) {
    lines <- c(lines, sprintf("  %7d%11.2f%11.2f%11.4f%11.4f", r$workers, r$seconds, r$speedup,
                              r$mean_fdp, r$mean_tpp))
  }
  paste0(paste(lines, collapse = "\n"), "\n")
}

#' Write both tables to one TXT file and all rows to one CSV file in OUT_DIR.
save_results <- function(header, part_1, part_2, rows_1, rows_2) {
  dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
  stem <- file.path(OUT_DIR, "gvs_thread_speedup")
  writeLines(paste0(header, "\n", part_1, "\n", part_2), paste0(stem, ".txt"), sep = "")
  csv <- "part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp"
  for (r in rows_1) {
    csv <- c(csv, sprintf("1,%s,%d,%.4f,%.4f,%s,,", r$option, r$threads, r$seconds, r$speedup, r$selection))
  }
  for (r in rows_2) {
    csv <- c(csv, sprintf("2,trial workers,%d,%.4f,%.4f,,%.6f,%.6f", r$workers, r$seconds, r$speedup,
                          r$mean_fdp, r$mean_tpp))
  }
  writeLines(csv, paste0(stem, ".csv"))
  cat(sprintf("[Info] Results saved to: %s.{txt,csv}\n", stem))
}


# ==============================================================================
# Main
# ==============================================================================

TRexSelector::trex_set_num_threads(1L)
header <- paste0(
  "Demo: T-Rex+GVS thread speed-up\n",
  sprintf("Hastie DGP n = %d, p = %d, s = 150, SNR = %s, rho = %s, tFDR = %s, K = %d,", CFG$n, CFG$p,
          fmt_num(CFG$snr), fmt_num(CFG$rho), fmt_num(CFG$tFDR), CFG$K),
  sprintf(" TENET + CV_1SE_CCD, corr_max = %s\n", fmt_num(CFG$corr_max)),
  sprintf("Thread counts 1, 4 and 8 (OpenMP can run %d threads here)\n", TRexSelector::trex_get_max_threads()),
  "Rule: workers x inner threads <= cores (8 performance cores on the reference machine)\n"
)
cat(header, "\n", sep = "")

rows_1 <- part_1_one_selection()
part_1 <- render_part_1(rows_1)
cat(part_1, "\n", sep = "")

rows_2 <- part_2_trials()
part_2 <- render_part_2(rows_2)
cat(part_2, "\n", sep = "")

save_results(header, part_1, part_2, rows_1, rows_2)
