# ==============================================================================
# demo_trex_12_mc_sim_global_null.R
# ==============================================================================
#
# Classical T-Rex selector demo: the global null, y is pure noise, independent
# of X, for three base solvers (TLARS, TOMP, TAFS) over the target FDR.
#
# Mirrors:
# cpp/trex_selector_methods/ad/trex_core/demo_trex_12_mc_sim_global_null/demo_trex_12_mc_sim_global_null.cpp
#
# With no true variable every selection is false, so the FDR equals the share
# of trials that select anything (the family-wise error rate). The demo records
# that share (FDR) and the mean number of selected variables (NSEL) per solver
# and tFDR. Data, seeds, selector and output files: see README.md.
#
# Command line: Rscript demo_trex_12_mc_sim_global_null.R [workers]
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

source(file.path(this_dir_, "..", "..", "..", "mc_runtime.R"))  # PSOCK workers, cell cache
source(file.path(this_dir_, "..", "trex_sim_utils.R"))


# ==============================================================================
# Global Simulation Parameters
# ==============================================================================

OUT_DIR   <- file.path(this_dir_, "simulation_results", "data")
FILE_STEM <- "demo_trex_12_mc_sim_global_null"
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

# Worker processes: first CLI argument, else TREX_NUM_WORKERS, else 8 (0 = all).
num_cores <- local({
  a <- suppressWarnings(as.integer(commandArgs(trailingOnly = TRUE)[1L]))
  if (is.na(a)) a <- suppressWarnings(as.integer(Sys.getenv("TREX_NUM_WORKERS", "8")))
  if (is.na(a)) 8L else if (a < 1L) parallel::detectCores() else a
})
NUM_MC <- .resolve_num_mc(200L)  # TREX_NUM_MC for smoke runs

N_OBS       <- 300L
P_VARS      <- 1000L
SEED_OFFSET <- 24L  # as demos 02-09

TFDR_VALUES <- c(0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)

# Base solvers (rho_afs only meaningful for TAFS)
SOLVERS <- list(
  list(name = "TLARS", solver = "TLARS", lambda2 = 0.0, rho_afs = 0.0,
       ncgmp_variant = 0L),
  list(name = "TOMP",  solver = "TOMP",  lambda2 = 0.0, rho_afs = 0.0,
       ncgmp_variant = 0L),
  list(name = "TAFS_rho_0.3", solver = "TAFS", lambda2 = 0.0, rho_afs = 0.3,
       ncgmp_variant = 0L)
)


# ==============================================================================
# One trial and one Monte Carlo cell
# (the helpers report no selection size, so the loop is here)
# ==============================================================================

#' One global-null trial: draw X and y, run the selector.
#'
#' @param mc   Trial index (1-based), the seed is SEED_OFFSET + mc - 1.
#' @param ctrl trex_control() object of the solver.
#' @param tfdr Target FDR.
#' @return Named vector: FDP, NSEL (selection size), L, T and SEC (seconds).
.null_trial <- function(mc, ctrl, tfdr) {
  start <- proc.time()[["elapsed"]]
  trial_seed <- SEED_OFFSET + mc - 1L
  set.seed(trial_seed)
  X <- matrix(stats::rnorm(N_OBS * P_VARS), nrow = N_OBS, ncol = P_VARS)  # draw order of dgp_gauss_snr
  y <- stats::rnorm(N_OBS)                                                 # pure noise, independent of X

  trial_ctrl <- ctrl
  trial_ctrl$tFDR <- tfdr
  trial_ctrl$seed <- as.integer(trial_seed)
  trial_ctrl$verbose <- FALSE
  sel <- TRexSelector::trex_selector(X, y, trial_ctrl)
  sel$select()

  # Empty true support: the FDP is 1 for any selection and 0 for none
  c(FDP  = TRexSelector::metric_fdp(sel$selected_indices, integer(0)),
    NSEL = length(sel$selected_indices),
    L    = sel$dummy_multiplier_L,
    T    = sel$T_stop,
    SEC  = proc.time()[["elapsed"]] - start)
}

#' Bessel-corrected standard deviation (0 for a single value, as in C++).
.sd0 <- function(x) if (length(x) > 1L) stats::sd(x) else 0.0

#' Run the trials of one (solver, tFDR) cell on the workers (resumable grid cell).
#'
#' @param ctrl   trex_control() object of the solver.
#' @param tfdr   Target FDR.
#' @param num_MC Trials per cell.
#' @param label  Progress label, also part of the cell key.
#' @return Named list: fdr, sd_fdr, nsel, sd_nsel, avg_L, avg_T, sec (mean seconds per trial).
.run_null_cell <- function(ctrl, tfdr, num_MC, label) {
  key <- paste0("trex_null|", label, "|", cell_digest(ctrl, tfdr, SEED_OFFSET, num_MC))
  out <- cell_cached(key, function() {
    cat(sprintf("  %s — Running %d MC trials ...\n", label, num_MC))
    res <- do.call(rbind, mc_map(seq_len(num_MC), function(mc) .null_trial(mc, ctrl, tfdr), num_cores))
    list(fdr = mean(res[, "FDP"]), sd_fdr = .sd0(res[, "FDP"]),
         nsel = mean(res[, "NSEL"]), sd_nsel = .sd0(res[, "NSEL"]),
         avg_L = mean(res[, "L"]), avg_T = mean(res[, "T"]), sec = mean(res[, "SEC"]))
  })
  cat(sprintf("  %s — done. FDR=%.3f  NSEL=%.3f  L=%.2f  T=%.2f  (%.2f s per trial)\n\n",
              label, out$fdr, out$nsel, out$avg_L, out$avg_T, out$sec))
  out
}


# ==============================================================================
# Output: table (console + .txt) and tidy CSV
# ==============================================================================

#' Print the table and write the .txt and .csv files.
#'
#' @param solvers   Solver descriptors (row order).
#' @param results   results[[solver_name]][[ti]] is the .run_null_cell() list of one cell.
#' @param num_MC    Trials per cell.
#' @param file_stem Output file base name.
.save_results_12 <- function(solvers, results, num_MC, file_stem) {
  label_w <- 16L
  col_w   <- 8L
  lines <- c(
    "",
    strrep("=", 78L),
    sprintf("=== T-Rex under the global null: FDR and NSEL vs. target FDR (mean over %d trials) ===", num_MC),
    sprintf("    n = %d, p = %d, s = 0, y independent of X, K = 20, STANDARD L-loop, Normal dummies",
            N_OBS, P_VARS),
    strrep("=", 78L),
    "",
    paste0(formatC("  tFDR", width = -label_w),
           paste(formatC(TFDR_VALUES, width = col_w, format = "f", digits = 3L), collapse = "")),
    strrep("-", label_w + col_w * length(TFDR_VALUES))
  )
  rows <- c(FDR = "fdr", NSEL = "nsel", "Avg L" = "avg_L", "Avg T" = "avg_T", "sec/trial" = "sec")
  for (solver in solvers) {
    res <- results[[solver$name]]
    lines <- c(lines, "", solver$name)
    for (label in names(rows)) {
      vals <- vapply(res, function(cell) cell[[rows[[label]]]], 0.0)
      lines <- c(lines, paste0(formatC(paste0("  ", label), width = -label_w),
                               paste(formatC(vals, width = col_w, format = "f", digits = 3L), collapse = "")))
    }
  }
  lines <- c(lines, "")
  text <- paste0(paste(lines, collapse = "\n"), "\n")
  cat(text, "\n", sep = "")

  txt_path <- file.path(OUT_DIR, paste0(file_stem, ".txt"))
  writeLines(text, txt_path, sep = "")
  cat(sprintf("[Info] TXT saved to: %s\n", txt_path))

  csv_rows <- character(0)
  for (solver in solvers) {
    res <- results[[solver$name]]
    for (ti in seq_along(TFDR_VALUES)) {
      cell <- res[[ti]]
      key <- sprintf("%s,%.6f,", solver$name, TFDR_VALUES[[ti]])
      csv_rows <- c(csv_rows,
                    sprintf("%sFDR,%.6f,%.6f", key, cell$fdr, cell$sd_fdr),
                    sprintf("%sNSEL,%.6f,%.6f", key, cell$nsel, cell$sd_nsel))
    }
  }
  csv_path <- file.path(OUT_DIR, paste0(file_stem, ".csv"))
  writeLines(c("solver,tfdr,metric,mean,sd", csv_rows), csv_path)
  cat(sprintf("[Info] CSV saved to: %s\n\n", csv_path))
}


# ==============================================================================
# MC simulation — FDR and NSEL vs. target FDR under the global null
# ==============================================================================

#' Sweep tFDR for TLARS, TOMP and TAFS on pure-noise responses.
#'
#' @param num_MC Trials per cell.
trx_12_global_null <- function(num_MC = NUM_MC) {

  cat("\n", strrep("=", 70L), "\n", sep = "")
  cat("MC Simulation — global null (y independent of X)  |  TLARS / TOMP / TAFS\n")
  cat(sprintf("  n = %d,  p = %d,  s = 0,  num_MC = %d  [X and y redrawn per trial]\n",
              N_OBS, P_VARS, num_MC))
  cat(sprintf("  tFDR grid: %d values\n\n", length(TFDR_VALUES)))

  # TREX_SOLVERS selects a subset (mc_runtime.R), its tables get a suffix
  solvers <- .selected_solvers(SOLVERS)
  results <- list()
  for (solver_entry in solvers) {
    cat(sprintf("%s\nSolver: %s\n%s\n", strrep("=", 60L), solver_entry$name, strrep("=", 60L)))

    # Demo 09 configuration, every option explicit (C++ reference).
    # tloop_stagnation_stop is left unset (NULL = AUTO, C++ nullopt).
    ctrl <- TRexSelector::trex_control(
      solver_type              = solver_entry$solver,
      lambda2                  = solver_entry$lambda2,
      rho_afs                  = solver_entry$rho_afs,
      ncgmp_variant            = solver_entry$ncgmp_variant,
      K                        = 20L,
      max_dummy_multiplier     = 10L,
      use_max_T_stop           = TRUE,
      opt_thresh               = 0.75,
      lloop_strategy           = "STANDARD",
      dummy_distribution       = trex_dummy_distribution("NORMAL"),
      tloop_max_stagnant_steps = 5L,
      parallel_rnd_experiments = FALSE,
      use_memory_mapping       = FALSE
    )

    results[[solver_entry$name]] <- lapply(TFDR_VALUES, function(tfdr) {
      .run_null_cell(ctrl, tfdr, num_MC, sprintf("tFDR=%.3f [%s]", tfdr, solver_entry$name))
    })
  }

  .save_results_12(solvers, results, num_MC, paste0(FILE_STEM, solver_file_suffix()))
}


# ==============================================================================
# Main
# ==============================================================================

trx_12_global_null(NUM_MC)
cat("\ndemo_trex_12_mc_sim_global_null.R complete.\n")

# All results are written: the cell cache of a stopped run is no longer needed.
cell_cache_done()
