# ==============================================================================
# demo_trex_13_mc_sim_fixed_design.R
# ==============================================================================
#
# Classical T-Rex selector demo: Monte Carlo simulation on one fixed design.
# X is drawn once and kept, only the noise varies per trial.
#
# Mirrors:
# cpp/trex_selector_methods/ad/trex_core/demo_trex_13_mc_sim_fixed_design/demo_trex_13_mc_sim_fixed_design.cpp
#
# Demo 02 draws a new X in every trial, so its FDR and TPR average over designs
# and noise. Here every trial draws X from the same seed X_SEED, so all trials
# see the same matrix, the same signal X beta and, per SNR, the same noise level
# sigma^2 = var(X beta) / SNR (dgp_gauss_snr's calibration). Only the noise draw
# and the dummies of the selector change, and the FDR and TPR are those of this
# one design.
#
# Data and selector as in demo 02: n = 300, p = 1,000, s = 10 unit coefficients
# on demo 02's support (make_support_random(s, p, seed = 24)), Normal predictors
# and noise, SNR in {0.1, 0.5, 1, 2, 5}, tFDR = 0.1, K = 20,
# max_dummy_multiplier = 10, Normal dummies, STANDARD L-loop, use_max_T_stop,
# stagnation stop with window 7, opt_thresh = 0.75. Solvers TLARS, TOMP and
# TAFS (rho_afs = 0.3), TREX_SOLVERS selects a subset. num_MC = 200 trials per
# cell, TREX_NUM_MC overrides it.
#
# Seeds: X comes from set.seed(X_SEED = 700024) in every trial. Trial mc at SNR
# index i (both 1-based) uses the data seed 24 + 1000 * (i - 1) + mc - 1 for its
# noise (demo 02's seeds) and seeds the selector with it, so every cell is
# reproducible.
#
# Output (simulation_results/data/): the console table in
# demo_trex_13_mc_sim_fixed_design_trex_results_n300_p1000_stagnation_window_7.txt
# and the tidy CSV of the same stem with the columns solver, metric, snr, value
# (metrics FDR and TPR). Every finished cell is cached, so a stopped run resumes.
#
# Command line: Rscript demo_trex_13_mc_sim_fixed_design.R [workers]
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
source(file.path(this_dir_, "..", "..", "..", "support_generators.R"))
source(file.path(this_dir_, "..", "..", "..", "simulation_utils.R"))
source(file.path(this_dir_, "..", "trex_sim_utils.R"))


# ==============================================================================
# Global Simulation Parameters
# ==============================================================================
OUT_DIR <- file.path(this_dir_, "simulation_results", "data")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

# Worker processes: first CLI argument, else TREX_NUM_WORKERS, else 8 (0 = all).
num_cores <- local({
  a <- suppressWarnings(as.integer(commandArgs(trailingOnly = TRUE)[1L]))
  if (is.na(a)) a <- suppressWarnings(as.integer(Sys.getenv("TREX_NUM_WORKERS", "8")))
  if (is.na(a)) 8L else if (a < 1L) parallel::detectCores() else a
})
NUM_MC <- .resolve_num_mc(200L)  # TREX_NUM_MC for smoke runs

N_OBS          <- 300L
P_VARS         <- 1000L
S_TRUE         <- 10L
SEED_OFFSET    <- 24L      # data seeds as demo 02
X_SEED         <- 700024L  # the fixed design
STAGNANT_STEPS <- 7L
TFDR           <- 0.1
SNR_VALUES     <- c(0.1, 0.5, 1.0, 2.0, 5.0)

# Demo 02 configuration, every option explicit (C++ reference)
BASE_CTRL <- list(
  K                        = 20L,
  max_dummy_multiplier     = 10L,
  use_max_T_stop           = TRUE,
  dummy_distribution       = trex_dummy_distribution("NORMAL"),
  lloop_strategy           = "STANDARD",
  tloop_stagnation_stop    = TRUE,
  tloop_max_stagnant_steps = STAGNANT_STEPS,
  parallel_rnd_experiments = FALSE,
  opt_thresh               = 0.75,
  use_memory_mapping       = FALSE
)


# ==============================================================================
# Data: the fixed design and the noise of one trial
# ==============================================================================

#' The fixed design: i.i.d. N(0, 1) entries from X_SEED, the same matrix at every call.
fixed_design <- function() {
  set.seed(X_SEED)
  matrix(stats::rnorm(N_OBS * P_VARS), nrow = N_OBS, ncol = P_VARS)
}

#' Noise sd of dgp_gauss_snr(): sqrt(var(X beta) / snr) with unit coefficients.
noise_sd <- function(X, support, snr) {
  sqrt(stats::var(rowSums(X[, support, drop = FALSE])) / snr)
}

#' Data factory of one SNR for .run_mc_trex(): the fixed X, new noise from the trial seed.
make_data_factory <- function(snr, support) {
  function(mc, trial_seed) {
    X <- fixed_design()
    set.seed(trial_seed)
    noise <- stats::rnorm(N_OBS)
    y <- rowSums(X[, support, drop = FALSE]) + noise_sd(X, support, snr) * noise
    list(X = X, y = y, true_support = support)
  }
}


# ==============================================================================
# Output: console table (.txt) and tidy CSV
# ==============================================================================

#' Write the console table to <stem>.txt and the solver,metric,snr,value CSV to <stem>.csv.
save_results <- function(stem, num_MC, fdr_mat, tpr_mat) {
  txt_path <- file.path(OUT_DIR, paste0(stem, ".txt"))
  con <- file(txt_path, open = "wt")
  sink(con, split = TRUE)
  .print_solver_table(rownames(fdr_mat), SNR_VALUES, fdr_mat, tpr_mat, num_MC = num_MC)
  sink()
  close(con)
  cat(sprintf("[Info] Results saved to:     %s\n", txt_path))

  csv_path <- file.path(OUT_DIR, paste0(stem, ".csv"))
  rows <- "solver,metric,snr,value"
  for (i in seq_len(nrow(fdr_mat))) {
    for (j in seq_along(SNR_VALUES)) {
      rows <- c(rows,
                sprintf("%s,FDR,%.6f,%.6f", rownames(fdr_mat)[i], SNR_VALUES[j], fdr_mat[i, j]),
                sprintf("%s,TPR,%.6f,%.6f", rownames(fdr_mat)[i], SNR_VALUES[j], tpr_mat[i, j]))
    }
  }
  writeLines(rows, csv_path)
  cat(sprintf("[Info] CSV results saved to: %s\n", csv_path))
}


# ==============================================================================
# MC simulation — one fixed design
# ==============================================================================

trx_13_mc_sim_fixed_design <- function(num_MC = NUM_MC) {

  cat("\n", strrep("=", 70L), "\n", sep = "")
  cat("MC Simulation — one fixed design  |  TLARS / TOMP / TAFS\n")
  cat(sprintf("n = %d,  p = %d,  s = %d,  num_MC = %d  [X fixed, X_SEED = %d]\n",
              N_OBS, P_VARS, S_TRUE, num_MC, X_SEED))

  true_support <- make_support_random(S_TRUE, P_VARS, seed = 24L)
  cat(sprintf("True support (cardinality %d): {%s}\n", S_TRUE, paste(true_support, collapse = ", ")))
  X <- fixed_design()
  cat(sprintf("Noise sd per SNR (the same in every trial): %s\n\n",
              paste(sprintf(" %.1f: %.4f", SNR_VALUES, noise_sd(X, true_support, SNR_VALUES)), collapse = " ")))

  # TLARS, TOMP and TAFS_rho_0.3 of demo 02's list; TREX_SOLVERS selects a subset
  solvers <- .selected_solvers(Filter(function(s) s$name %in% c("TLARS", "TOMP", "TAFS_rho_0.3"),
                                      SOLVERS_DEFAULT))
  fdr_mat <- matrix(0.0, nrow = length(solvers), ncol = length(SNR_VALUES))
  tpr_mat <- matrix(0.0, nrow = length(solvers), ncol = length(SNR_VALUES))
  rownames(fdr_mat) <- rownames(tpr_mat) <- vapply(solvers, `[[`, "", "name")

  for (si in seq_along(solvers)) {
    solver <- solvers[[si]]
    ctrl   <- .make_trex_ctrl(solver, BASE_CTRL)
    cat(sprintf("Solver: %s\n", solver$name))
    for (j in seq_along(SNR_VALUES)) {
      snr    <- SNR_VALUES[[j]]
      lbl    <- sprintf("SNR=%.2f [%s]", snr, solver$name)
      result <- .run_mc_trex(make_data_factory(snr, true_support), ctrl, TFDR,
                             SEED_OFFSET + (j - 1L) * 1000L, num_MC, num_cores,
                             label = lbl, seeded_selector = TRUE)
      fdr_mat[si, j] <- result$mean_FDR
      tpr_mat[si, j] <- result$mean_TPR
    }
    cat("\n")
  }

  stem <- sprintf("demo_trex_13_mc_sim_fixed_design_trex_results_n%d_p%d_stagnation_window_%d%s",
                  N_OBS, P_VARS, STAGNANT_STEPS, solver_file_suffix())
  save_results(stem, num_MC, fdr_mat, tpr_mat)
}


# ==============================================================================
# Main
# ==============================================================================

cat(sprintf("Running with %d workers\n", num_cores))
trx_13_mc_sim_fixed_design(NUM_MC)
cat("\ndemo_trex_13_mc_sim_fixed_design.R complete.\n")

# All results are written: the cell cache of a stopped run is no longer needed.
cell_cache_done()
