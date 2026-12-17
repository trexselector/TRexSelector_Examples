# ==============================================================================
# demo_trex_14_mc_sim_fixed_designs.R
# ==============================================================================
#
# Classical T-Rex selector demo: Monte Carlo (MC) simulation on ten fixed
# designs, each kept fixed while only the noise varies.
#
# Mirrors:
# cpp/trex_selector_methods/ad/trex_core/demo_trex_14_mc_sim_fixed_designs/demo_trex_14_mc_sim_fixed_designs.cpp
#
# Demo 02 draws a new X in every trial, so its FDR is the FDR averaged over
# random designs. Demo 13 keeps one X. This demo keeps ten designs d = 1..10,
# each drawn from its own X seed in every trial, so every design gets its own
# FDR and TPR. The mean over the designs estimates the random-design FDR of
# demo 02, and the min and max show whether every single design keeps the FDR.
#
# Data and selector as in demos 02 and 13: n = 300, p = 1,000, s = 10 unit
# coefficients on demo 02's support (make_support_random(s, p, seed = 24)),
# Normal predictors and noise, SNR in {0.1, 0.5, 1, 2, 5} with
# SNR = var(X beta) / sigma^2 (n - 1 denominator, as dgp_gauss_snr),
# tFDR = 0.1, K = 20, max_dummy_multiplier = 10, Normal dummies, STANDARD
# L-loop, use_max_T_stop, stagnation stop with window 7, opt_thresh = 0.75.
# Solvers TLARS, TOMP and TAFS (rho_afs = 0.3), TREX_SOLVERS selects a subset.
#
# Seeds: design d draws X after set.seed(700023 + d) in every trial, the X that
# dgp_gauss_snr draws with that seed, so design 1 is demo 13's design. Draw mc
# of design d at SNR index si (all 1-based) draws the noise after
# set.seed(24 + 10000 * (d - 1) + 1000 * (si - 1) + mc - 1) and seeds the
# selector with the same seed, so design 1 repeats demo 13's trials.
#
# Trials: TREX_NUM_MC sets the noise draws per design (default 100), the ten
# designs stay, so one cell (solver, SNR, design) holds TREX_NUM_MC trials.
#
# Output (simulation_results/data/): the table of the mean over the designs
# with min and max in
# demo_trex_14_mc_sim_fixed_designs_trex_results_n300_p1000_stagnation_window_7.txt
# and the tidy CSV of the same stem with the columns solver, design, metric,
# snr, value (FDR and TPR per design). Every finished cell is cached, so a
# stopped run resumes.
#
# Command line: Rscript demo_trex_14_mc_sim_fixed_designs.R [workers]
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
NUM_DRAWS <- .resolve_num_mc(100L)  # TREX_NUM_MC: noise draws per design

N_OBS          <- 300L
P_VARS         <- 1000L
S_TRUE         <- 10L
NUM_DESIGNS    <- 10L
X_SEED_FIRST   <- 700024L  # X seed of design 1 (demo 13's design)
SEED_OFFSET    <- 24L      # noise seeds of design 1 as demos 02 and 13
DESIGN_STRIDE  <- 10000L   # noise-seed offset between designs
STAGNANT_STEPS <- 7L       # stagnation window as demo 02
TFDR           <- 0.1

SNR_VALUES <- c(0.1, 0.5, 1.0, 2.0, 5.0)

# TLARS, TOMP and TAFS_rho_0.3 of demo 02's list
SOLVERS <- Filter(function(s) s$name %in% c("TLARS", "TOMP", "TAFS_rho_0.3"), SOLVERS_DEFAULT)


# ==============================================================================
# Data of one design
# ==============================================================================

#' X of design d (1-based), the same matrix in every call.
.design_X <- function(d) {
  set.seed(X_SEED_FIRST + d - 1L)
  matrix(stats::rnorm(N_OBS * P_VARS), nrow = N_OBS, ncol = P_VARS)
}

#' Data factory of one design and SNR: X from the design's X seed, the noise from the trial seed.
#'
#' @param d       Design (1-based).
#' @param support True support (1-based).
#' @param snr     Signal-to-noise ratio var(X beta) / sigma^2.
#' @return function(mc, trial_seed) -> list(X, y, true_support) for .run_mc_trex().
.make_data_fixed_design <- function(d, support, snr) {
  force(d)
  force(support)
  force(snr)
  function(mc, trial_seed) {
    X <- .design_X(d)
    signal <- rowSums(X[, support])                  # coefficients 1
    sigma  <- sqrt(stats::var(signal) / snr)         # as dgp_gauss_snr
    set.seed(trial_seed)
    list(X = X, y = signal + stats::rnorm(N_OBS, sd = sigma), true_support = support)
  }
}


# ==============================================================================
# Output: summary table (console + .txt) and tidy CSV
# ==============================================================================

#' Mean, min and max of one metric over the designs of one SNR.
.design_summary <- function(cells, key) {
  v <- vapply(cells, function(cell) cell[[key]], 0.0)
  c(mean = mean(v), min = min(v), max = max(v))
}

#' Print the summary table and write the .txt and .csv files.
#'
#' @param solvers   Solver descriptors (row order).
#' @param results   results[[solver_name]][[si]][[d]] is the .run_mc_trex() list of one cell.
#' @param num_draws Noise draws per design.
.save_results_14 <- function(solvers, results, num_draws) {
  stem <- sprintf("demo_trex_14_mc_sim_fixed_designs_trex_results_n%d_p%d_stagnation_window_%d%s",
                  N_OBS, P_VARS, STAGNANT_STEPS, solver_file_suffix())
  metric_w <- 23L
  col_w    <- 10L
  lines <- c(
    "",
    strrep("=", 78L),
    sprintf("=== T-Rex Results over %d fixed designs (%d noise draws each) ===", NUM_DESIGNS, num_draws),
    sprintf("    mean over the designs with min and max, n = %d, p = %d, s = %d, tFDR = %g",
            N_OBS, P_VARS, S_TRUE, TFDR),
    strrep("=", 78L),
    "",
    paste0("  ", formatC("SNR", width = -metric_w),
           paste(formatC(SNR_VALUES, width = col_w, format = "f", digits = 2L), collapse = "")),
    strrep("-", 2L + metric_w + col_w * length(SNR_VALUES))
  )
  for (solver in solvers) {
    res <- results[[solver$name]]
    lines <- c(lines, "", solver$name)
    for (metric in c("FDR", "TPR")) {
      summ <- vapply(res, .design_summary, c(mean = 0.0, min = 0.0, max = 0.0), paste0("mean_", metric))
      for (stat in c("mean", "min", "max")) {
        lines <- c(lines, paste0("  ", formatC(paste(metric, stat), width = -metric_w),
                                 paste(formatC(summ[stat, ], width = col_w, format = "f", digits = 4L),
                                       collapse = "")))
      }
    }
  }
  lines <- c(lines, "")
  text <- paste0(paste(lines, collapse = "\n"), "\n")
  cat(text, "\n", sep = "")

  txt_path <- file.path(OUT_DIR, paste0(stem, ".txt"))
  writeLines(text, txt_path, sep = "")
  cat(sprintf("[Info] TXT saved to: %s\n", txt_path))

  rows <- character(0)
  for (solver in solvers) {
    res <- results[[solver$name]]
    for (d in seq_len(NUM_DESIGNS)) {
      for (si in seq_along(SNR_VALUES)) {
        cell <- res[[si]][[d]]
        rows <- c(rows,
                  sprintf("%s,%d,FDR,%.6f,%.6f", solver$name, d, SNR_VALUES[[si]], cell$mean_FDR),
                  sprintf("%s,%d,TPR,%.6f,%.6f", solver$name, d, SNR_VALUES[[si]], cell$mean_TPR))
      }
    }
  }
  csv_path <- file.path(OUT_DIR, paste0(stem, ".csv"))
  writeLines(c("solver,design,metric,snr,value", rows), csv_path)
  cat(sprintf("[Info] CSV saved to: %s\n\n", csv_path))
}


# ==============================================================================
# MC simulation — ten fixed designs
# ==============================================================================

#' FDR and TPR over the SNR grid on each of the ten fixed designs.
#'
#' @param num_draws Noise draws per design.
trx_14_fixed_designs <- function(num_draws = NUM_DRAWS) {

  cat("\n", strrep("=", 70L), "\n", sep = "")
  cat("MC Simulation — ten fixed designs  |  TLARS / TOMP / TAFS\n")
  cat(sprintf("  n = %d,  p = %d,  s = %d,  designs = %d,  noise draws per design = %d  [X_seed = %d .. %d]\n",
              N_OBS, P_VARS, S_TRUE, NUM_DESIGNS, num_draws, X_SEED_FIRST, X_SEED_FIRST + NUM_DESIGNS - 1L))

  true_support <- make_support_random(S_TRUE, P_VARS, seed = 24L)
  cat(sprintf("  True support (cardinality %d): {%s}\n", S_TRUE, paste(true_support, collapse = ", ")))

  # The noise level depends on X and beta only: sd at SNR r is this value / sqrt(r) in every draw
  sd_1 <- vapply(seq_len(NUM_DESIGNS), function(d) stats::sd(rowSums(.design_X(d)[, true_support])), 0.0)
  cat("  Noise sd at SNR 1 per design:", sprintf(" %d: %.4f", seq_len(NUM_DESIGNS), sd_1), "\n\n")

  # TREX_SOLVERS selects a subset (mc_runtime.R), its tables get a suffix
  solvers <- .selected_solvers(SOLVERS)

  results <- list()
  for (solver_entry in solvers) {
    cat(sprintf("%s\nSolver: %s\n%s\n", strrep("=", 60L), solver_entry$name, strrep("=", 60L)))

    # Demo 02 configuration, every option explicit (C++ reference)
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
      tloop_stagnation_stop    = TRUE,
      tloop_max_stagnant_steps = STAGNANT_STEPS,
      parallel_rnd_experiments = FALSE,
      use_memory_mapping       = FALSE
    )

    res <- vector("list", length(SNR_VALUES))
    for (si in seq_along(SNR_VALUES)) {
      snr <- SNR_VALUES[[si]]
      cat(sprintf("SNR = %.1f\n", snr))
      res[[si]] <- lapply(seq_len(NUM_DESIGNS), function(d) {
        base_seed <- SEED_OFFSET + DESIGN_STRIDE * (d - 1L) + 1000L * (si - 1L)
        lbl <- sprintf("SNR=%.2f design=%d [%s]", snr, d, solver_entry$name)
        .run_mc_trex(.make_data_fixed_design(d, true_support, snr), ctrl, TFDR, base_seed,
                     num_draws, num_cores, label = lbl, seeded_selector = TRUE)
      })
      f <- .design_summary(res[[si]], "mean_FDR")
      t <- .design_summary(res[[si]], "mean_TPR")
      cat(sprintf(paste0("  SNR=%.2f [%s] over %d designs: FDR mean %.3f (min %.3f, max %.3f),  ",
                         "TPR mean %.3f (min %.3f, max %.3f)\n\n"),
                  snr, solver_entry$name, NUM_DESIGNS, f[["mean"]], f[["min"]], f[["max"]],
                  t[["mean"]], t[["min"]], t[["max"]]))
    }
    results[[solver_entry$name]] <- res
  }

  .save_results_14(solvers, results, num_draws)
}


# ==============================================================================
# Main
# ==============================================================================

trx_14_fixed_designs(NUM_DRAWS)
cat("\ndemo_trex_14_mc_sim_fixed_designs.R complete.\n")

# All results are written: the cell cache of a stopped run is no longer needed.
cell_cache_done()
