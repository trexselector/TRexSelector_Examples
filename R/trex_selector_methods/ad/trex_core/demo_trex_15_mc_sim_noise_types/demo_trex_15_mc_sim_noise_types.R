# ==============================================================================
# demo_trex_15_mc_sim_noise_types.R
# ==============================================================================
#
# Classical T-Rex selector demo: Monte Carlo (MC) simulation under three noise
# types, Gaussian, Student t with 3 degrees of freedom and AR(1).
#
# The file mirrors:
# cpp/trex_selector_methods/ad/trex_core/demo_trex_15_mc_sim_noise_types/demo_trex_15_mc_sim_noise_types.cpp
#
# Scenario of demo 02: n = 300, p = 1,000, the fixed support of s = 10 unit
# coefficients drawn with seed 24, Normal predictors redrawn per trial,
# tFDR = 0.1, SNR in {0.1, 0.5, 1, 2, 5}. Noise of unit marginal variance,
# scaled by sigma = sqrt(var(X beta) / SNR):
#  - gaussian: N(0, 1)
#  - t3:       Student t(3) draws times sqrt(1/3)
#  - ar1:      e_1 = z_1, e_i = 0.5 e_(i-1) + sqrt(0.75) z_i, z_i i.i.d. N(0, 1)
# Demo 02 is the Gaussian reference.
#
# Selector as in demo 02: K = 20, max_dummy_multiplier = 10, Normal dummies,
# STANDARD L-loop, use_max_T_stop, stagnation stop with a window of 7.
# Solvers TLARS, TOMP and TAFS_rho_0.3 (TREX_SOLVERS selects a subset).
#
# Seeds: trial m of SNR index i uses the data seed 24 + 1000 * (i - 1) + m - 1
# for every noise type and solver. X is drawn first after set.seed(seed) and
# the noise continues that stream, so the noise types share X and the signal
# of a trial and the Gaussian cells draw the data sets of demo 02. The
# selector is seeded with the same trial seed, so every cell is reproducible.
#
# Output (simulation_results/data/): demo_trex_15_mc_sim_noise_types.txt (one
# block per solver, an FDR and a TPR row per noise type) and the tidy CSV
# demo_trex_15_mc_sim_noise_types.csv with the columns
# solver, noise, metric, snr, value. Every finished cell is cached.
#
# Command line: Rscript demo_trex_15_mc_sim_noise_types.R [workers]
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

OUT_DIR   <- file.path(this_dir_, "simulation_results", "data")
FILE_STEM <- "demo_trex_15_mc_sim_noise_types"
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
S_TRUE      <- 10L
TFDR        <- 0.1
SEED_OFFSET <- 24L  # as demo 02
AR1_RHO     <- 0.5

SNR_VALUES   <- c(0.1, 0.5, 1.0, 2.0, 5.0)
NOISE_TYPES  <- c("gaussian", "t3", "ar1")
SOLVER_NAMES <- c("TLARS", "TOMP", "TAFS_rho_0.3")

# Selector control of demo 02, every option explicit (C++ reference)
BASE_CTRL <- list(
  K                        = 20L,
  max_dummy_multiplier     = 10L,
  use_max_T_stop           = TRUE,
  lloop_strategy           = "STANDARD",
  dummy_distribution       = trex_dummy_distribution("NORMAL"),
  tloop_stagnation_stop    = TRUE,
  tloop_max_stagnant_steps = 7L,
  opt_thresh               = 0.75,
  parallel_rnd_experiments = FALSE,
  use_memory_mapping       = FALSE
)


# ==============================================================================
# Data generation
# ==============================================================================

#' Unit-variance noise of one type, drawn from the current RNG stream.
#'
#' @param noise "gaussian", "t3" (t(3) draws times sqrt(1/3)) or "ar1"
#'              (coefficient AR1_RHO, stationary start).
#' @param n     Number of observations.
#' @return Numeric vector of length n.
draw_noise <- function(noise, n) {
  if (noise == "t3") return(stats::rt(n, df = 3) * sqrt(1 / 3))
  z <- stats::rnorm(n)
  if (noise == "ar1") {
    innovations <- c(z[1L], sqrt(1 - AR1_RHO^2) * z[-1L])
    return(as.numeric(stats::filter(innovations, AR1_RHO, method = "recursive")))
  }
  z
}

#' Data of one trial: X with i.i.d. N(0, 1) entries and y = X beta + sigma e.
#'
#' sigma^2 = var(X beta) / snr with the n - 1 denominator, as dgp_gauss_snr(),
#' whose Gaussian draws this repeats.
#'
#' @param snr     Signal-to-noise ratio.
#' @param noise   Noise type, see draw_noise().
#' @param support 1-based true support (unit coefficients).
#' @param seed    Data seed of the trial.
#' @return List with X, y and true_support.
make_noise_data <- function(snr, noise, support, seed) {
  set.seed(seed)
  X <- matrix(stats::rnorm(N_OBS * P_VARS), nrow = N_OBS, ncol = P_VARS)
  signal <- drop(X[, support] %*% rep(1.0, length(support)))
  sigma <- sqrt(stats::var(signal) / snr)
  list(X = X, y = signal + sigma * draw_noise(noise, N_OBS), true_support = support)
}


# ==============================================================================
# Output: per-solver table (console + .txt) and tidy CSV
# ==============================================================================

#' Print the per-solver tables and write the .txt and .csv files.
#'
#' @param solvers Solver descriptors (row order).
#' @param results results[[solver_name]][[ni]][[si]] is the .run_mc_trex()
#'                list of one cell.
#' @param num_MC  Trials per cell.
.save_results_15 <- function(solvers, results, num_MC) {
  stem <- paste0(FILE_STEM, solver_file_suffix())
  # Header ending with the dashed rule (merge_result_files.py reads this layout)
  lines <- c(
    "",
    strrep("=", 78L),
    sprintf("=== T-Rex FDR / TPR by noise type (mean over %d Monte Carlo trials) ===", num_MC),
    sprintf("    n = %d, p = %d, s = %d, tFDR = %g, K = 20, STANDARD L-loop, Normal dummies",
            N_OBS, P_VARS, S_TRUE, TFDR),
    strrep("=", 78L),
    "",
    paste0(sprintf("  %-23s", "SNR"), paste(sprintf("%10.2f", SNR_VALUES), collapse = "")),
    strrep("-", 25L + 10L * length(SNR_VALUES))
  )
  for (solver in solvers) {
    res <- results[[solver$name]]
    lines <- c(lines, "", solver$name)
    for (ni in seq_along(NOISE_TYPES)) {
      for (metric in c("FDR", "TPR")) {
        vals <- vapply(res[[ni]], function(cell) cell[[paste0("mean_", metric)]], 0.0)
        lines <- c(lines, paste0(sprintf("  %-23s", paste(metric, NOISE_TYPES[[ni]])),
                                 paste(sprintf("%10.4f", vals), collapse = "")))
      }
    }
  }
  text <- paste0(paste(lines, collapse = "\n"), "\n\n")
  cat(text)

  txt_path <- file.path(OUT_DIR, paste0(stem, ".txt"))
  writeLines(text, txt_path, sep = "")
  cat(sprintf("[Info] TXT saved to: %s\n", txt_path))

  rows <- character(0)
  for (solver in solvers) {
    res <- results[[solver$name]]
    for (ni in seq_along(NOISE_TYPES)) {
      for (si in seq_along(SNR_VALUES)) {
        cell <- res[[ni]][[si]]
        key <- sprintf("%s,%s,", solver$name, NOISE_TYPES[[ni]])
        rows <- c(rows,
                  sprintf("%sFDR,%.6f,%.6f", key, SNR_VALUES[[si]], cell$mean_FDR),
                  sprintf("%sTPR,%.6f,%.6f", key, SNR_VALUES[[si]], cell$mean_TPR))
      }
    }
  }
  csv_path <- file.path(OUT_DIR, paste0(stem, ".csv"))
  writeLines(c("solver,noise,metric,snr,value", rows), csv_path)
  cat(sprintf("[Info] CSV saved to: %s\n\n", csv_path))
}


# ==============================================================================
# MC simulation — noise types over the SNR sweep
# ==============================================================================

#' Run the noise type x SNR grid for every selected solver.
#'
#' @param num_MC Trials per cell.
trx_15_noise_types <- function(num_MC = NUM_MC) {

  cat("\n", strrep("=", 70L), "\n", sep = "")
  cat("MC Simulation — noise types (Gaussian, t(3), AR(1))  |  TLARS / TOMP / TAFS\n")
  cat(sprintf("n = %d,  p = %d,  s = %d,  tFDR = %g,  num_MC = %d  [new X per trial]\n",
              N_OBS, P_VARS, S_TRUE, TFDR, num_MC))

  # Fixed support of demo 02, shared by all trials, noise types and solvers
  true_support <- make_support_random(S_TRUE, P_VARS, seed = SEED_OFFSET)
  cat(sprintf("True support (cardinality %d): {%s}\n\n",
              S_TRUE, paste(true_support, collapse = ", ")))

  # TREX_SOLVERS selects a subset (mc_runtime.R), its tables get a suffix
  solvers <- .selected_solvers(Filter(function(s) s$name %in% SOLVER_NAMES, SOLVERS_DEFAULT))

  results <- list()
  for (solver in solvers) {
    cat(sprintf("%s\nSolver: %s\n%s\n", strrep("=", 60L), solver$name, strrep("=", 60L)))
    ctrl <- .make_trex_ctrl(solver, BASE_CTRL)
    res <- vector("list", length(NOISE_TYPES))
    for (ni in seq_along(NOISE_TYPES)) {
      noise <- NOISE_TYPES[[ni]]
      cat(sprintf("Noise: %s\n", noise))
      res[[ni]] <- lapply(seq_along(SNR_VALUES), function(si) {
        snr <- SNR_VALUES[[si]]
        make_data <- function(mc, trial_seed) make_noise_data(snr, noise, true_support, trial_seed)
        lbl <- sprintf("SNR=%.2f noise=%s [%s]", snr, noise, solver$name)
        .run_mc_trex(make_data, ctrl, TFDR, SEED_OFFSET + (si - 1L) * 1000L, num_MC, num_cores,
                     label = lbl, seeded_selector = TRUE)
      })
    }
    results[[solver$name]] <- res
    cat("\n")
  }

  .save_results_15(solvers, results, num_MC)
}


# ==============================================================================
# Main
# ==============================================================================

trx_15_noise_types(NUM_MC)
cat("\ndemo_trex_15_mc_sim_noise_types.R complete.\n")

# All results are written: the cell cache of a stopped run is no longer needed.
cell_cache_done()
