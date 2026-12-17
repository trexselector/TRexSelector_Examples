// ==============================================================================
// demo_trex_13_mc_sim_fixed_design.cpp
// ==============================================================================
/**
 * @file demo_trex_13_mc_sim_fixed_design.cpp
 *
 * @brief Monte Carlo simulation of the classical T-Rex selector on one fixed
 *        design: X is drawn once and kept, only the noise varies per trial.
 *
 * @details Demo 02 draws a new X in every trial, so its FDR and TPR average
 *  over designs and noise. Here every trial draws X from the same seed
 *  X_SEED, so all trials see the same matrix, the same signal X beta and, per
 *  SNR, the same noise level sigma^2 = var(X beta) / SNR. Only the noise draw
 *  and the dummies of the selector change, and the FDR and TPR are those of
 *  this one design.
 *
 *  Data and selector as in demo 02: n = 300, p = 1,000, s = 10 unit
 *  coefficients on demo 02's support (drawn once with std::mt19937(24)),
 *  Normal predictors and noise, SNR in {0.1, 0.5, 1, 2, 5}, tFDR = 0.1,
 *  K = 20, max_dummy_multiplier = 10, Normal dummies, STANDARD L-loop,
 *  use_max_T_stop, stagnation stop with window 7, opt_thresh = 0.75.
 *  Solvers TLARS, TOMP and TAFS (rho_afs = 0.3), TREX_SOLVERS selects a
 *  subset. num_MC = 200 trials per cell, TREX_NUM_MC overrides it.
 *
 *  Seeds: X comes from X_SEED = 700,024 in every trial. Trial mc at SNR
 *  index i uses the data seed 24 + 1000 * i + mc for its noise (demo 02's
 *  seeds) and seeds the selector with it, so every cell is reproducible.
 *
 *  Output (simulation_results/data/): the console table in
 *  demo_trex_13_mc_sim_fixed_design_trex_results_n300_p1000_stagnation_window_7.txt
 *  and the tidy CSV of the same stem with the columns solver, metric, snr,
 *  value (metrics FDR and TPR). Every finished cell is cached, so a stopped
 *  run resumes.
 */
// ==============================================================================

// std includes
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// OpenMP compatibility layer
#include <utils/openmp/utils_openmp.hpp>

// T-Rex Selector includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/eval_metrics/utils_eval_cdiagnostics.hpp>

// Demo utilities
#include "trex_sim_utils.hpp"
using namespace trex_sim;


// ==============================================================================
// Namespace aliases
// ==============================================================================

namespace cdiagnostics = trex::utils::eval::cdiagnostics;
namespace datagen      = trex::utils::datageneration::datagen;
namespace dummygen     = trex::utils::datageneration::dummygen;

// T-Rex types
using trex::trex_selector_methods::ad::trex_core::TRexControl;
using trex::trex_selector_methods::ad::trex_core::LLoopStrategy;


// ==============================================================================
// Simulation settings
// ==============================================================================

static constexpr Eigen::Index N_OBS          = 300;      // observations
static constexpr Eigen::Index P_VARS         = 1'000;    // predictors
static constexpr std::size_t  S_TRUE         = 10;       // true support cardinality
static constexpr std::size_t  NUM_MC         = 200;      // trials per cell (default)
static constexpr unsigned     SEED_OFFSET    = 24u;      // data seeds as demo 02
static constexpr int          X_SEED         = 700'024;  // the fixed design
static constexpr std::size_t  STAGNANT_STEPS = 7;        // stagnation window as demo 02
static constexpr double       TFDR           = 0.1;

static const std::vector<double> SNR_VALUES = {0.1, 0.5, 1.0, 2.0, 5.0};


// ==============================================================================
// Configuration helpers
// ==============================================================================

/** @brief T-Rex control of one base solver (demo 02 configuration). */
static TRexControl make_trex_control(const DemoSolverInfo& solver) {
    TRexControl ctrl;
    ctrl.solver_type              = solver.solver_type;
    ctrl.solver_params.lambda2    = solver.lambda2;
    ctrl.solver_params.rho_afs    = solver.rho_afs;
    ctrl.K                        = 20;
    ctrl.max_dummy_multiplier     = 10;
    ctrl.use_max_T_stop           = true;
    ctrl.dummy_distribution       = dummygen::DummyDistribution::normal();
    ctrl.lloop_strategy           = LLoopStrategy::STANDARD;
    ctrl.tloop_stagnation_stop    = true;
    ctrl.tloop_max_stagnant_steps = STAGNANT_STEPS;
    ctrl.parallel_rnd_experiments = false;
    ctrl.opt_thresh               = 0.75;
    ctrl.use_memory_mapping       = false;
    return ctrl;
}

/** @brief TLARS, TOMP and TAFS_rho_0.3 of demo 02's list, filtered by TREX_SOLVERS. */
static std::vector<DemoSolverInfo> make_solvers() {
    std::vector<DemoSolverInfo> solvers;
    for (const auto& solver : make_default_solvers_to_test()) {
        const auto& name = solver.solver_name;
        if (name == "TLARS" || name == "TOMP" || name == "TAFS_rho_0.3") solvers.push_back(solver);
    }
    return selected_solvers(solvers);
}

/** @brief Demo 02's support: S_TRUE distinct indices drawn with std::mt19937(24), sorted. */
static std::vector<std::size_t> make_true_support() {
    std::mt19937 rng(24);
    std::uniform_int_distribution<std::size_t> uniform_dist(0, static_cast<std::size_t>(P_VARS) - 1);
    std::unordered_set<std::size_t> support_set;
    while (support_set.size() < S_TRUE) support_set.insert(uniform_dist(rng));
    std::vector<std::size_t> support(support_set.begin(), support_set.end());
    std::sort(support.begin(), support.end());
    return support;
}

/** @brief One data set: X from the fixed seed X_SEED, the noise from @p seed. */
static datagen::SyntheticData make_fixed_design_data(const std::vector<std::size_t>& support,
                                                     double snr, unsigned seed) {
    const std::vector<double> coefs(S_TRUE, 1.0);
    return datagen::SyntheticData(N_OBS, P_VARS, /*num_dummies=*/0, support, coefs, snr,
                                  static_cast<int>(seed), /*X_seed=*/X_SEED);
}


// ==============================================================================
// Monte Carlo simulation — one fixed design
// ==============================================================================

/** @brief FDR and TPR over the SNR grid on one fixed design. */
static void demo_TRexSelector_fixed_design(std::size_t num_MC) {

    cdiagnostics::print_section_header(
        "Demo: T-Rex Selector MC — one fixed design  |  TLARS / TOMP / TAFS");
    std::cout << "n = " << N_OBS << ",  p = " << P_VARS << ",  s = " << S_TRUE
              << ",  num_MC = " << num_MC << "  [X fixed, X_seed = " << X_SEED << "]\n";

    const std::vector<std::size_t> true_support = make_true_support();
    std::cout << "True support (cardinality " << S_TRUE << "): ";
    for (const auto idx : true_support) std::cout << idx << " ";
    std::cout << "\n";

    // The noise level depends on X and beta only, so the first trial shows it for all
    std::cout << "Noise sd per SNR (the same in every trial):";
    for (std::size_t si = 0; si < SNR_VALUES.size(); ++si) {
        const unsigned seed = SEED_OFFSET + static_cast<unsigned>(si) * 1000u;
        std::cout << "  " << std::fixed << std::setprecision(1) << SNR_VALUES[si] << ": "
                  << std::setprecision(4)
                  << make_fixed_design_data(true_support, SNR_VALUES[si], seed).get_noise_std();
    }
    std::cout << "\n\n";

    const std::vector<DemoSolverInfo> solvers = make_solvers();
    std::map<std::string, Eigen::VectorXd> fdr_results_map;
    std::map<std::string, Eigen::VectorXd> tpr_results_map;

    for (const auto& solver : solvers) {
        std::cout << "===================================================\n";
        std::cout << "Solver: " << solver.solver_name << "\n";
        std::cout << "===================================================\n\n";

        const TRexControl ctrl = make_trex_control(solver);
        auto& fdr = fdr_results_map[solver.solver_name];
        auto& tpr = tpr_results_map[solver.solver_name];
        fdr.resize(static_cast<Eigen::Index>(SNR_VALUES.size()));
        tpr.resize(static_cast<Eigen::Index>(SNR_VALUES.size()));

        for (std::size_t si = 0; si < SNR_VALUES.size(); ++si) {
            const double snr = SNR_VALUES[si];
            std::cout << "SNR = " << std::fixed << std::setprecision(1) << snr << "\n";

            const auto make_data = [&true_support, snr](unsigned seed) -> TrexDGPData {
                const auto data = make_fixed_design_data(true_support, snr, seed);
                return {data.get_X(), data.get_y(), true_support};
            };

            std::ostringstream lbl;
            lbl << "SNR=" << std::fixed << std::setprecision(2) << snr
                << " [" << solver.solver_name << "]";
            const unsigned base_seed = SEED_OFFSET + static_cast<unsigned>(si) * 1000u;
            const auto result = run_mc_trials_trex(num_MC, lbl.str(), make_data, TFDR, ctrl,
                                                   base_seed, /*seeded_selector=*/true);

            const auto ei = static_cast<Eigen::Index>(si);
            fdr(ei) = result.avg_fdr;
            tpr(ei) = result.avg_tpr;
        }
        std::cout << "\n";
    }

    save_and_print_results(num_MC, static_cast<std::size_t>(N_OBS), static_cast<std::size_t>(P_VARS),
                           STAGNANT_STEPS, SNR_VALUES, solvers, fdr_results_map, tpr_results_map,
                           {}, {},  // L and T are not reported in this demo
                           "demo_trex_13_mc_sim_fixed_design_");
}


// ==============================================================================
// Main
// ==============================================================================

int main() {

    std::cout.setf(std::ios::unitbuf);
    omp_set_num_threads(trex_mc_workers::count());
    std::cout << "Running with " << omp_get_max_threads() << " threads\n\n";

    demo_TRexSelector_fixed_design(num_mc(NUM_MC));
    return 0;
}
