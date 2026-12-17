// ==============================================================================
// demo_trex_15_mc_sim_noise_types.cpp
// ==============================================================================
/**
 * @file demo_trex_15_mc_sim_noise_types.cpp
 *
 * @brief Monte Carlo simulation of the classical T-Rex selector under three
 *        noise types: Gaussian, Student t with 3 degrees of freedom and AR(1).
 *
 * @details The scenario of demo 02 (n = 300, p = 1,000, the fixed support of
 *  s = 10 unit coefficients drawn with std::mt19937(24), Normal predictors
 *  redrawn per trial, tFDR = 0.1, SNR in {0.1, 0.5, 1, 2, 5}) with three noise
 *  policies of datagen::SyntheticData:
 *   - gaussian: noise_policy::Normal()
 *   - t3:       noise_policy::StudentT(3.0), scaled to unit variance
 *   - ar1:      noise_policy::AR1(0.5) over the observations, stationary start,
 *               innovations scaled so the marginal variance is the noise variance
 *  The SNR fixes the noise variance through the marginal variance, so the
 *  three noise types share the noise level of a data set. Demo 02 is the
 *  Gaussian reference.
 *
 *  Selector as in demo 02: K = 20, max_dummy_multiplier = 10, Normal dummies,
 *  STANDARD L-loop, use_max_T_stop, stagnation stop with a window of 7.
 *  Solvers TLARS, TOMP and TAFS_rho_0.3 (TREX_SOLVERS selects a subset).
 *
 *  Seeds: trial m of SNR index i uses the data seed 24 + 1000 * i + m for every
 *  noise type and solver, so the noise types share X and the signal of a trial
 *  (the Gaussian cells draw the data sets of demo 02). The selector is seeded
 *  with the same trial seed, so every cell is reproducible.
 *
 *  Output (simulation_results/data/): demo_trex_15_mc_sim_noise_types.txt (one
 *  block per solver, an FDR and a TPR row per noise type) and the tidy CSV
 *  demo_trex_15_mc_sim_noise_types.csv with the columns
 *  solver, noise, metric, snr, value. Every finished cell is cached.
 */
// ==============================================================================

// std includes
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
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
namespace noisegen     = trex::utils::datageneration::noisegen;

// T-Rex types
using trex::trex_selector_methods::ad::trex_core::TRexControl;
using trex::trex_selector_methods::ad::trex_core::LLoopStrategy;


// ==============================================================================
// Simulation settings
// ==============================================================================

static constexpr Eigen::Index N_OBS       = 300;    // observations
static constexpr Eigen::Index P_VARS      = 1'000;  // predictors
static constexpr std::size_t  S_TRUE      = 10;     // true support cardinality
static constexpr double       TFDR        = 0.1;    // target FDR
static constexpr unsigned     SEED_OFFSET = 24u;    // as demo 02

static const std::vector<double>      SNR_VALUES   = {0.1, 0.5, 1.0, 2.0, 5.0};
static const std::vector<std::string> NOISE_TYPES  = {"gaussian", "t3", "ar1"};
static const std::vector<std::string> SOLVER_NAMES = {"TLARS", "TOMP", "TAFS_rho_0.3"};
static const std::string              FILE_STEM    = "demo_trex_15_mc_sim_noise_types";


// ==============================================================================
// Configuration helpers
// ==============================================================================

/** @brief T-Rex control of demo 02 for one base solver. */
static TRexControl make_trex_control(const DemoSolverInfo& solver) {
    TRexControl ctrl;
    ctrl.K                           = 20;
    ctrl.max_dummy_multiplier        = 10;
    ctrl.use_max_T_stop              = true;
    ctrl.dummy_distribution          = dummygen::DummyDistribution::normal();
    ctrl.lloop_strategy              = LLoopStrategy::STANDARD;
    ctrl.tloop_stagnation_stop       = true;
    ctrl.tloop_max_stagnant_steps    = 7;
    ctrl.parallel_rnd_experiments    = false;
    ctrl.opt_thresh                  = 0.75;
    ctrl.use_memory_mapping          = false;
    ctrl.solver_type                 = solver.solver_type;
    ctrl.solver_params.lambda2       = solver.lambda2;
    ctrl.solver_params.rho_afs       = solver.rho_afs;
    ctrl.solver_params.ncgmp_variant = solver.ncgmp_variant;
    return ctrl;
}

/** @brief The solvers of this demo from the suite's list, filtered by TREX_SOLVERS. */
static std::vector<DemoSolverInfo> make_solvers() {
    std::vector<DemoSolverInfo> out;
    for (const auto& solver : make_default_solvers_to_test())
        for (const auto& name : SOLVER_NAMES)
            if (solver.solver_name == name) out.push_back(solver);
    return selected_solvers(out);
}

/** @brief Fixed support of demo 02: 10 distinct indices drawn with std::mt19937(24). */
static std::vector<std::size_t> make_true_support() {
    std::mt19937 rng(SEED_OFFSET);
    std::uniform_int_distribution<std::size_t> uniform_dist(0, P_VARS - 1);
    std::unordered_set<std::size_t> support_set;
    while (support_set.size() < S_TRUE) support_set.insert(uniform_dist(rng));
    return {support_set.begin(), support_set.end()};
}

/**
 * @brief Data factory of one noise type and SNR: new X per trial, fixed support.
 *
 * @param noise    "gaussian", "t3" or "ar1".
 * @param snr      var(X beta) / sigma^2, sigma^2 the marginal noise variance.
 * @param support  True support (shared by all trials).
 */
static TrexDGPFactory make_data_factory(const std::string& noise, double snr,
                                        const std::vector<std::size_t>& support)
{
    return [noise, snr, support](unsigned seed) -> TrexDGPData {
        const std::vector<double> coefs(S_TRUE, 1.0);
        const auto draw = [&](const auto& noise_policy) {
            datagen::SyntheticData data(N_OBS, P_VARS, support, coefs, snr,
                                        static_cast<int>(seed),
                                        datagen::predictor_policy::Normal(), noise_policy);
            return TrexDGPData{std::move(data.get_X()), std::move(data.get_y()), support};
        };
        if (noise == "t3")  return draw(noisegen::noise_policy::StudentT(3.0));
        if (noise == "ar1") return draw(noisegen::noise_policy::AR1(0.5));
        return draw(noisegen::noise_policy::Normal());
    };
}


// ==============================================================================
// Output: per-solver table (console + .txt) and tidy CSV
// ==============================================================================

/** @brief Results of one solver: [noise][snr]. */
using NoiseResults = std::vector<std::vector<TrexGridPointResult>>;

/** @brief Print the per-solver tables and write the .txt and .csv files. */
static void save_results(const std::vector<DemoSolverInfo>&         solvers,
                         const std::map<std::string, NoiseResults>&  results,
                         std::size_t                                 num_MC)
{
    const std::string folder = DEMO_OUTPUT_DIR;
    std::filesystem::create_directories(folder);
    const std::string stem = FILE_STEM + trex_solver_filter::file_suffix();

    std::ofstream txt(folder + stem + ".txt");
    const auto print_dual = [&](const std::string& text) {
        std::cout << text;
        if (txt.is_open()) txt << text;
    };

    // Header ending with the dashed rule (merge_result_files.py reads this layout)
    constexpr int indent_w = 2, metric_w = 23, col_w = 10;
    std::ostringstream os;
    os << "\n" << std::string(78, '=') << "\n"
       << "=== T-Rex FDR / TPR by noise type (mean over " << num_MC << " Monte Carlo trials) ===\n"
       << "    n = " << N_OBS << ", p = " << P_VARS << ", s = " << S_TRUE << ", tFDR = " << TFDR
       << ", K = 20, STANDARD L-loop, Normal dummies\n"
       << std::string(78, '=') << "\n\n"
       << std::string(indent_w, ' ') << std::left << std::setw(metric_w) << "SNR";
    for (const double snr : SNR_VALUES)
        os << std::right << std::fixed << std::setprecision(2) << std::setw(col_w) << snr;
    os << "\n" << std::string(indent_w + metric_w + col_w * SNR_VALUES.size(), '-') << "\n";

    for (const auto& solver : solvers) {
        const auto& res = results.at(solver.solver_name);
        os << "\n" << solver.solver_name << "\n";
        for (std::size_t ni = 0; ni < NOISE_TYPES.size(); ++ni) {
            for (const bool fdr : {true, false}) {
                os << std::string(indent_w, ' ') << std::left << std::setw(metric_w)
                   << (std::string(fdr ? "FDR " : "TPR ") + NOISE_TYPES[ni]);
                for (const auto& cell : res[ni])
                    os << std::right << std::fixed << std::setprecision(4) << std::setw(col_w)
                       << (fdr ? cell.avg_fdr : cell.avg_tpr);
                os << "\n";
            }
        }
    }
    os << "\n";
    print_dual(os.str());
    if (txt.is_open())
        std::cout << "[Info] TXT saved to: " << folder + stem + ".txt\n";

    std::ofstream csv(folder + stem + ".csv");
    if (!csv.is_open()) {
        std::cout << "[Warning] Could not open CSV file: " << folder + stem + ".csv\n";
        return;
    }
    csv << "solver,noise,metric,snr,value\n" << std::fixed << std::setprecision(6);
    for (const auto& solver : solvers) {
        const auto& res = results.at(solver.solver_name);
        for (std::size_t ni = 0; ni < NOISE_TYPES.size(); ++ni) {
            for (std::size_t si = 0; si < SNR_VALUES.size(); ++si) {
                const std::string key = solver.solver_name + "," + NOISE_TYPES[ni] + ",";
                csv << key << "FDR," << SNR_VALUES[si] << "," << res[ni][si].avg_fdr << "\n"
                    << key << "TPR," << SNR_VALUES[si] << "," << res[ni][si].avg_tpr << "\n";
            }
        }
    }
    std::cout << "[Info] CSV saved to: " << folder + stem + ".csv\n\n";
}


// ==============================================================================
// Monte Carlo simulation — noise types over the SNR sweep
// ==============================================================================

/** @brief Run the noise type x SNR grid for every selected solver. */
static void demo_TRexSelector_noise_types(std::size_t num_MC)
{
    cdiagnostics::print_section_header(
        "Demo: T-Rex Selector MC — noise types (Gaussian, t(3), AR(1))  |  TLARS / TOMP / TAFS");
    std::cout << "n = " << N_OBS << ", p = " << P_VARS << ", s = " << S_TRUE
              << ", tFDR = " << TFDR << ", num_MC = " << num_MC << "  [new X per trial]\n";

    const std::vector<std::size_t> true_support = make_true_support();
    std::cout << "True support (cardinality " << S_TRUE << "): ";
    for (const auto idx : true_support) std::cout << idx << " ";
    std::cout << "\n\n";

    const std::vector<DemoSolverInfo> solvers = make_solvers();
    std::map<std::string, NoiseResults> results;

    for (const auto& solver : solvers) {
        std::cout << "===================================================\n"
                  << "Solver: " << solver.solver_name << "\n"
                  << "===================================================\n\n";
        const TRexControl ctrl = make_trex_control(solver);
        auto& res = results[solver.solver_name];
        res.assign(NOISE_TYPES.size(), std::vector<TrexGridPointResult>(SNR_VALUES.size()));

        for (std::size_t ni = 0; ni < NOISE_TYPES.size(); ++ni) {
            std::cout << "Noise: " << NOISE_TYPES[ni] << "\n";
            for (std::size_t si = 0; si < SNR_VALUES.size(); ++si) {
                const double snr = SNR_VALUES[si];
                std::cout << "SNR = " << std::fixed << std::setprecision(1) << snr << "\n";

                std::ostringstream lbl;
                lbl << "SNR=" << std::fixed << std::setprecision(2) << snr
                    << " noise=" << NOISE_TYPES[ni] << " [" << solver.solver_name << "]";
                const unsigned base_seed = SEED_OFFSET + static_cast<unsigned>(si) * 1000u;
                res[ni][si] = run_mc_trials_trex(num_MC, lbl.str(),
                                                 make_data_factory(NOISE_TYPES[ni], snr, true_support),
                                                 TFDR, ctrl, base_seed, /*seeded_selector=*/true);
            }
        }
        std::cout << "\n";
    }

    save_results(solvers, results, num_MC);
}


// ==============================================================================
// Main
// ==============================================================================

int main() {

    std::cout.setf(std::ios::unitbuf);
    omp_set_num_threads(trex_mc_workers::count());
    std::cout << "Running with " << omp_get_max_threads() << " threads\n\n";

    // 200 trials per cell, TREX_NUM_MC for smoke runs
    demo_TRexSelector_noise_types(num_mc(200));
    return 0;
}
