// ==============================================================================
// demo_trex_12_mc_sim_global_null.cpp
// ==============================================================================
/**
 * @file demo_trex_12_mc_sim_global_null.cpp
 *
 * @brief Monte Carlo simulation of the T-Rex selector under the global null: the
 *        response is pure noise, independent of the predictors.
 *
 * @details With no true variable every selection is false, so the FDR equals the
 *  share of trials that select anything (the family-wise error rate). The demo
 *  sweeps the target FDR for TLARS, TOMP and TAFS and records that share (FDR)
 *  and the mean number of selected variables (NSEL). See README.md.
 */
// ==============================================================================

// std includes
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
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
#include <metrics/metrics.hpp>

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
using trex::trex_selector_methods::ad::trex_core::TRexSelector;
using trex::trex_selector_methods::ad::trex_core::LLoopStrategy;
using trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType;
using trex_cell_cache::Cell;


// ==============================================================================
// Simulation settings
// ==============================================================================

static constexpr Eigen::Index N_OBS        = 300;       // observations
static constexpr Eigen::Index P_VARS       = 1'000;     // predictors, none of them active
static constexpr std::size_t  NUM_MC       = 200;       // trials per cell (default)
static constexpr unsigned     SEED_OFFSET  = 24u;       // as demos 02-09
static constexpr unsigned     Y_SEED_SHIFT = 700'000u;  // seed space of y (support 500,000, coefficients 600,000)

static const std::vector<double> TFDR_VALUES = {0.01, 0.025, 0.05, 0.075, 0.1, 0.15,
                                                0.2, 0.25, 0.3, 0.4, 0.5};
static const std::string FILE_STEM = "demo_trex_12_mc_sim_global_null";


// ==============================================================================
// Configuration and data
// ==============================================================================

/** @brief T-Rex control of one base solver (demo 09 configuration, every option explicit). */
static TRexControl make_trex_control(const DemoSolverInfo& solver) {
    TRexControl ctrl;
    ctrl.solver_type              = solver.solver_type;
    ctrl.solver_params.rho_afs    = solver.rho_afs;
    ctrl.K                        = 20;
    ctrl.max_dummy_multiplier     = 10;
    ctrl.use_max_T_stop           = true;
    ctrl.opt_thresh               = 0.75;
    ctrl.dummy_distribution       = dummygen::DummyDistribution::normal();
    ctrl.lloop_strategy           = LLoopStrategy::STANDARD;
    ctrl.tloop_stagnation_stop    = std::nullopt;   // AUTO: off for TLARS, on for TOMP and TAFS
    ctrl.tloop_max_stagnant_steps = 5;
    ctrl.parallel_rnd_experiments = false;
    ctrl.use_memory_mapping       = false;
    return ctrl;
}

/**
 * @brief Global-null data of one trial: X standard normal, y ~ N(0, I_n) drawn independently of X.
 * @param seed Trial seed. X comes from the generator with this seed, y from seed + Y_SEED_SHIFT.
 */
static TrexDGPData make_null_data(unsigned seed) {
    // Empty support: the generator returns X and y = 0, the noise is added here
    const std::vector<std::size_t> no_support;
    const std::vector<double>      no_coefs;
    datagen::SyntheticData data(N_OBS, P_VARS, no_support, no_coefs, 1.0, static_cast<int>(seed));
    Eigen::VectorXd y = Eigen::VectorXd::Zero(N_OBS);
    noisegen::add_noise(y, static_cast<std::size_t>(N_OBS), 1.0, noisegen::noise_policy::Normal(),
                        seed + Y_SEED_SHIFT);
    return {std::move(data.get_X()), std::move(y), {}};
}


// ==============================================================================
// Monte Carlo cell (the helpers report no selection size, so the loop is here)
// ==============================================================================

/** @brief Mean of the values in @p v. */
static double mean_of(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

/** @brief Bessel-corrected standard deviation of @p v (0 for a single value). */
static double sd_of(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    const double m = mean_of(v);
    double ssq = 0.0;
    for (const double x : v) ssq += (x - m) * (x - m);
    return std::sqrt(ssq / static_cast<double>(v.size() - 1));
}

/**
 * @brief Run the trials of one (solver, tFDR) cell in parallel.
 *
 * @param num_MC  Number of trials, trial m uses the seed SEED_OFFSET + m.
 * @param tfdr    Target FDR.
 * @param base    Control of the solver, the selector is seeded with the trial seed.
 * @return Cell with fdr, sd_fdr, nsel, sd_nsel, avg_L, avg_T and sec (mean seconds per trial).
 */
static Cell run_null_trials(std::size_t num_MC, double tfdr, const TRexControl& base)
{
    std::vector<double> any(num_MC), nsel(num_MC), L(num_MC), T(num_MC), sec(num_MC);

    #pragma omp parallel for schedule(dynamic)
    for (int mc = 0; mc < static_cast<int>(num_MC); ++mc) {
        const auto start = std::chrono::steady_clock::now();
        const unsigned trial_seed = SEED_OFFSET + static_cast<unsigned>(mc);
        auto dat = make_null_data(trial_seed);

        Eigen::Map<Eigen::MatrixXd> X_map(dat.X.data(), dat.X.rows(), dat.X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(dat.y.data(), dat.y.rows());
        TRexControl ctrl = base;
        ctrl.tFDR    = tfdr;
        ctrl.seed    = static_cast<int>(trial_seed);
        ctrl.verbose = false;
        TRexSelector selector(X_map, y_map, ctrl);
        selector.select();

        // Empty true support: the FDP is 1 for any selection and 0 for none
        const auto& sel = selector.get_selected_indices();
        any[mc]  = metrics::fdp(sel, dat.true_support);
        nsel[mc] = static_cast<double>(sel.size());
        L[mc]    = static_cast<double>(selector.get_dummy_multiplier_L());
        T[mc]    = static_cast<double>(selector.get_T_stop());
        sec[mc]  = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    return Cell{{"fdr", mean_of(any)}, {"sd_fdr", sd_of(any)}, {"nsel", mean_of(nsel)},
                {"sd_nsel", sd_of(nsel)}, {"avg_L", mean_of(L)}, {"avg_T", mean_of(T)},
                {"sec", mean_of(sec)}};
}

/** @brief run_null_trials() as a resumable grid cell, restored from the cache after a restart. */
static Cell run_null_cell(std::size_t num_MC, const std::string& label, double tfdr,
                          const TRexControl& base)
{
    const std::string key = trex_sim::detail::cell_key("trex_null", label, num_MC, SEED_OFFSET, tfdr, base);
    return TREX_CELL_CACHED(key, [&] {
        std::cout << "  " << label << " — Running " << num_MC << " MC trials ...\n" << std::flush;
        return run_null_trials(num_MC, tfdr, base);
    });
}


// ==============================================================================
// Output: table (console + .txt) and tidy CSV
// ==============================================================================

/** @brief Print the table and write the .txt and .csv files. */
static void save_results(const std::vector<DemoSolverInfo>&             solvers,
                         const std::map<std::string, std::vector<Cell>>& results,
                         std::size_t                                      num_MC,
                         const std::string&                               file_stem)
{
    using trex_cell_cache::get;
    const std::string folder = DEMO_OUTPUT_DIR;
    std::filesystem::create_directories(folder);

    std::ofstream txt(folder + file_stem + ".txt");
    const auto print_dual = [&](const std::string& text) {
        std::cout << text;
        if (txt.is_open()) txt << text;
    };

    constexpr int label_w = 16, col_w = 8;
    std::ostringstream os;
    os << "\n" << std::string(78, '=') << "\n"
       << "=== T-Rex under the global null: FDR and NSEL vs. target FDR (mean over " << num_MC
       << " trials) ===\n"
       << "    n = " << N_OBS << ", p = " << P_VARS
       << ", s = 0, y independent of X, K = 20, STANDARD L-loop, Normal dummies\n"
       << std::string(78, '=') << "\n\n"
       << std::left << std::setw(label_w) << "  tFDR";
    for (const double t : TFDR_VALUES)
        os << std::right << std::setw(col_w) << std::fixed << std::setprecision(3) << t;
    os << "\n" << std::string(label_w + col_w * TFDR_VALUES.size(), '-') << "\n";

    for (const auto& solver : solvers) {
        const auto& res = results.at(solver.solver_name);
        os << "\n" << solver.solver_name << "\n";
        for (const auto& [label, name] : {std::pair{"FDR", "fdr"}, std::pair{"NSEL", "nsel"},
                                          std::pair{"Avg L", "avg_L"}, std::pair{"Avg T", "avg_T"},
                                          std::pair{"sec/trial", "sec"}}) {
            os << std::left << std::setw(label_w) << (std::string("  ") + label);
            for (const auto& cell : res)
                os << std::right << std::setw(col_w) << std::fixed << std::setprecision(3) << get(cell, name);
            os << "\n";
        }
    }
    os << "\n";
    print_dual(os.str());
    if (txt.is_open())
        std::cout << "[Info] TXT saved to: " << folder + file_stem + ".txt\n";

    std::ofstream csv(folder + file_stem + ".csv");
    if (!csv.is_open()) {
        std::cout << "[Warning] Could not open CSV file: " << folder + file_stem + ".csv\n";
        return;
    }
    csv << "solver,tfdr,metric,mean,sd\n" << std::fixed << std::setprecision(6);
    for (const auto& solver : solvers) {
        const auto& res = results.at(solver.solver_name);
        for (std::size_t ti = 0; ti < TFDR_VALUES.size(); ++ti) {
            const std::string key = solver.solver_name + "," + std::to_string(TFDR_VALUES[ti]) + ",";
            csv << key << "FDR,"  << get(res[ti], "fdr")  << "," << get(res[ti], "sd_fdr")  << "\n"
                << key << "NSEL," << get(res[ti], "nsel") << "," << get(res[ti], "sd_nsel") << "\n";
        }
    }
    std::cout << "[Info] CSV saved to: " << folder + file_stem + ".csv\n\n";
}


// ==============================================================================
// Monte Carlo simulation: FDR and NSEL vs. target FDR under the global null
// ==============================================================================

/** @brief Sweep tFDR for TLARS, TOMP and TAFS on pure-noise responses. */
static void demo_TRexSelector_global_null(std::size_t num_MC)
{
    cdiagnostics::print_section_header(
        "Demo: T-Rex Selector MC — global null (y independent of X)  |  TLARS / TOMP / TAFS");
    std::cout << "n = " << N_OBS << ",  p = " << P_VARS << ",  s = 0,  num_MC = " << num_MC
              << "  [X and y redrawn per trial]\n"
              << "tFDR grid: " << TFDR_VALUES.size() << " values\n\n";

    // TREX_SOLVERS selects a subset (solver_filter.hpp), its tables get a suffix
    const std::vector<DemoSolverInfo> solvers = selected_solvers({
        {TSolverType::TLARS, "TLARS"},
        {TSolverType::TOMP,  "TOMP"},
        {TSolverType::TAFS,  "TAFS_rho_0.3", 0.0, 0.3}
    });

    std::map<std::string, std::vector<Cell>> results;
    for (const auto& solver : solvers) {
        cdiagnostics::print_section_header("Solver: " + solver.solver_name);
        const TRexControl ctrl = make_trex_control(solver);
        auto& res = results[solver.solver_name];
        for (const double tfdr : TFDR_VALUES) {
            std::ostringstream lbl;
            lbl << "tFDR=" << std::fixed << std::setprecision(3) << tfdr << " [" << solver.solver_name << "]";
            res.push_back(run_null_cell(num_MC, lbl.str(), tfdr, ctrl));
            const Cell& c = res.back();
            std::cout << "  " << lbl.str() << " — done. FDR=" << std::fixed << std::setprecision(3)
                      << trex_cell_cache::get(c, "fdr") << "  NSEL=" << trex_cell_cache::get(c, "nsel")
                      << "  L=" << std::setprecision(2) << trex_cell_cache::get(c, "avg_L")
                      << "  T=" << trex_cell_cache::get(c, "avg_T")
                      << "  (" << trex_cell_cache::get(c, "sec") << " s per trial)\n\n" << std::flush;
        }
    }

    save_results(solvers, results, num_MC, FILE_STEM + trex_solver_filter::file_suffix());
}


// ==============================================================================
// Main
// ==============================================================================

int main() {

    std::cout.setf(std::ios::unitbuf);
    omp_set_num_threads(trex_mc_workers::count());
    std::cout << "Running with " << omp_get_max_threads() << " threads\n\n";

    // TREX_NUM_MC overrides the 200 trials per cell (e.g. 2 for a smoke run)
    demo_TRexSelector_global_null(num_mc(NUM_MC));
    return 0;
}
