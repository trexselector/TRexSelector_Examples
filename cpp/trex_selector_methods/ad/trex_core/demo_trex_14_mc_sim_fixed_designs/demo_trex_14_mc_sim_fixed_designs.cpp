// ==============================================================================
// demo_trex_14_mc_sim_fixed_designs.cpp
// ==============================================================================
/**
 * @file demo_trex_14_mc_sim_fixed_designs.cpp
 *
 * @brief Monte Carlo simulation of the classical T-Rex selector on ten fixed
 *        designs, each kept fixed while only the noise varies.
 *
 * @details Demo 02 draws a new X in every trial, so its FDR is the FDR averaged
 *  over random designs. Demo 13 keeps one X. This demo keeps ten designs
 *  d = 1..10, each drawn from its own X seed in every trial, so every design
 *  gets its own FDR and TPR. The mean over the designs estimates the
 *  random-design FDR of demo 02, and the min and max show whether every single
 *  design keeps the FDR at the target.
 *
 *  Data and selector as in demos 02 and 13: n = 300, p = 1,000, s = 10 unit
 *  coefficients on demo 02's support (drawn once with std::mt19937(24)),
 *  Normal predictors and noise, SNR in {0.1, 0.5, 1, 2, 5} with
 *  SNR = var(X beta) / sigma^2, tFDR = 0.1, K = 20, max_dummy_multiplier = 10,
 *  Normal dummies, STANDARD L-loop, use_max_T_stop, stagnation stop with
 *  window 7, opt_thresh = 0.75. Solvers TLARS, TOMP and TAFS (rho_afs = 0.3),
 *  TREX_SOLVERS selects a subset.
 *
 *  Seeds: design d draws X from the seed 700,023 + d in every trial, so design 1
 *  is demo 13's design. Draw mc (0-based) of design d at SNR index si uses the
 *  noise seed 24 + 10,000 * (d - 1) + 1000 * si + mc and seeds the selector
 *  with it, so design 1 repeats demo 13's trials and every cell is reproducible.
 *
 *  Trials: TREX_NUM_MC sets the noise draws per design (default 100), the ten
 *  designs stay, so one cell (solver, SNR, design) holds TREX_NUM_MC trials.
 *
 *  Output (simulation_results/data/): the table of the mean over the designs
 *  with min and max in
 *  demo_trex_14_mc_sim_fixed_designs_trex_results_n300_p1000_stagnation_window_7.txt
 *  and the tidy CSV of the same stem with the columns solver, design, metric,
 *  snr, value (FDR and TPR per design). Every finished cell is cached, so a
 *  stopped run resumes.
 */
// ==============================================================================

// std includes
#include <algorithm>
#include <filesystem>
#include <fstream>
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
static constexpr std::size_t  NUM_DESIGNS    = 10;       // fixed designs
static constexpr std::size_t  NUM_DRAWS      = 100;      // noise draws per design (default)
static constexpr int          X_SEED_FIRST   = 700'024;  // X seed of design 1 (demo 13's design)
static constexpr unsigned     SEED_OFFSET    = 24u;      // noise seeds of design 1 as demos 02 and 13
static constexpr unsigned     DESIGN_STRIDE  = 10'000u;  // noise-seed offset between designs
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

/** @brief X seed of design @p d (1-based). */
static int x_seed_of(std::size_t d) {
    return X_SEED_FIRST + static_cast<int>(d) - 1;
}

/** @brief One data set of design @p d: X from the design's X seed, the noise from @p seed. */
static datagen::SyntheticData make_fixed_design_data(std::size_t d, const std::vector<std::size_t>& support,
                                                     double snr, unsigned seed) {
    const std::vector<double> coefs(S_TRUE, 1.0);
    return datagen::SyntheticData(N_OBS, P_VARS, /*num_dummies=*/0, support, coefs, snr,
                                  static_cast<int>(seed), /*X_seed=*/x_seed_of(d));
}


// ==============================================================================
// Output: summary table (console + .txt) and tidy CSV
// ==============================================================================

/** @brief Results of one solver: [snr][design]. */
using DesignResults = std::vector<std::vector<TrexGridPointResult>>;

/** @brief Mean, min and max of one metric over the designs. */
struct DesignSummary {
    double mean = 0.0;
    double min  = 0.0;
    double max  = 0.0;
};

/** @brief Summarise the FDR (@p fdr true) or the TPR of the designs of one SNR. */
static DesignSummary summarise(const std::vector<TrexGridPointResult>& cells, bool fdr) {
    std::vector<double> v;
    for (const auto& c : cells) v.push_back(fdr ? c.avg_fdr : c.avg_tpr);
    DesignSummary out;
    out.min = *std::min_element(v.begin(), v.end());
    out.max = *std::max_element(v.begin(), v.end());
    for (const double x : v) out.mean += x;
    out.mean /= static_cast<double>(v.size());
    return out;
}

/** @brief Print the summary table and write the .txt and .csv files. */
static void save_results(const std::vector<DemoSolverInfo>&         solvers,
                         const std::map<std::string, DesignResults>& results,
                         std::size_t                                  num_draws)
{
    const std::string folder = DEMO_OUTPUT_DIR;
    std::filesystem::create_directories(folder);
    const std::string stem = "demo_trex_14_mc_sim_fixed_designs_trex_results_n" + std::to_string(N_OBS) + "_p"
                             + std::to_string(P_VARS) + "_stagnation_window_" + std::to_string(STAGNANT_STEPS)
                             + trex_solver_filter::file_suffix();

    std::ofstream txt(folder + stem + ".txt");
    const auto print_dual = [&](const std::string& text) {
        std::cout << text;
        if (txt.is_open()) txt << text;
    };

    // Layout of save_and_print_results(): solver on its own line, metric rows below
    const int indent_w = 2, metric_w = 23, col_w = 10;
    const std::string indent(static_cast<std::size_t>(indent_w), ' ');
    const std::size_t sep_w = static_cast<std::size_t>(indent_w + metric_w) + col_w * SNR_VALUES.size();

    std::ostringstream head;
    head << "\n" << std::string(78, '=') << "\n"
         << "=== T-Rex Results over " << NUM_DESIGNS << " fixed designs (" << num_draws
         << " noise draws each) ===\n"
         << "    mean over the designs with min and max, n = " << N_OBS << ", p = " << P_VARS
         << ", s = " << S_TRUE << ", tFDR = " << TFDR << "\n"
         << std::string(78, '=') << "\n\n"
         << indent << std::left << std::setw(metric_w) << "SNR";
    for (const double snr : SNR_VALUES)
        head << std::right << std::fixed << std::setprecision(2) << std::setw(col_w) << snr;
    head << "\n" << std::string(sep_w, '-') << "\n";
    print_dual(head.str());

    for (const auto& solver : solvers) {
        const auto& res = results.at(solver.solver_name);
        std::ostringstream os;
        os << "\n" << solver.solver_name << "\n";
        for (const bool fdr : {true, false}) {
            std::vector<DesignSummary> sum;
            for (const auto& cells : res) sum.push_back(summarise(cells, fdr));
            const std::string metric = fdr ? "FDR" : "TPR";
            const auto row = [&](const std::string& stat, auto get) {
                os << indent << std::left << std::setw(metric_w) << (metric + " " + stat);
                for (const auto& s : sum)
                    os << std::right << std::fixed << std::setprecision(4) << std::setw(col_w) << get(s);
                os << "\n";
            };
            row("mean", [](const DesignSummary& s) { return s.mean; });
            row("min",  [](const DesignSummary& s) { return s.min; });
            row("max",  [](const DesignSummary& s) { return s.max; });
        }
        print_dual(os.str());
    }
    print_dual("\n");
    if (txt.is_open()) std::cout << "[Info] TXT saved to: " << folder + stem + ".txt\n";

    std::ofstream csv(folder + stem + ".csv");
    if (!csv.is_open()) {
        std::cout << "[Warning] Could not open CSV file: " << folder + stem + ".csv\n";
        return;
    }
    csv << "solver,design,metric,snr,value\n" << std::fixed << std::setprecision(6);
    for (const auto& solver : solvers) {
        const auto& res = results.at(solver.solver_name);
        for (std::size_t d = 0; d < NUM_DESIGNS; ++d) {
            for (std::size_t si = 0; si < SNR_VALUES.size(); ++si) {
                const auto& r = res[si][d];
                const std::string key = solver.solver_name + "," + std::to_string(d + 1) + ",";
                csv << key << "FDR," << SNR_VALUES[si] << "," << r.avg_fdr << "\n"
                    << key << "TPR," << SNR_VALUES[si] << "," << r.avg_tpr << "\n";
            }
        }
    }
    std::cout << "[Info] CSV saved to: " << folder + stem + ".csv\n\n";
}


// ==============================================================================
// Monte Carlo simulation — ten fixed designs
// ==============================================================================

/** @brief FDR and TPR over the SNR grid on each of the ten fixed designs. */
static void demo_TRexSelector_fixed_designs(std::size_t num_draws) {

    cdiagnostics::print_section_header(
        "Demo: T-Rex Selector MC — ten fixed designs  |  TLARS / TOMP / TAFS");
    std::cout << "n = " << N_OBS << ",  p = " << P_VARS << ",  s = " << S_TRUE << ",  designs = "
              << NUM_DESIGNS << ",  noise draws per design = " << num_draws << "  [X fixed per design, X_seed = "
              << x_seed_of(1) << " .. " << x_seed_of(NUM_DESIGNS) << "]\n";

    const std::vector<std::size_t> true_support = make_true_support();
    std::cout << "True support (cardinality " << S_TRUE << "): ";
    for (const auto idx : true_support) std::cout << idx << " ";
    std::cout << "\n";

    // The noise level depends on X and beta only: sd at SNR r is this value / sqrt(r) in every draw
    std::cout << "Noise sd at SNR 1 per design:";
    for (std::size_t d = 1; d <= NUM_DESIGNS; ++d)
        std::cout << "  " << d << ": " << std::fixed << std::setprecision(4)
                  << make_fixed_design_data(d, true_support, 1.0, SEED_OFFSET).get_noise_std();
    std::cout << "\n\n";

    const std::vector<DemoSolverInfo> solvers = make_solvers();
    std::map<std::string, DesignResults> results;

    for (const auto& solver : solvers) {
        std::cout << "===================================================\n";
        std::cout << "Solver: " << solver.solver_name << "\n";
        std::cout << "===================================================\n\n";

        const TRexControl ctrl = make_trex_control(solver);
        auto& res = results[solver.solver_name];
        res.assign(SNR_VALUES.size(), std::vector<TrexGridPointResult>(NUM_DESIGNS));

        for (std::size_t si = 0; si < SNR_VALUES.size(); ++si) {
            const double snr = SNR_VALUES[si];
            std::cout << "SNR = " << std::fixed << std::setprecision(1) << snr << "\n";

            for (std::size_t d = 1; d <= NUM_DESIGNS; ++d) {
                const auto make_data = [d, &true_support, snr](unsigned seed) -> TrexDGPData {
                    const auto data = make_fixed_design_data(d, true_support, snr, seed);
                    return {data.get_X(), data.get_y(), true_support};
                };

                std::ostringstream lbl;
                lbl << "SNR=" << std::fixed << std::setprecision(2) << snr << " design=" << d
                    << " [" << solver.solver_name << "]";
                const unsigned base_seed = SEED_OFFSET + DESIGN_STRIDE * static_cast<unsigned>(d - 1)
                                           + 1000u * static_cast<unsigned>(si);
                res[si][d - 1] = run_mc_trials_trex(num_draws, lbl.str(), make_data, TFDR, ctrl,
                                                    base_seed, /*seeded_selector=*/true);
            }

            const DesignSummary f = summarise(res[si], true), t = summarise(res[si], false);
            std::cout << "  SNR=" << std::fixed << std::setprecision(2) << snr << " [" << solver.solver_name
                      << "] over " << NUM_DESIGNS << " designs: FDR mean " << std::setprecision(3) << f.mean
                      << " (min " << f.min << ", max " << f.max << "),  TPR mean " << t.mean << " (min "
                      << t.min << ", max " << t.max << ")\n\n";
        }
    }

    save_results(solvers, results, num_draws);
}


// ==============================================================================
// Main
// ==============================================================================

int main() {

    std::cout.setf(std::ios::unitbuf);
    omp_set_num_threads(trex_mc_workers::count());
    std::cout << "Running with " << omp_get_max_threads() << " threads\n\n";

    // TREX_NUM_MC: noise draws per design (e.g. 2 for a smoke run)
    demo_TRexSelector_fixed_designs(num_mc(NUM_DRAWS));
    return 0;
}
