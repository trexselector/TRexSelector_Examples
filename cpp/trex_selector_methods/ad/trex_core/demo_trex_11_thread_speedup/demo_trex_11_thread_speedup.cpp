// ==============================================================================
// demo_trex_11_thread_speedup.cpp
// ==============================================================================
/**
 * @file demo_trex_11_thread_speedup.cpp
 *
 * @brief Thread speed-up of the classical T-Rex Selector.
 *
 * @details Part 1 times one selection with the thread options of TRexControl
 *          at 1, 4 and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and
 *          8 workers with the selector single-threaded inside each worker.
 */
// ==============================================================================

// std includes
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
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
#include <metrics/metrics.hpp>

// Demo utilities (num_mc: trial count, TREX_NUM_MC for smoke runs)
#include "../trex_sim_utils.hpp"


// ==============================================================================
// Namespace aliases
// ==============================================================================

namespace datagen = trex::utils::datageneration::datagen;
namespace metrics = trex::metrics;

// T-Rex types
using trex::trex_selector_methods::ad::trex_core::TRexSelector;
using trex::trex_selector_methods::ad::trex_core::TRexControl;
using trex::trex_selector_methods::ad::trex_core::LLoopStrategy;
using trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType;
using trex_sim::PrintFn;

using Clock = std::chrono::steady_clock;


// ==============================================================================
// Settings
// ==============================================================================

// Scenario of demo 02 at its grid point SNR = 0.5, where the L-loop climbs to about L = 9
static constexpr Eigen::Index N_OBS         = 300;    // observations
static constexpr Eigen::Index P_VARS        = 1'000;  // predictors
static constexpr std::size_t  S_TRUE        = 10;     // true support cardinality
static constexpr double       SNR           = 0.5;
static constexpr double       TFDR          = 0.1;
static constexpr int          DATA_SEED     = 24;     // Part 1 data
static constexpr int          SELECTOR_SEED = 42;     // Part 1 selector
static constexpr int          SEED_OFFSET   = 24;     // Part 2: trial mc uses data and selector seed 24 + mc
static constexpr std::size_t  NUM_MC        = 24;     // Part 2 trials, full rounds on 4 and 8 workers
static constexpr int          TIMED_RUNS    = 3;      // Part 1: median of 3 runs

static const std::vector<int> THREAD_COUNTS = {1, 4, 8};


// ==============================================================================
// Thread options and helpers
// ==============================================================================

/** @brief One thread option of Part 1: the fields of TRexControl that get the thread count. */
struct ThreadOption {
    std::string name;
    bool        outer;   ///< parallel_rnd_experiments + max_outer_threads
    bool        inner;   ///< max_inner_threads
};

static const std::vector<ThreadOption> THREAD_OPTIONS = {
    {"max_inner_threads", false, true},
    {"max_outer_threads", true,  false},
    {"outer + inner",     true,  true},
};

/** @brief One row of the result tables (Part 1 leaves the means empty, Part 2 the selection). */
struct ResultRow {
    int         part;
    std::string option;
    int         threads;
    double      seconds;
    double      speedup;
    std::string selection;
    double      mean_fdp = -1.0;
    double      mean_tpp = -1.0;
};

/** @brief Seconds since @p start. */
static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

/**
 * @brief Selector control of the demo: K = 20, TLARS and the STANDARD L-loop (the defaults), serial.
 * @param seed Selector seed, so a selection does not depend on the thread count.
 */
static TRexControl make_control(int seed) {
    TRexControl ctrl;
    ctrl.K              = 20;
    ctrl.solver_type    = TSolverType::TLARS;
    ctrl.lloop_strategy = LLoopStrategy::STANDARD;
    ctrl.tFDR           = TFDR;
    ctrl.seed           = seed;
    ctrl.verbose        = false;
    return ctrl;
}

/** @brief @p ctrl with @p threads threads on the fields of @p option. */
static TRexControl with_threads(TRexControl ctrl, const ThreadOption& option, int threads) {
    ctrl.parallel_rnd_experiments = option.outer;
    if (option.outer) ctrl.max_outer_threads = threads;
    if (option.inner) ctrl.max_inner_threads = threads;
    return ctrl;
}

/**
 * @brief Run one selection on a copy of the data (the selector standardizes X in place).
 * @param seconds Receives the wall time of construction and select(), the copy excluded.
 * @return The selected indices, sorted.
 */
static std::vector<std::size_t> run_selection(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                              const TRexControl& ctrl, double& seconds) {
    Eigen::MatrixXd X_run = X;
    Eigen::VectorXd y_run = y;
    Eigen::Map<Eigen::MatrixXd> X_map(X_run.data(), X_run.rows(), X_run.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y_run.data(), y_run.rows());
    const auto start = Clock::now();
    TRexSelector selector(X_map, y_map, ctrl);
    selector.select();
    seconds = seconds_since(start);
    std::vector<std::size_t> selected = selector.get_selected_indices();
    std::sort(selected.begin(), selected.end());
    return selected;
}

/**
 * @brief Median wall time of TIMED_RUNS selections.
 * @param selected Receives the selected set of the last run.
 */
static double median_seconds(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const TRexControl& ctrl,
                             std::vector<std::size_t>& selected) {
    std::vector<double> times(TIMED_RUNS);
    for (auto& seconds : times) selected = run_selection(X, y, ctrl, seconds);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

/** @brief Fixed true support of demo 02: S_TRUE distinct indices drawn with seed 24, sorted. */
static std::vector<std::size_t> make_true_support() {
    std::mt19937 rng(24);
    std::uniform_int_distribution<std::size_t> uniform_dist(0, static_cast<std::size_t>(P_VARS - 1));
    std::unordered_set<std::size_t> support_set;
    while (support_set.size() < S_TRUE) support_set.insert(uniform_dist(rng));
    std::vector<std::size_t> support(support_set.begin(), support_set.end());
    std::sort(support.begin(), support.end());
    return support;
}

/** @brief Data of one seed: X and y of the demo-02 model (Gaussian design, SNR-calibrated noise). */
static std::pair<Eigen::MatrixXd, Eigen::VectorXd> make_data(const std::vector<std::size_t>& support, int seed) {
    const std::vector<double> coefs(S_TRUE, 1.0);
    datagen::SyntheticData data(N_OBS, P_VARS, support, coefs, SNR, seed);
    return {data.get_X(), data.get_y()};
}


// ==============================================================================
// Part 1: one selection with the thread options of TRexControl
// ==============================================================================

/**
 * @brief Time one selection serially and with each thread option at 4 and 8 threads.
 * @param support True support of the data.
 * @param out     Dual output (console and TXT file).
 * @param rows    Receives the table rows.
 */
static void part1_one_selection(const std::vector<std::size_t>& support, const PrintFn& out,
                                std::vector<ResultRow>& rows) {
    const auto [X, y] = make_data(support, DATA_SEED);
    const TRexControl base = make_control(SELECTOR_SEED);

    std::ostringstream head;
    head << "\nPart 1: one selection, median of " << TIMED_RUNS << " runs after one warm-up run\n"
         << "  " << std::left << std::setw(20) << "option" << std::right << std::setw(8) << "threads"
         << std::setw(11) << "time [s]" << std::setw(11) << "speed-up" << "   selection\n"
         << "  " << std::string(68, '-') << "\n";
    out(head.str());

    const auto add_row = [&](const ResultRow& row) {
        std::ostringstream ss;
        ss << "  " << std::left << std::setw(20) << row.option << std::right << std::setw(8) << row.threads
           << std::fixed << std::setprecision(2) << std::setw(11) << row.seconds << std::setw(11) << row.speedup
           << "   " << row.selection << "\n";
        out(ss.str());
        rows.push_back(row);
    };

    double warm_up_seconds = 0.0;
    run_selection(X, y, base, warm_up_seconds);  // untimed warm-up run

    std::vector<std::size_t> reference;
    const double serial_seconds = median_seconds(X, y, base, reference);
    add_row({1, "serial", THREAD_COUNTS.front(), serial_seconds, 1.0, "reference"});

    for (const auto& option : THREAD_OPTIONS) {
        for (std::size_t t = 1; t < THREAD_COUNTS.size(); ++t) {
            std::vector<std::size_t> selected;
            const double seconds = median_seconds(X, y, with_threads(base, option, THREAD_COUNTS[t]), selected);
            add_row({1, option.name, THREAD_COUNTS[t], seconds, serial_seconds / seconds,
                     selected == reference ? "same selection" : "DIFFERENT selection"});
        }
    }
}


// ==============================================================================
// Part 2: Monte Carlo trials across workers
// ==============================================================================

/**
 * @brief Run the trials on 1, 4 and 8 OpenMP workers, the selector serial inside each worker.
 * @param num_MC  Number of trials.
 * @param support True support, fixed across the trials.
 * @param out     Dual output (console and TXT file).
 * @param rows    Receives the table rows.
 */
static void part2_mc_trials(std::size_t num_MC, const std::vector<std::size_t>& support, const PrintFn& out,
                            std::vector<ResultRow>& rows) {
    const int trials = static_cast<int>(num_MC);
    double serial_seconds = 0.0;

    std::ostringstream head;
    head << "\nPart 2: " << num_MC << " Monte Carlo trials, the selector single-threaded in each worker\n"
         << "  " << std::right << std::setw(7) << "workers" << std::setw(11) << "time [s]" << std::setw(11)
         << "speed-up" << std::setw(11) << "mean FDP" << std::setw(11) << "mean TPP" << "\n"
         << "  " << std::string(51, '-') << "\n";
    out(head.str());

    for (const int workers : THREAD_COUNTS) {
        std::vector<double> fdp(num_MC, 0.0), tpp(num_MC, 0.0);
        const auto start = Clock::now();

        #pragma omp parallel for schedule(dynamic) num_threads(workers)
        for (int mc = 0; mc < trials; ++mc) {
            const int seed = SEED_OFFSET + mc;
            const auto [X, y] = make_data(support, seed);
            double trial_seconds = 0.0;
            const auto selected = run_selection(X, y, make_control(seed), trial_seconds);
            fdp[static_cast<std::size_t>(mc)] = metrics::fdp(selected, support);
            tpp[static_cast<std::size_t>(mc)] = metrics::tpp(selected, support);
        }

        const double seconds = seconds_since(start);
        if (workers == THREAD_COUNTS.front()) serial_seconds = seconds;
        ResultRow row{2, "trial workers", workers, seconds, serial_seconds / seconds, ""};
        row.mean_fdp = std::accumulate(fdp.begin(), fdp.end(), 0.0) / static_cast<double>(num_MC);
        row.mean_tpp = std::accumulate(tpp.begin(), tpp.end(), 0.0) / static_cast<double>(num_MC);
        rows.push_back(row);

        std::ostringstream ss;
        ss << "  " << std::setw(7) << row.threads << std::fixed << std::setprecision(2) << std::setw(11)
           << row.seconds << std::setw(11) << row.speedup << std::setprecision(4) << std::setw(11) << row.mean_fdp
           << std::setw(11) << row.mean_tpp << "\n";
        out(ss.str());
    }
}


// ==============================================================================
// Output: CSV of both tables
// ==============================================================================

/** @brief Write the rows of both parts as a CSV (empty fields where a column does not apply). */
static void save_csv(const std::string& path, const std::vector<ResultRow>& rows) {
    std::ofstream csv(path);
    csv << "part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp\n" << std::fixed;
    for (const auto& row : rows) {
        csv << row.part << "," << row.option << "," << row.threads << "," << std::setprecision(4) << row.seconds
            << "," << row.speedup << "," << row.selection << ",";
        if (row.part == 2) csv << std::setprecision(6) << row.mean_fdp << "," << row.mean_tpp;
        else csv << ",";
        csv << "\n";
    }
}


// ==============================================================================
// Main
// ==============================================================================

int main() {

    std::cout.setf(std::ios::unitbuf);

    const std::string folder = DEMO_OUTPUT_DIR;
    std::filesystem::create_directories(folder);
    const std::string stem = "demo_trex_11_thread_speedup_n" + std::to_string(N_OBS) + "_p" +
                             std::to_string(P_VARS);
    std::ofstream txt(folder + stem + ".txt");
    const PrintFn out = [&](const std::string& text) {
        std::cout << text;
        if (txt.is_open()) txt << text;
    };

    const std::vector<std::size_t> support = make_true_support();
    const std::size_t num_MC = trex_sim::num_mc(NUM_MC);

    std::ostringstream head;
    head << "Demo: T-Rex Selector thread speed-up\n"
         << "n = " << N_OBS << ", p = " << P_VARS << ", s = " << S_TRUE << ", SNR = " << SNR
         << ", tFDR = " << TFDR << ", K = 20, TLARS, STANDARD L-loop\n"
         << "True support:";
    for (const auto idx : support) head << " " << idx;
    head << "\nThread counts 1, 4 and 8 (OpenMP can run " << omp_get_max_threads() << " threads here)\n"
         << "Rule: workers x inner threads <= cores (8 performance cores on the reference machine)\n";
    out(head.str());

    std::vector<ResultRow> rows;
    part1_one_selection(support, out, rows);
    part2_mc_trials(num_MC, support, out, rows);

    save_csv(folder + stem + ".csv", rows);
    std::cout << "\n[Info] Results saved to: " << folder + stem << ".{txt,csv}\n";
    return 0;
}
