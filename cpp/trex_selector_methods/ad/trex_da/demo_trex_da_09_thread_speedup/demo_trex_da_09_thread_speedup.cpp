// ==============================================================================
// demo_trex_da_09_thread_speedup.cpp
// ==============================================================================
/**
 * @file demo_trex_da_09_thread_speedup.cpp
 *
 * @brief Thread speed-up of the DA-TRex+BT selector (TRexDASelector, binary tree).
 *
 * @details Part 1 times one selection with the thread options of TRexDAControl
 *          at 1, 4 and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and
 *          8 workers with the selector single-threaded inside each worker.
 *          The data follow demo 02: AR(1) blocks plus white-noise columns.
 */
// ==============================================================================

// std includes
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// DA suite: DGPs, support policies, control factories, TRexDASelector
#include "trex_da_sim_common.hpp"


// ==============================================================================
// Namespace aliases
// ==============================================================================

using namespace da_sim;

using Clock   = std::chrono::steady_clock;
using PrintFn = std::function<void(const std::string&)>;


// ==============================================================================
// Settings
// ==============================================================================

// Scenario of demo 02 at its base point: M = 5 AR(1) blocks of Q = 5 columns plus 975 white-noise columns
static constexpr int         N_OBS      = 300;    // observations
static constexpr int         N_BLOCKS   = 5;      // AR(1) blocks, one active variable each
static constexpr int         P_AR       = 25;     // AR(1) columns (N_BLOCKS x 5)
static constexpr int         P_WHITE    = 975;    // white-noise columns
static constexpr double      AMPLITUDE  = 1.0;
static constexpr double      RHO        = 0.7;
static constexpr double      SNR        = 2.0;
static constexpr double      TFDR       = 0.1;
static constexpr std::size_t NUM_RND_EXPERIMENTS = 20;  // K
static constexpr int         BASE_SEED  = 2026;   // trial mc uses data and selector seed 2026 + mc, Part 1 trial 0
static constexpr std::size_t NUM_MC     = 24;     // Part 2 trials, full rounds on 4 and 8 workers
static constexpr int         TIMED_RUNS = 3;      // Part 1: median of 3 runs

static const std::vector<int> THREAD_COUNTS = {1, 4, 8};


// ==============================================================================
// Thread options and helpers
// ==============================================================================

/** @brief One thread option of Part 1: the fields of TRexDAControl that get the thread count. */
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
 * @brief Selector control of the demo: BT with average linkage, K = 20, the STANDARD L-loop and the TLARS row
 *        of the suite (stagnation stop off), serial.
 * @param seed Selector seed, so a selection does not depend on the thread count.
 */
static TRexDAControl make_control(int seed) {
    TRexDAControl ctrl = make_da_bt_control();
    static_cast<TRexControl&>(ctrl) = make_trex_control(NUM_RND_EXPERIMENTS);
    ctrl.solver_type                    = TSolverType::TLARS;
    ctrl.solver_params.rho_afs          = 0.0;
    ctrl.solver_params.exch_tie_alpha   = 0.0;
    ctrl.tloop_stagnation_stop          = false;
    ctrl.tFDR                           = TFDR;
    ctrl.seed                           = seed;
    ctrl.verbose                        = false;
    return ctrl;
}

/** @brief @p ctrl with @p threads threads on the fields of @p option. */
static TRexDAControl with_threads(TRexDAControl ctrl, const ThreadOption& option, int threads) {
    ctrl.parallel_rnd_experiments = option.outer;
    if (option.outer) ctrl.max_outer_threads = threads;
    if (option.inner) ctrl.max_inner_threads = threads;
    return ctrl;
}

/** @brief Data of one seed: demo 02's AR(1) blocks plus white noise, one active variable per block. */
static DGPData make_data(int seed) {
    const auto support = make_support(SupportPolicy::OnePerBlock, N_BLOCKS, P_AR, 0, 0u);
    return dgp_ar1_block_white(N_OBS, P_AR, P_WHITE, support, AMPLITUDE, N_BLOCKS, RHO, SNR,
                               static_cast<unsigned>(seed));
}

/**
 * @brief Run one selection on a copy of the data (the selector standardizes X in place).
 * @param seconds Receives the wall time of construction and select(), the copy excluded.
 * @return The selected indices, sorted.
 */
static std::vector<std::size_t> run_selection(const DGPData& data, const TRexDAControl& ctrl, double& seconds) {
    Eigen::MatrixXd X_run = data.X;
    Eigen::VectorXd y_run = data.y;
    Eigen::Map<Eigen::MatrixXd> X_map(X_run.data(), X_run.rows(), X_run.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y_run.data(), y_run.rows());
    const auto start = Clock::now();
    TRexDASelector selector(X_map, y_map, ctrl);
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
static double median_seconds(const DGPData& data, const TRexDAControl& ctrl, std::vector<std::size_t>& selected) {
    std::vector<double> times(TIMED_RUNS);
    for (auto& seconds : times) selected = run_selection(data, ctrl, seconds);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}


// ==============================================================================
// Part 1: one selection with the thread options of TRexDAControl
// ==============================================================================

/**
 * @brief Time one selection serially and with each thread option at 4 and 8 threads.
 * @param out  Dual output (console and TXT file).
 * @param rows Receives the table rows.
 */
static void part1_one_selection(const PrintFn& out, std::vector<ResultRow>& rows) {
    const DGPData data = make_data(BASE_SEED);
    const TRexDAControl base = make_control(BASE_SEED);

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
    run_selection(data, base, warm_up_seconds);  // untimed warm-up run

    std::vector<std::size_t> reference;
    const double serial_seconds = median_seconds(data, base, reference);
    add_row({1, "serial", THREAD_COUNTS.front(), serial_seconds, 1.0, "reference"});

    for (const auto& option : THREAD_OPTIONS) {
        for (std::size_t t = 1; t < THREAD_COUNTS.size(); ++t) {
            std::vector<std::size_t> selected;
            const double seconds = median_seconds(data, with_threads(base, option, THREAD_COUNTS[t]), selected);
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
 * @param num_MC Number of trials.
 * @param out    Dual output (console and TXT file).
 * @param rows   Receives the table rows.
 */
static void part2_mc_trials(std::size_t num_MC, const PrintFn& out, std::vector<ResultRow>& rows) {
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
            const int seed = BASE_SEED + mc;
            const DGPData data = make_data(seed);
            double trial_seconds = 0.0;
            const auto selected = run_selection(data, make_control(seed), trial_seconds);
            fdp[static_cast<std::size_t>(mc)] = metrics::fdp(selected, data.true_support);
            tpp[static_cast<std::size_t>(mc)] = metrics::tpp(selected, data.true_support);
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
    const std::string stem = "da_trex_thread_speedup_n" + std::to_string(N_OBS) + "_p" +
                             std::to_string(P_AR + P_WHITE);
    std::ofstream txt(folder + stem + ".txt");
    const PrintFn out = [&](const std::string& text) {
        std::cout << text;
        if (txt.is_open()) txt << text;
    };

    // Part 2 trials: TREX_NUM_MC for smoke runs
    const char* env_mc = std::getenv("TREX_NUM_MC");
    const std::size_t num_MC = (env_mc && std::atoi(env_mc) > 0) ? static_cast<std::size_t>(std::atoi(env_mc)) : NUM_MC;

    std::ostringstream head;
    head << "Demo: DA-TRex+BT thread speed-up\n"
         << "n = " << N_OBS << ", p = " << P_AR + P_WHITE << " (" << N_BLOCKS << " AR(1) blocks, " << P_AR
         << " columns, rho = " << fmt_num(RHO) << ", plus " << P_WHITE << " white-noise columns), s = "
         << N_BLOCKS << ", SNR = " << fmt_num(SNR) << "\n"
         << "tFDR = " << fmt_num(TFDR) << ", K = " << NUM_RND_EXPERIMENTS
         << ", TLARS, STANDARD L-loop, BT with average linkage\n"
         << "Thread counts 1, 4 and 8 (OpenMP can run " << omp_get_max_threads() << " threads here)\n"
         << "Rule: workers x inner threads <= cores (8 performance cores on the reference machine)\n";
    out(head.str());

    std::vector<ResultRow> rows;
    part1_one_selection(out, rows);
    part2_mc_trials(num_MC, out, rows);

    save_csv(folder + stem + ".csv", rows);
    std::cout << "\n[Info] Results saved to: " << folder + stem << ".{txt,csv}\n";
    return 0;
}
