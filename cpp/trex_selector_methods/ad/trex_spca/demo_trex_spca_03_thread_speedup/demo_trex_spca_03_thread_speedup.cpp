// ==============================================================================
// demo_trex_spca_03_thread_speedup.cpp
// ==============================================================================
/**
 * @file demo_trex_spca_03_thread_speedup.cpp
 *
 * @brief Thread speed-up of the T-Rex sparse PCA selector.
 *
 * @details Part 1 times one selection with the thread options of TRexSPCAControl
 *          at 1, 4 and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and
 *          8 workers with the selector single-threaded inside each worker.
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

// OpenMP compatibility layer
#include <utils/openmp/utils_openmp.hpp>

// Demo utilities (factor model, center_columns, evaluate_spca; includes trex_spca.hpp)
#include "../trex_spca_sim_utils.hpp"


// ==============================================================================
// Namespace aliases
// ==============================================================================

using spca_sim::DataGenerator;
using spca_sim::FactorModelData;
using spca_sim::TRexSPCAControl;
using spca_sim::TRexSPCAResult;
using spca_sim::TRexSPCASelector;

using Clock   = std::chrono::steady_clock;
using PrintFn = std::function<void(const std::string&)>;
using ActiveSets = std::vector<std::vector<Eigen::Index>>;


// ==============================================================================
// Settings
// ==============================================================================

// Scenario of demo 01 at its grid point SNR = 0 dB: three factors, three components
static constexpr Eigen::Index N_OBS       = 50;     // observations
static constexpr Eigen::Index P_VARS      = 100;    // variables
static constexpr Eigen::Index P1_ACTIVE   = 5;      // non-zero loadings per factor
static constexpr Eigen::Index NUM_FACTORS = 3;      // factors of the data, components of the selector
static constexpr Eigen::Index POOL_SIZE   = 30;     // shared pool of the factor supports
static constexpr double       SNR_DB      = 0.0;
static constexpr double       TFDR        = 0.1;
static constexpr unsigned     SEED_OFFSET = 42;     // trial mc: data and selector seed 42 + 1000 mc
static constexpr unsigned     SEED_BAND   = 1'000;  // Part 1 uses the seed of trial 0
static constexpr std::size_t  NUM_MC      = 24;     // Part 2 trials, full rounds on 4 and 8 workers
static constexpr int          TIMED_RUNS  = 3;      // Part 1: median of 3 runs

static const std::vector<int> THREAD_COUNTS = {1, 4, 8};


// ==============================================================================
// Thread options and helpers
// ==============================================================================

/** @brief One thread option of Part 1: the fields of TRexSPCAControl that get the thread count. */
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
    double      mean_pev = -1.0;
};

/** @brief Seconds since @p start. */
static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

/** @brief Seed of trial @p mc (data and selector). */
static unsigned trial_seed(int mc) {
    return SEED_OFFSET + SEED_BAND * static_cast<unsigned>(mc);
}

/** @brief Centered data of one seed from the sparse factor model of the suite. */
static FactorModelData make_data(unsigned seed) {
    FactorModelData dat = DataGenerator::generate_sparse_factor_model(
        N_OBS, P_VARS, P1_ACTIVE, NUM_FACTORS, SNR_DB, POOL_SIZE, seed);
    spca_sim::center_columns(dat.X);
    return dat;
}

/**
 * @brief Selector control of the demo: the defaults of TRexSPCAControl (TENET_AUG, lambda2 by CV_1SE_CCD over
 *        1,000 values, K = 20, ACTIVE_SET), serial.
 * @param seed Selector seed, so a selection does not depend on the thread count.
 */
static TRexSPCAControl make_control(int seed) {
    TRexSPCAControl ctrl;
    ctrl.M    = NUM_FACTORS;
    ctrl.tFDR = TFDR;
    ctrl.seed = seed;
    return ctrl;
}

/** @brief @p ctrl with @p threads threads on the fields of @p option. */
static TRexSPCAControl with_threads(TRexSPCAControl ctrl, const ThreadOption& option, int threads) {
    ctrl.parallel_rnd_experiments = option.outer;
    if (option.outer) ctrl.max_outer_threads = threads;
    if (option.inner) ctrl.max_inner_threads = threads;
    return ctrl;
}

/**
 * @brief Run one selection on a copy of the data (the selector centers X in place).
 * @param seconds Receives the wall time of construction and select(), the copy excluded.
 * @return The result, with the active set of each component sorted.
 */
static TRexSPCAResult run_selection(const Eigen::MatrixXd& X, const TRexSPCAControl& ctrl, double& seconds) {
    Eigen::MatrixXd X_run = X;
    Eigen::Map<Eigen::MatrixXd> X_map(X_run.data(), X_run.rows(), X_run.cols());
    const auto start = Clock::now();
    TRexSPCASelector selector(X_map, ctrl);
    TRexSPCAResult result = selector.select();
    seconds = seconds_since(start);
    for (auto& active_set : result.active_sets) std::sort(active_set.begin(), active_set.end());
    return result;
}

/**
 * @brief Median wall time of TIMED_RUNS selections.
 * @param selected Receives the active sets of the last run.
 */
static double median_seconds(const Eigen::MatrixXd& X, const TRexSPCAControl& ctrl, ActiveSets& selected) {
    std::vector<double> times(TIMED_RUNS);
    for (auto& seconds : times) selected = run_selection(X, ctrl, seconds).active_sets;
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}


// ==============================================================================
// Part 1: one selection with the thread options of TRexSPCAControl
// ==============================================================================

/**
 * @brief Time one selection serially and with each thread option at 4 and 8 threads.
 * @param out  Dual output (console and TXT file).
 * @param rows Receives the table rows.
 */
static void part1_one_selection(const PrintFn& out, std::vector<ResultRow>& rows) {
    const FactorModelData dat = make_data(trial_seed(0));
    const TRexSPCAControl base = make_control(static_cast<int>(trial_seed(0)));

    double warm_up_seconds = 0.0;
    run_selection(dat.X, base, warm_up_seconds);  // untimed warm-up run

    ActiveSets reference;
    const double serial_seconds = median_seconds(dat.X, base, reference);
    rows.push_back({1, "serial", THREAD_COUNTS.front(), serial_seconds, 1.0, "reference"});

    for (const auto& option : THREAD_OPTIONS) {
        for (std::size_t t = 1; t < THREAD_COUNTS.size(); ++t) {
            ActiveSets selected;
            const double seconds = median_seconds(dat.X, with_threads(base, option, THREAD_COUNTS[t]), selected);
            rows.push_back({1, option.name, THREAD_COUNTS[t], seconds, serial_seconds / seconds,
                            selected == reference ? "same selection" : "DIFFERENT selection"});
        }
    }

    std::ostringstream ss;
    ss << "\nPart 1: one selection, median of " << TIMED_RUNS << " runs after one warm-up run\n"
       << "  " << std::left << std::setw(20) << "option" << std::right << std::setw(8) << "threads"
       << std::setw(11) << "time [s]" << std::setw(11) << "speed-up" << "   selection\n"
       << "  " << std::string(68, '-') << "\n";
    for (const auto& row : rows) {
        ss << "  " << std::left << std::setw(20) << row.option << std::right << std::setw(8) << row.threads
           << std::fixed << std::setprecision(2) << std::setw(11) << row.seconds << std::setw(11) << row.speedup
           << "   " << row.selection << "\n";
    }
    out(ss.str());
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
    std::vector<ResultRow> part_rows;

    for (const int workers : THREAD_COUNTS) {
        std::vector<double> fdp(num_MC, 0.0), tpp(num_MC, 0.0), pev(num_MC, 0.0);
        const auto start = Clock::now();

        #pragma omp parallel for schedule(dynamic) num_threads(workers)
        for (int mc = 0; mc < trials; ++mc) {
            const unsigned seed = trial_seed(mc);
            const FactorModelData dat = make_data(seed);
            double seconds = 0.0;
            const TRexSPCAResult res = run_selection(dat.X, make_control(static_cast<int>(seed)), seconds);
            // support FDP and TPP of the first component, PEV of all components (suite evaluator)
            const auto metrics = spca_sim::evaluate_spca(dat.X, res.V, res.Z, dat.V);
            const auto i = static_cast<std::size_t>(mc);
            fdp[i] = metrics.fdr;
            tpp[i] = metrics.tpr;
            pev[i] = metrics.pev;
        }

        const double seconds = seconds_since(start);
        if (workers == THREAD_COUNTS.front()) serial_seconds = seconds;
        ResultRow row{2, "trial workers", workers, seconds, serial_seconds / seconds, ""};
        const auto dMC = static_cast<double>(num_MC);
        row.mean_fdp = std::accumulate(fdp.begin(), fdp.end(), 0.0) / dMC;
        row.mean_tpp = std::accumulate(tpp.begin(), tpp.end(), 0.0) / dMC;
        row.mean_pev = std::accumulate(pev.begin(), pev.end(), 0.0) / dMC;
        part_rows.push_back(row);
    }

    std::ostringstream ss;
    ss << "\nPart 2: " << num_MC << " Monte Carlo trials, the selector single-threaded in each worker\n"
       << "  " << std::right << std::setw(7) << "workers" << std::setw(11) << "time [s]" << std::setw(11)
       << "speed-up" << std::setw(11) << "mean FDP" << std::setw(11) << "mean TPP" << std::setw(11) << "mean PEV"
       << "\n  " << std::string(62, '-') << "\n";
    for (const auto& row : part_rows) {
        ss << "  " << std::setw(7) << row.threads << std::fixed << std::setprecision(2) << std::setw(11)
           << row.seconds << std::setw(11) << row.speedup << std::setprecision(4) << std::setw(11) << row.mean_fdp
           << std::setw(11) << row.mean_tpp << std::setw(11) << row.mean_pev << "\n";
    }
    out(ss.str());
    rows.insert(rows.end(), part_rows.begin(), part_rows.end());
}


// ==============================================================================
// Output: CSV of both tables
// ==============================================================================

/** @brief Write the rows of both parts as a CSV (empty fields where a column does not apply). */
static void save_csv(const std::string& path, const std::vector<ResultRow>& rows) {
    std::ofstream csv(path);
    csv << "part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp,mean_pev\n" << std::fixed;
    for (const auto& row : rows) {
        csv << row.part << "," << row.option << "," << row.threads << "," << std::setprecision(4) << row.seconds
            << "," << row.speedup << "," << row.selection << ",";
        if (row.part == 2) csv << std::setprecision(6) << row.mean_fdp << "," << row.mean_tpp << "," << row.mean_pev;
        else csv << ",,";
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
    const std::string stem = "demo_trex_spca_03_thread_speedup";
    std::ofstream txt(folder + stem + ".txt");
    const PrintFn out = [&](const std::string& text) {
        std::cout << text;
        if (txt.is_open()) txt << text;
    };

    // Trial count, TREX_NUM_MC for smoke runs
    const int env_mc = std::getenv("TREX_NUM_MC") ? std::atoi(std::getenv("TREX_NUM_MC")) : 0;
    const std::size_t num_MC = env_mc > 0 ? static_cast<std::size_t>(env_mc) : NUM_MC;

    std::ostringstream head;
    head << "Demo: T-Rex SPCA selector thread speed-up\n"
         << "n = " << N_OBS << ", p = " << P_VARS << ", M = " << NUM_FACTORS << " factors and components, p1 = "
         << P1_ACTIVE << ", SNR = " << SNR_DB << " dB, tFDR = " << TFDR << "\n"
         << "Selector: K = 20, TENET_AUG, lambda2 by CV_1SE_CCD over 1000 values, ACTIVE_SET\n"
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
