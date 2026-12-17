// ==============================================================================
// demo_trex_scr_08_biobank_thread_speedup.cpp
// ==============================================================================
/**
 * @file demo_trex_scr_08_biobank_thread_speedup.cpp
 *
 * @brief Thread speed-up of the biobank Screen-TRex selector (Algorithm 1).
 *
 * @details One selection screens q = 5 phenotypes that share one design matrix. Per phenotype the selector runs
 *          the screening (K experiments at T = 1, L = p) with its bootstrap confidence interval, and the T-Rex
 *          selector as fallback when neither FDR estimate lies in [0.05, 0.15]. Part 1 times one selection with
 *          the thread options of the control at 1, 4 and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and
 *          8 workers with the selector single-threaded inside each worker.
 */
// ==============================================================================

// std includes
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// OpenMP compatibility layer
#include <utils/openmp/utils_openmp.hpp>

// T-Rex includes
#include <utils/datageneration/utils_datagen.hpp>

// Biobank Screen-TRex demo infrastructure (makeBiobankControl, metrics)
#include "../trex_screening_simulation_utils.hpp"


// ==============================================================================
// Namespace aliases
// ==============================================================================

namespace datagen = trex::utils::datageneration::datagen;
using namespace scr_demo;

using BiobankControl = tbs::TRexBiobankScreeningControl;
using BiobankResults = std::vector<tbs::TRexBiobankScreeningResult>;
using Clock          = std::chrono::steady_clock;


// ==============================================================================
// Settings
// ==============================================================================

// Multi-phenotype study of demo 04: q phenotypes share one design matrix
static constexpr Eigen::Index N_OBS      = 300;    // observations
static constexpr Eigen::Index P_VARS     = 1'000;  // predictors
static constexpr std::size_t  Q_PHENO    = 5;      // phenotypes per selection
static constexpr std::size_t  S_TRUE     = 5;      // true support size per phenotype
static constexpr double       SNR        = 1.0;
static constexpr int          SEED_BASE  = 1000;   // trial t: data and selector seed 1000 + t, Part 1 is trial 0
static constexpr std::size_t  NUM_MC     = 24;     // Part 2 trials, full rounds on 4 and 8 workers
static constexpr int          TIMED_RUNS = 3;      // Part 1: median of 3 runs

static const std::vector<int> THREAD_COUNTS = {1, 4, 8};


// ==============================================================================
// Thread options and helpers
// ==============================================================================

/** @brief One thread option of Part 1: the fields of the control that get the thread count. */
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

/** @brief One trial: q phenotypes on one design matrix and their true supports. */
struct BiobankTrial {
    Eigen::MatrixXd                       X;          ///< Design matrix (n x p)
    Eigen::MatrixXd                       Y;          ///< Phenotypes (n x q)
    std::vector<std::vector<std::size_t>> supports;   ///< True support per phenotype (0-based)
};

/** @brief Seconds since @p start. */
static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

/** @brief Monte Carlo trials: TREX_NUM_MC when set (smoke runs), else @p value. */
static std::size_t num_mc(std::size_t value) {
    const char* env = std::getenv("TREX_NUM_MC");
    const long n = (env != nullptr) ? std::strtol(env, nullptr, 10) : 0;
    return n > 0 ? static_cast<std::size_t>(n) : value;
}

/**
 * @brief Draw trial t. X comes from the seed 1000 + t, the support and the noise of phenotype k from
 *        500000 + q * seed + k and 600000 + q * seed + k.
 * @param trial Trial index (0-based).
 */
static BiobankTrial make_trial(std::size_t trial) {
    const int seed = SEED_BASE + static_cast<int>(trial);
    BiobankTrial t;
    t.Y.resize(N_OBS, static_cast<Eigen::Index>(Q_PHENO));
    for (std::size_t k = 0; k < Q_PHENO; ++k) {
        const int phen = static_cast<int>(Q_PHENO) * seed + static_cast<int>(k);
        std::mt19937 rng(static_cast<unsigned>(500000 + phen));
        std::uniform_int_distribution<std::size_t> pick(0, static_cast<std::size_t>(P_VARS) - 1);
        std::vector<std::size_t> support;
        while (support.size() < S_TRUE) {
            const std::size_t j = pick(rng);
            if (std::find(support.begin(), support.end(), j) == support.end()) support.push_back(j);
        }
        std::sort(support.begin(), support.end());

        datagen::SyntheticData data(N_OBS, P_VARS, /*num_dummies=*/0, support, std::vector<double>(S_TRUE, 1.0),
                                    SNR, /*seed=*/600000 + phen, /*X_seed=*/seed, /*dummy_seed=*/-1);
        if (k == 0) t.X = data.get_X();
        t.Y.col(static_cast<Eigen::Index>(k)) = data.get_y();
        t.supports.push_back(std::move(support));
    }
    return t;
}

/**
 * @brief The suite's biobank control (makeBiobankControl: K = 20, R_boot = 1000, TLARS, STANDARD), serial.
 * @param seed Selector seed (phenotype k runs with seed + k), so a selection does not depend on the threads.
 */
static BiobankControl make_control(int seed) {
    BiobankControl ctrl = makeBiobankControl(/*use_mmap=*/false);
    ctrl.seed    = seed;
    ctrl.verbose = false;
    return ctrl;
}

/** @brief @p ctrl with @p threads threads on the fields of @p option. */
static BiobankControl with_threads(BiobankControl ctrl, const ThreadOption& option, int threads) {
    ctrl.parallel_rnd_experiments = option.outer;
    if (option.outer) ctrl.max_outer_threads = threads;
    if (option.inner) ctrl.max_inner_threads = threads;
    return ctrl;
}

/**
 * @brief Screen every phenotype on a copy of the data (the inner selectors standardize X in place).
 * @param seconds Receives the wall time of construction and select(), the copy excluded.
 * @return One result per phenotype.
 */
static BiobankResults run_selection(const BiobankTrial& trial, const BiobankControl& ctrl, double& seconds) {
    BiobankTrial run = trial;
    Eigen::Map<Eigen::MatrixXd> X_map(run.X.data(), run.X.rows(), run.X.cols());
    Eigen::Map<Eigen::MatrixXd> Y_map(run.Y.data(), run.Y.rows(), run.Y.cols());
    const auto start = Clock::now();
    tbs::TRexBiobankScreeningSelector selector(X_map, Y_map, ctrl);
    BiobankResults results = selector.select();
    seconds = seconds_since(start);
    return results;
}

/**
 * @brief Median wall time of TIMED_RUNS selections.
 * @param results Receives the results of the last run.
 */
static double median_seconds(const BiobankTrial& trial, const BiobankControl& ctrl, BiobankResults& results) {
    std::vector<double> times(TIMED_RUNS);
    for (auto& seconds : times) results = run_selection(trial, ctrl, seconds);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

/** @brief True if two runs route and select alike for every phenotype. */
static bool same_selection(const BiobankResults& a, const BiobankResults& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (a[k].method_used != b[k].method_used || a[k].selected_indices != b[k].selected_indices) return false;
    }
    return true;
}

/** @brief Dual output (console and TXT file) and the rows of the CSV. */
struct Report {
    std::ofstream      txt;
    std::ostringstream csv;

    /** @brief Print to the console and the TXT file. */
    void out(const std::string& text) {
        std::cout << text;
        if (txt.is_open()) txt << text;
    }
};


// ==============================================================================
// Part 1: one selection with the thread options of the control
// ==============================================================================

/**
 * @brief Time one selection (trial 0) serially and with each thread option at 4 and 8 threads.
 * @param rep Dual output and CSV rows.
 */
static void part1_one_selection(Report& rep) {
    const BiobankTrial trial = make_trial(0);
    const BiobankControl base = make_control(SEED_BASE);

    std::ostringstream head;
    head << "\nPart 1: one selection of " << Q_PHENO << " phenotypes, median of " << TIMED_RUNS
         << " runs after one warm-up run\n"
         << "  " << std::left << std::setw(20) << "option" << std::right << std::setw(8) << "threads"
         << std::setw(11) << "time [s]" << std::setw(11) << "speed-up" << "   selection\n"
         << "  " << std::string(68, '-') << "\n";
    rep.out(head.str());

    const auto add_row = [&](const std::string& option, int threads, double seconds, double speedup,
                             const std::string& selection) {
        std::ostringstream ss;
        ss << "  " << std::left << std::setw(20) << option << std::right << std::setw(8) << threads
           << std::fixed << std::setprecision(2) << std::setw(11) << seconds << std::setw(11) << speedup
           << "   " << selection << "\n";
        rep.out(ss.str());
        rep.csv << "1," << option << "," << threads << "," << std::setprecision(4) << seconds << "," << speedup
                << "," << selection << ",,\n";
    };

    double warm_up_seconds = 0.0;
    run_selection(trial, base, warm_up_seconds);  // untimed warm-up run

    BiobankResults reference;
    const double serial_seconds = median_seconds(trial, base, reference);
    add_row("serial", THREAD_COUNTS.front(), serial_seconds, 1.0, "reference");

    for (const auto& option : THREAD_OPTIONS) {
        for (std::size_t t = 1; t < THREAD_COUNTS.size(); ++t) {
            BiobankResults results;
            const double seconds = median_seconds(trial, with_threads(base, option, THREAD_COUNTS[t]), results);
            add_row(option.name, THREAD_COUNTS[t], seconds, serial_seconds / seconds,
                    same_selection(results, reference) ? "same selection" : "DIFFERENT selection");
        }
    }

    // Which phenotypes the screening settled and which went to the fallback
    std::map<std::string, int> routes;
    for (const auto& r : reference) ++routes[r.method_used];
    std::ostringstream ss;
    std::string sep = "  Routes at 1 thread: ";
    for (const auto& [method, count] : routes) {
        ss << sep << count << " x " << method;
        sep = ", ";
    }
    rep.out(ss.str() + "\n");
}


// ==============================================================================
// Part 2: Monte Carlo trials across workers
// ==============================================================================

/**
 * @brief Run the trials on 1, 4 and 8 OpenMP workers, the selector serial inside each worker.
 * @param num_MC Number of trials.
 * @param rep    Dual output and CSV rows.
 */
static void part2_mc_trials(std::size_t num_MC, Report& rep) {
    const int trials = static_cast<int>(num_MC);
    const std::size_t slots = num_MC * Q_PHENO;
    double serial_seconds = 0.0;

    std::ostringstream head;
    head << "\nPart 2: " << num_MC << " Monte Carlo trials of " << Q_PHENO
         << " phenotypes, the selector single-threaded in each worker\n"
         << "  " << std::right << std::setw(7) << "workers" << std::setw(11) << "time [s]" << std::setw(11)
         << "speed-up" << std::setw(11) << "mean FDP" << std::setw(11) << "mean TPP" << "\n"
         << "  " << std::string(51, '-') << "\n";
    rep.out(head.str());

    for (const int workers : THREAD_COUNTS) {
        std::vector<double> fdp(slots, 0.0), tpp(slots, 0.0);
        const auto start = Clock::now();

        #pragma omp parallel for schedule(dynamic) num_threads(workers)
        for (int mc = 0; mc < trials; ++mc) {
            const auto trial_index = static_cast<std::size_t>(mc);
            const BiobankTrial trial = make_trial(trial_index);
            double trial_seconds = 0.0;
            const auto results = run_selection(trial, make_control(SEED_BASE + mc), trial_seconds);
            for (std::size_t k = 0; k < Q_PHENO; ++k) {
                fdp[trial_index * Q_PHENO + k] = metrics::fdp(results[k].selected_indices, trial.supports[k]);
                tpp[trial_index * Q_PHENO + k] = metrics::tpp(results[k].selected_indices, trial.supports[k]);
            }
        }

        const double seconds = seconds_since(start);
        if (workers == THREAD_COUNTS.front()) serial_seconds = seconds;
        const double mean_fdp = std::accumulate(fdp.begin(), fdp.end(), 0.0) / static_cast<double>(slots);
        const double mean_tpp = std::accumulate(tpp.begin(), tpp.end(), 0.0) / static_cast<double>(slots);

        std::ostringstream ss;
        ss << "  " << std::setw(7) << workers << std::fixed << std::setprecision(2) << std::setw(11) << seconds
           << std::setw(11) << serial_seconds / seconds << std::setprecision(4) << std::setw(11) << mean_fdp
           << std::setw(11) << mean_tpp << "\n";
        rep.out(ss.str());
        rep.csv << "2,trial workers," << workers << "," << std::setprecision(4) << seconds << ","
                << serial_seconds / seconds << ",," << std::setprecision(6) << mean_fdp << "," << mean_tpp << "\n";
    }
}


// ==============================================================================
// Main
// ==============================================================================

int main() {

    std::cout.setf(std::ios::unitbuf);

    const std::string folder = DEMO_OUTPUT_DIR;
    std::filesystem::create_directories(folder);
    const std::string stem = "biobank_thread_speedup_n" + std::to_string(N_OBS) + "_p" + std::to_string(P_VARS) +
                             "_q" + std::to_string(Q_PHENO);
    Report rep;
    rep.txt.open(folder + stem + ".txt");
    rep.csv << "part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp\n" << std::fixed;

    std::ostringstream head;
    head << "Demo: biobank Screen-TRex thread speed-up\n"
         << "n = " << N_OBS << ", p = " << P_VARS << ", q = " << Q_PHENO << " phenotypes sharing X, s = " << S_TRUE
         << ", SNR = " << SNR << ", K = 20, R_boot = 1000, TLARS, STANDARD L-loop\n"
         << "Thread counts 1, 4 and 8 (OpenMP can run " << omp_get_max_threads() << " threads here)\n"
         << "Rule: workers x inner threads <= cores (8 performance cores on the reference machine)\n";
    rep.out(head.str());

    part1_one_selection(rep);
    part2_mc_trials(num_mc(NUM_MC), rep);

    std::ofstream(folder + stem + ".csv") << rep.csv.str();
    std::cout << "\n[Info] Results saved to simulation_results/data/" << stem << ".{txt,csv}\n";
    return 0;
}
// ==============================================================================
