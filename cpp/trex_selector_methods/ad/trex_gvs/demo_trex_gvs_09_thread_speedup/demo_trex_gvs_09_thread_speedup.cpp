// ==============================================================================
// demo_trex_gvs_09_thread_speedup.cpp
// ==============================================================================
/**
 * @file demo_trex_gvs_09_thread_speedup.cpp
 *
 * @brief Thread speed-up of T-Rex+GVS: one selection on 1, 4 and 8 threads, and
 *        Monte Carlo trials on 1, 4 and 8 workers.
 *
 * @details Data: the Hastie DGP of demo 01 at its grid point SNR = 2, rho = 0.99
 *          (n = 200, p = 500, three active blocks of 50 variables). Selector: TENET with
 *          lambda2 rule CV_1SE_CCD, K = 20, tFDR = 0.1, corr_max = 0.98, single linkage.
 *          Part 1 times one selection serially and with max_inner_threads, max_outer_threads
 *          (parallel_rnd_experiments) and both at 4 and 8 threads: one warm-up, then the
 *          median of 3 runs. Part 2 runs TREX_NUM_MC trials (default 24) on 1, 4 and 8 OpenMP
 *          workers with a single-threaded selector. Workers times inner threads stay within
 *          the cores.
 */
// ==============================================================================

// std includes
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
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

// Suite helpers (Hastie DGP, GVS control defaults, TREX_NUM_MC)
#include "trex_gvs_dgps.hpp"
#include "trex_gvs_simulation_utils.hpp"


// ==============================================================================
// Namespace aliases
// ==============================================================================

using namespace gvs_demo;
namespace omp_utils = trex::utils::openmp;


// ==============================================================================
// Configuration
// ==============================================================================

/** @brief Scenario and selector settings of the demo (demo 01 values). */
struct ThreadDemoConfig {
    int n = 200;
    int p = 500;
    double snr = 2.0;
    double rho = 0.99;
    std::size_t K = 20;
    double tFDR = 0.1;
    double corr_max = 0.98;
    unsigned base_seed = 2026;
    int timed_runs = 3;
    std::size_t num_MC = num_mc(24);
    std::vector<int> thread_counts = {1, 4, 8};
};

/** @brief One thread option of Part 1: the fields of the control that get the thread count. */
struct ThreadOption {
    std::string name;
    bool outer;   ///< parallel_rnd_experiments + max_outer_threads
    bool inner;   ///< max_inner_threads
};

/** @brief One row of the Part 1 table. */
struct SelectionRow {
    std::string option;
    int threads = 1;
    double seconds = 0.0;
    double speedup = 1.0;
    std::string selection;
};

/** @brief One row of the Part 2 table. */
struct TrialsRow {
    int workers = 1;
    double seconds = 0.0;
    double speedup = 1.0;
    double mean_fdp = 0.0;
    double mean_tpp = 0.0;
};


// ==============================================================================
// Selector helpers
// ==============================================================================

/**
 * @brief Hastie data of the demo for one seed (rho -> sd_x as in demo 01).
 */
static GVSDGPResult make_data(const ThreadDemoConfig& cfg, unsigned seed) {
    const double sd_x = std::sqrt((1.0 - cfg.rho) / cfg.rho);
    return make_hastie_dgp(cfg.n, cfg.p, cfg.snr, sd_x, seed);
}

/**
 * @brief GVS control of the suite (TENET, CV_1SE_CCD) with seed = cv_seed = @p seed, serial.
 */
static TRexGVSControl make_control(const ThreadDemoConfig& cfg, unsigned seed) {
    TRexGVSControl ctrl;
    static_cast<TRexControl&>(ctrl) = make_gvs_trex_control(cfg.K);
    ctrl.gvs_type       = GVSType::EN;
    ctrl.lambda2_method = GVSLambda2Method::CV_1SE_CCD;
    ctrl.corr_max       = cfg.corr_max;
    ctrl.hc_linkage     = hac::LinkageMethod::SINGLE;
    ctrl.solver_type    = TSolverType::TENET;
    ctrl.tFDR           = cfg.tFDR;
    ctrl.seed           = static_cast<int>(seed);
    ctrl.cv_seed        = static_cast<int>(seed);
    ctrl.verbose        = false;
    return ctrl;
}

/** @brief @p ctrl with @p threads threads on the fields of @p option. */
static TRexGVSControl with_threads(TRexGVSControl ctrl, const ThreadOption& option, int threads) {
    ctrl.parallel_rnd_experiments = option.outer;
    if (option.outer) ctrl.max_outer_threads = threads;
    if (option.inner) ctrl.max_inner_threads = threads;
    return ctrl;
}

/**
 * @brief Construct and run one selector on @p dat.
 * @param seconds Receives the wall time from construction to the end of select().
 * @return The selected indices, sorted.
 */
static std::vector<std::size_t> run_selection(GVSDGPResult& dat, const TRexGVSControl& ctrl, double& seconds) {
    Eigen::Map<Eigen::MatrixXd> X_map(dat.X.data(), dat.X.rows(), dat.X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(dat.y.data(), dat.y.rows());

    const auto t0 = std::chrono::steady_clock::now();
    TRexGVSSelector selector(X_map, y_map, ctrl);
    selector.select();
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<std::size_t> selected = selector.get_selected_indices();
    std::sort(selected.begin(), selected.end());
    return selected;
}

/**
 * @brief Median wall time of @p runs selections.
 * @param selections Receives the selected set of every run.
 */
static double median_seconds(GVSDGPResult& dat, const TRexGVSControl& ctrl, int runs,
                             std::vector<std::vector<std::size_t>>& selections) {
    std::vector<double> times(static_cast<std::size_t>(runs));
    selections.clear();
    for (auto& seconds : times) selections.push_back(run_selection(dat, ctrl, seconds));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}


// ==============================================================================
// Part 1: one selection on 1, 4 and 8 threads
// ==============================================================================

/**
 * @brief Time one selection serially and with each thread option at 4 and 8 threads.
 * @return The serial row (the reference of speed-up and selection), then option x thread count.
 */
static std::vector<SelectionRow> part_1_one_selection(const ThreadDemoConfig& cfg) {
    const std::vector<ThreadOption> options = {
        {"max_inner_threads", false, true},
        {"max_outer_threads", true,  false},
        {"outer + inner",     true,  true},
    };
    auto dat = make_data(cfg, cfg.base_seed);
    const TRexGVSControl base = make_control(cfg, cfg.base_seed);

    double warm_up_seconds = 0.0;
    run_selection(dat, base, warm_up_seconds);  // untimed warm-up run

    std::vector<std::vector<std::size_t>> selections;
    const double serial_seconds = median_seconds(dat, base, cfg.timed_runs, selections);
    const std::vector<std::size_t> reference = selections.front();
    std::vector<SelectionRow> rows = {{"serial", cfg.thread_counts.front(), serial_seconds, 1.0, "reference"}};

    for (const auto& option : options) {
        for (std::size_t t = 1; t < cfg.thread_counts.size(); ++t) {
            const int threads = cfg.thread_counts[t];
            const double seconds = median_seconds(dat, with_threads(base, option, threads), cfg.timed_runs,
                                                  selections);
            const bool same = std::all_of(selections.begin(), selections.end(),
                                          [&](const auto& s) { return s == reference; });
            rows.push_back({option.name, threads, seconds, serial_seconds / seconds,
                            same ? "same selection" : "DIFFERENT selection"});
        }
    }
    return rows;
}


// ==============================================================================
// Part 2: Monte Carlo trials on 1, 4 and 8 workers
// ==============================================================================

/**
 * @brief Run cfg.num_MC trials on each worker count. Trial i uses seed base_seed + i for data and selector.
 *
 * The selector keeps its serial defaults, so the workers own the cores.
 */
static std::vector<TrialsRow> part_2_trials(const ThreadDemoConfig& cfg) {
    const int num_trials = static_cast<int>(cfg.num_MC);
    std::vector<TrialsRow> rows;
    double seconds_1 = 0.0;
    for (const int w : cfg.thread_counts) {
        std::vector<double> fdp(cfg.num_MC, 0.0), tpp(cfg.num_MC, 0.0);

        const auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(dynamic) num_threads(w)
        for (int i = 0; i < num_trials; ++i) {
            const unsigned seed = cfg.base_seed + static_cast<unsigned>(i);
            auto dat = make_data(cfg, seed);
            double trial_seconds = 0.0;
            const auto selected = run_selection(dat, make_control(cfg, seed), trial_seconds);
            fdp[static_cast<std::size_t>(i)] = metrics::fdp(selected, dat.true_support);
            tpp[static_cast<std::size_t>(i)] = metrics::tpp(selected, dat.true_support);
        }
        const auto t1 = std::chrono::steady_clock::now();

        TrialsRow row;
        row.workers  = w;
        row.seconds  = std::chrono::duration<double>(t1 - t0).count();
        row.mean_fdp = std::accumulate(fdp.begin(), fdp.end(), 0.0) / static_cast<double>(cfg.num_MC);
        row.mean_tpp = std::accumulate(tpp.begin(), tpp.end(), 0.0) / static_cast<double>(cfg.num_MC);
        if (w == cfg.thread_counts.front()) seconds_1 = row.seconds;
        row.speedup = seconds_1 / row.seconds;
        rows.push_back(row);
    }
    return rows;
}


// ==============================================================================
// Tables and files
// ==============================================================================

/** @brief Part 1 table as text. */
static std::string render_part_1(const ThreadDemoConfig& cfg, const std::vector<SelectionRow>& rows) {
    std::ostringstream os;
    os << "Part 1: one selection, median of " << cfg.timed_runs << " runs after one warm-up run\n"
       << "  " << std::left << std::setw(20) << "option" << std::right << std::setw(8) << "threads"
       << std::setw(11) << "time [s]" << std::setw(11) << "speed-up" << "   selection\n"
       << "  " << std::string(68, '-') << "\n";
    for (const auto& r : rows) {
        os << "  " << std::left << std::setw(20) << r.option << std::right << std::setw(8) << r.threads
           << std::fixed << std::setprecision(2) << std::setw(11) << r.seconds << std::setw(11) << r.speedup
           << "   " << r.selection << "\n";
    }
    return os.str();
}

/** @brief Part 2 table as text. */
static std::string render_part_2(const ThreadDemoConfig& cfg, const std::vector<TrialsRow>& rows) {
    std::ostringstream os;
    os << "Part 2: " << cfg.num_MC << " Monte Carlo trials, the selector single-threaded in each worker\n"
       << "  " << std::right << std::setw(7) << "workers" << std::setw(11) << "time [s]" << std::setw(11)
       << "speed-up" << std::setw(11) << "mean FDP" << std::setw(11) << "mean TPP" << "\n"
       << "  " << std::string(51, '-') << "\n";
    for (const auto& r : rows) {
        os << "  " << std::setw(7) << r.workers << std::fixed << std::setprecision(2) << std::setw(11) << r.seconds
           << std::setw(11) << r.speedup << std::setprecision(4) << std::setw(11) << r.mean_fdp
           << std::setw(11) << r.mean_tpp << "\n";
    }
    return os.str();
}

/**
 * @brief Write both tables to one TXT file and all rows to one CSV file in DEMO_OUTPUT_DIR.
 */
static void save_results(const std::string& header, const std::string& part_1, const std::string& part_2,
                         const std::vector<SelectionRow>& rows_1, const std::vector<TrialsRow>& rows_2) {
    const std::string dir(DEMO_OUTPUT_DIR);
    const std::string stem = "gvs_thread_speedup";
    std::filesystem::create_directories(dir);

    std::ofstream txt(dir + stem + ".txt");
    txt << header << "\n" << part_1 << "\n" << part_2;

    std::ofstream csv(dir + stem + ".csv");
    csv << "part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp\n" << std::fixed;
    for (const auto& r : rows_1)
        csv << "1," << r.option << "," << r.threads << "," << std::setprecision(4) << r.seconds << ","
            << r.speedup << "," << r.selection << ",,\n";
    for (const auto& r : rows_2)
        csv << "2,trial workers," << r.workers << "," << std::setprecision(4) << r.seconds << "," << r.speedup
            << ",," << std::setprecision(6) << r.mean_fdp << "," << r.mean_tpp << "\n";

    std::cout << "[Info] Results saved to: " << dir + stem << ".{txt,csv}\n";
}


// ==============================================================================
// Main
// ==============================================================================

int main() {

    std::cout.setf(std::ios::unitbuf);
    const ThreadDemoConfig cfg;

    std::ostringstream hdr;
    hdr << "Demo: T-Rex+GVS thread speed-up\n"
        << "Hastie DGP n = " << cfg.n << ", p = " << cfg.p << ", s = 150, SNR = " << fmt_num(cfg.snr)
        << ", rho = " << fmt_num(cfg.rho) << ", tFDR = " << fmt_num(cfg.tFDR) << ", K = " << cfg.K
        << ", TENET + CV_1SE_CCD, corr_max = " << fmt_num(cfg.corr_max) << "\n"
        << "Thread counts 1, 4 and 8 (OpenMP can run " << omp_utils::get_max_threads() << " threads here)\n"
        << "Rule: workers x inner threads <= cores (8 performance cores on the reference machine)\n";
    const std::string header = hdr.str();
    std::cout << header << "\n";

    const auto rows_1 = part_1_one_selection(cfg);
    const std::string part_1 = render_part_1(cfg, rows_1);
    std::cout << part_1 << "\n";

    const auto rows_2 = part_2_trials(cfg);
    const std::string part_2 = render_part_2(cfg, rows_2);
    std::cout << part_2 << "\n";

    save_results(header, part_1, part_2, rows_1, rows_2);
    return 0;
}
