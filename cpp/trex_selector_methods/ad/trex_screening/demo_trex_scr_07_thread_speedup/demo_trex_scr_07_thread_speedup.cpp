// ==============================================================================
// demo_trex_scr_07_thread_speedup.cpp
// ==============================================================================
/**
 * @file demo_trex_scr_07_thread_speedup.cpp
 *
 * @brief Thread speed-up of the Screen-TRex selector (TRexScreeningSelector).
 *
 * @details Part 1 times one selection serially and with each thread option of
 *          the selector at 4 and 8 threads. Part 2 runs Monte Carlo trials on 1, 4 and 8
 *          OpenMP workers with the selector single-threaded inside. The data
 *          model is the i.i.d. Gaussian design of demo 01 (n = 300, p = 1000).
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
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// OpenMP compatibility layer
#include <utils/openmp/utils_openmp.hpp>

// Screen-TRex demo utilities (data model, controls, selector types)
#include "../trex_screening_simulation_utils.hpp"


// ==============================================================================
// Namespace aliases
// ==============================================================================

using namespace scr_demo;


// ==============================================================================
// Scenario, thread options and output
// ==============================================================================

/** @brief Scenario of both parts: the i.i.d. design of demo 01 at SNR 1. */
struct Scenario {
    std::size_t n            = 300;
    std::size_t p            = 1000;
    std::size_t support_size = 10;
    double      snr          = 1.0;
    std::size_t K            = 20;
    unsigned    base_seed    = 24;          ///< trial mc: data and selector seed base_seed + mc
    std::vector<int> thread_counts{1, 4, 8};
    int         timed_runs   = 3;           ///< Part 1: median of this many runs after one warm-up
};

/** @brief One thread option of Part 1: the fields of the control that get the thread count. */
struct ThreadOption {
    std::string name;
    bool        outer;   ///< parallel_rnd_experiments + max_outer_threads
    bool        inner;   ///< max_inner_threads
};

/** @brief All thread fields at 1: the reference of Part 1 and the selector of every Part 2 trial. */
const ThreadOption serial_option{"serial", false, false};

/** @brief The options of Part 1, each at 4 and 8 threads. */
const std::vector<ThreadOption> thread_options = {
    {"max_inner_threads", false, true},
    {"max_outer_threads", true,  false},
    {"outer + inner",     true,  true},
};

/** @brief Console and TXT text plus the CSV rows of both parts. */
struct Output {
    std::ostringstream txt;
    std::ostringstream csv;

    /** @brief Print to the console and keep the text for the TXT file. */
    void print(const std::string& text) {
        std::cout << text;
        txt << text;
    }
};


// ==============================================================================
// Selector helpers
// ==============================================================================

/**
 * @brief Control of Ordinary Screen-TRex (TLARS, STANDARD dummies) with one thread option.
 *
 * @param sc      Scenario.
 * @param option  Thread option.
 * @param threads Thread count of the option.
 * @param seed    Seed of the selector.
 * @return        The control.
 */
TRexScreeningControl make_control(const Scenario& sc, const ThreadOption& option, int threads, unsigned seed) {
    TRexScreeningControl ctrl = make_screen_control();
    static_cast<TRexControl&>(ctrl) = make_trex_control(sc.K);
    ctrl.parallel_rnd_experiments = option.outer;
    ctrl.max_outer_threads        = option.outer ? threads : 1;
    ctrl.max_inner_threads        = option.inner ? threads : 1;
    ctrl.seed                     = static_cast<int>(seed);
    ctrl.verbose                  = false;
    return ctrl;
}

/**
 * @brief Run one selection on a copy of the data (the selector standardizes X in place).
 *
 * @param dat  Data of one trial.
 * @param ctrl Control of the selector.
 * @return     Selected indices and the wall time of construction and select() in seconds.
 */
std::pair<std::vector<std::size_t>, double> run_selection(const ScrDGPData& dat, const TRexScreeningControl& ctrl) {
    Eigen::MatrixXd X = dat.X;
    Eigen::VectorXd y = dat.y;
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    const auto start = std::chrono::steady_clock::now();
    TRexScreeningSelector selector(X_map, y_map, ctrl);
    selector.select();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return {selector.get_selected_indices(), seconds};
}


// ==============================================================================
// Part 1: one selection, serial and each thread option at 4 and 8 threads
// ==============================================================================

/**
 * @brief Median wall time of the timed runs of one control.
 *
 * @param sc       Scenario.
 * @param dat      Data of the selection.
 * @param ctrl     Control of the selector.
 * @param selected Receives the selected set of the last run.
 * @return         Median wall time in seconds.
 */
double median_seconds(const Scenario& sc, const ScrDGPData& dat, const TRexScreeningControl& ctrl,
                      std::vector<std::size_t>& selected) {
    std::vector<double> times;
    for (int r = 0; r < sc.timed_runs; ++r) {
        auto [run_selected, seconds] = run_selection(dat, ctrl);
        selected = std::move(run_selected);
        times.push_back(seconds);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

/**
 * @brief Time one selection serially and with each thread option at 4 and 8 threads.
 *
 * @param sc  Scenario.
 * @param out Output collector.
 */
void part1_one_selection(const Scenario& sc, Output& out) {
    const ScrDGPData dat = make_iid_dgp(sc.n, sc.p, sc.support_size, sc.snr, false, sc.base_seed);

    std::ostringstream hdr;
    hdr << "\nPart 1: one selection, median of " << sc.timed_runs << " runs after one warm-up run\n"
        << "  " << std::left << std::setw(20) << "option" << std::right << std::setw(8) << "threads"
        << std::setw(11) << "time [s]" << std::setw(11) << "speed-up" << "   selection\n"
        << "  " << std::string(68, '-') << "\n";
    out.print(hdr.str());

    const auto add_row = [&](const std::string& option, int threads, double seconds, double speedup,
                             const std::string& selection) {
        std::ostringstream row;
        row << "  " << std::left << std::setw(20) << option << std::right << std::setw(8) << threads
            << std::fixed << std::setprecision(3) << std::setw(11) << seconds << std::setprecision(2)
            << std::setw(11) << speedup << "   " << selection << "\n";
        out.print(row.str());
        out.csv << "1," << option << "," << threads << "," << std::fixed << std::setprecision(4) << seconds << ","
                << std::setprecision(2) << speedup << "," << selection << ",,\n";
    };

    const auto serial_ctrl = make_control(sc, serial_option, 1, sc.base_seed);
    run_selection(dat, serial_ctrl);  // untimed warm-up run
    std::vector<std::size_t> reference;
    const double serial_seconds = median_seconds(sc, dat, serial_ctrl, reference);
    add_row(serial_option.name, 1, serial_seconds, 1.0, "reference");

    for (const auto& option : thread_options) {
        for (const int threads : sc.thread_counts) {
            if (threads == 1) continue;
            std::vector<std::size_t> selected;
            const double seconds = median_seconds(sc, dat, make_control(sc, option, threads, sc.base_seed), selected);
            add_row(option.name, threads, seconds, serial_seconds / seconds,
                    selected == reference ? "same selection" : "DIFFERENT selection");
        }
    }
}


// ==============================================================================
// Part 2: Monte Carlo trials on 1, 4 and 8 workers
// ==============================================================================

/**
 * @brief Run the Monte Carlo trials on 1, 4 and 8 OpenMP workers, the selector single-threaded inside.
 *
 * @param sc     Scenario.
 * @param num_mc Number of trials.
 * @param out    Output collector.
 */
void part2_monte_carlo(const Scenario& sc, std::size_t num_mc, Output& out) {
    std::ostringstream hdr;
    hdr << "\nPart 2: " << num_mc << " Monte Carlo trials, the selector single-threaded in each worker\n"
        << "  " << std::setw(7) << "workers" << std::setw(11) << "time [s]" << std::setw(11) << "speed-up"
        << std::setw(11) << "mean FDP" << std::setw(11) << "mean TPP" << "\n"
        << "  " << std::string(51, '-') << "\n";
    out.print(hdr.str());

    const int trials = static_cast<int>(num_mc);
    double time_one_worker = 0.0;
    for (const int workers : sc.thread_counts) {
        std::vector<double> fdp(num_mc, 0.0);
        std::vector<double> tpp(num_mc, 0.0);

        const auto start = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(dynamic) num_threads(workers)
        for (int mc = 0; mc < trials; ++mc) {
            const unsigned seed = sc.base_seed + static_cast<unsigned>(mc);
            const ScrDGPData dat = make_iid_dgp(sc.n, sc.p, sc.support_size, sc.snr, false, seed);
            const auto selected = run_selection(dat, make_control(sc, serial_option, 1, seed)).first;
            fdp[static_cast<std::size_t>(mc)] = metrics::fdp(selected, dat.true_support);
            tpp[static_cast<std::size_t>(mc)] = metrics::tpp(selected, dat.true_support);
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        if (workers == 1) time_one_worker = seconds;
        double mean_fdp = 0.0;
        double mean_tpp = 0.0;
        for (std::size_t mc = 0; mc < num_mc; ++mc) {
            mean_fdp += fdp[mc] / static_cast<double>(num_mc);
            mean_tpp += tpp[mc] / static_cast<double>(num_mc);
        }

        std::ostringstream row;
        row << "  " << std::setw(7) << workers << std::fixed << std::setprecision(3) << std::setw(11) << seconds
            << std::setprecision(2) << std::setw(11) << time_one_worker / seconds << std::setprecision(4)
            << std::setw(11) << mean_fdp << std::setw(11) << mean_tpp << "\n";
        out.print(row.str());
        out.csv << "2,trial workers," << workers << "," << std::fixed << std::setprecision(4) << seconds << ","
                << std::setprecision(2) << time_one_worker / seconds << ",," << std::setprecision(6) << mean_fdp
                << "," << mean_tpp << "\n";
    }
}


// ==============================================================================
// Main
// ==============================================================================

int main() {

    std::cout.setf(std::ios::unitbuf);

    const Scenario sc;
    const char* env_mc = std::getenv("TREX_NUM_MC");
    const std::size_t num_mc = (env_mc != nullptr && std::atoi(env_mc) > 0) ? std::strtoul(env_mc, nullptr, 10) : 24;

    Output out;
    std::ostringstream head;
    head << std::string(70, '=') << "\n"
         << "Demo: Screen-TRex thread speed-up\n"
         << std::string(70, '=') << "\n"
         << "Data: i.i.d. Gaussian, n = " << sc.n << ", p = " << sc.p << ", " << sc.support_size
         << " active, SNR = " << sc.snr << "; Ordinary Screen-TRex, TLARS, K = " << sc.K << "\n"
         << "Threads: 1, 4, 8 (" << omp_get_num_procs() << " processors); workers x inner threads stay within "
         << "the cores (8 on the reference machine)\n";
    out.print(head.str());
    out.csv << "part,option,threads,time_s,speedup,selection,mean_fdp,mean_tpp\n";

    part1_one_selection(sc, out);
    part2_monte_carlo(sc, num_mc, out);

    const std::string folder = DEMO_OUTPUT_DIR;
    const std::string stem = "scr_thread_speedup_n" + std::to_string(sc.n) + "_p" + std::to_string(sc.p);
    std::filesystem::create_directories(folder);
    std::ofstream(folder + stem + ".txt") << out.txt.str();
    std::ofstream(folder + stem + ".csv") << out.csv.str();
    std::cout << "\n[Info] Results saved to: " << folder + stem + ".{txt,csv}\n";

    return 0;
}
