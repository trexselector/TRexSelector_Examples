// ============================================================================
// demo_ts_12_tafs.cpp
// ============================================================================
/**
 * @file demo_ts_12_tafs.cpp
 *
 * @brief Demonstration of T-AFS (Terminating Adaptive Forward Stepwise) solver.
 *
 * @details Shows basic usage, external/internal normalization, serialization,
 *          comparison between in-memory and memory-mapped workflows, and the
 *          terminated solution paths behind the path figure.
 *
 *          Usage: demo_ts_12_tafs [part ...]   (no argument runs Parts 1-5)
 */
// ============================================================================

// std includes
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// tsolvers includes
#include <filesystem>
#include <tsolvers/ad/linear_model/afs_based/tsolver_afs.hpp>

// ml_methods includes
#include <ml_methods/scaler_methods/lp_norm_scaler.hpp>

// utils includes
#include <utils/memmap/memory_mapped_matrix.hpp>
#include <utils/openmp/utils_openmp.hpp>
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/eval_metrics/utils_eval_cdiagnostics.hpp>
#include <metrics/metrics.hpp>

// demo suite includes
#include "ts_perf_utils.hpp"

// ============================================================================
// Namespace aliases
// ============================================================================

namespace datagen = trex::utils::datageneration::datagen;
namespace memmap = trex::utils::memmap;
namespace scaler = trex::ml_methods::scaler_methods;
namespace omp_utils = trex::utils::openmp;
namespace cdiagnost = trex::utils::eval::cdiagnostics;
namespace metrics = trex::metrics;
namespace fs = std::filesystem;
namespace tsolvers = trex::tsolvers::ad::linear_model::afs_based;


// ============================================================================
// Demo 1: Basic T-AFS with Early Stopping
// ============================================================================

void demo_TAFS_early_stopping(bool high_dim, bool rnd_coef, std::size_t T_stop, double rho) {

    // Print Demo Header
    cdiagnost::print_section_header("Demo 1: Basic T-AFS with Early Stopping");

    // Setup
    const std::size_t n = high_dim ? 1000 : 5000;;
    const std::size_t p = high_dim ? 5000 : 1000;
    const std::size_t num_dummies = 10 * p;

    const std::vector<std::size_t> true_support = {27, 149, 398, 420, 4};
    const std::vector<double> true_coefs = rnd_coef ?
                            std::vector<double>{-0.4, -0.2, -0.8, 1.1, 2.5} :
                            std::vector<double>{1, 1, 1, 1, 1};
    const double snr = 1.0;

    std::cout << (high_dim ? "High-dimensional (p > n)" : "Low-dimensional (n > p)") << "\n";

    // Print demo config
    cdiagnost::print_talgo_demo_config(
        n,
        p,
        num_dummies,
        T_stop,
        true_support,
        true_coefs,
        snr
    );

    // Generate data
    datagen::SyntheticData data(
        static_cast<Eigen::Index>(n),
        static_cast<Eigen::Index>(p),
        static_cast<Eigen::Index>(num_dummies),
        true_support,
        true_coefs,
        snr,
        /*seed=*/42,
        /*X_seed=*/-1,
        /*dummy_seed=*/-1,
        datagen::predictor_policy::Normal(),         // 1. Predictor Policy
        datagen::dummygen::DummyDistribution::normal(),   // 2. Dummy Distribution
        datagen::noisegen::noise_policy::Normal()    // 3. Noise Policy
    );

    // Create Maps
    Eigen::Map<Eigen::MatrixXd> X_map(data.get_X().data(), data.rows(),
                                      data.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(data.get_D().data(), data.rows(),
                                      data.num_dummies());
    Eigen::Map<Eigen::VectorXd> y_map(data.get_y().data(), data.rows());

    // Run T-AFS solver with internal normalization
    tsolvers::TSolverAFS tafs(
        X_map,
        D_map,
        y_map,
        trex::tsolvers::ad::TSolverOptions{.normalize = true, .intercept = true, .verbose = true, .rho_afs = rho}
    );

    // Execute with early stopping
    tafs.execute_step(T_stop, /*early_stop=*/true);

    // Results
    // -----------------------------
    // Print selection path
    cdiagnost::print_selection(tafs, true_support);

    // Print selection quality measures
    cdiagnost::print_selection_quality(tafs, true_support);

    std::cout << "\n\n";
}


// ============================================================================
// Demo 2: External Normalization with DataTransformer
// ============================================================================

void demo_TAFS_with_external_normalizer(bool high_dim,
                                        bool rnd_coef,
                                        std::size_t T_stop,
                                        double rho) {

    // Print Demo Header
    cdiagnost::print_section_header("=== Demo 2: T-AFS with External Normalization ===");

    // Setup
    const std::size_t n = high_dim ? 1'000 : 5'000;
    const std::size_t p = high_dim ? 5'000 : 1'000;
    const std::size_t num_dummies = 10 * p;

    const std::vector<std::size_t> true_support = {4, 27, 149, 398, 420};
    const std::vector<double> true_coefs = rnd_coef ?
        std::vector<double>{-0.4, -0.2, -0.8, 1.1, 2.5} :
        std::vector<double>{1, 1, 1, 1, 1};
    const double snr = 1.0;

    std::cout << (high_dim ? "High-dimensional (p > n)\n" : "Low-dimensional (n > p)\n");
    cdiagnost::print_talgo_demo_config(n, p, num_dummies, T_stop, true_support,
                                        true_coefs, snr);

    // Generate data
    datagen::SyntheticData data(
        static_cast<Eigen::Index>(n),
        static_cast<Eigen::Index>(p),
        static_cast<Eigen::Index>(num_dummies),
        true_support,
        true_coefs,
        snr,
        /*seed=*/42,
        /*X_seed=*/-1,
        /*dummy_seed=*/-1,
        datagen::predictor_policy::Normal(),         // 1. Predictor Policy
        datagen::dummygen::DummyDistribution::normal(),   // 2. Dummy Distribution
        datagen::noisegen::noise_policy::Normal()    // 3. Noise Policy
    );


    // Create maps
    Eigen::Map<Eigen::MatrixXd> X_map(
        data.get_X().data(),
        data.rows(),
        data.cols()
    );

    Eigen::Map<Eigen::MatrixXd> D_map(
        data.get_D().data(),
        data.rows(),
        data.num_dummies()
    );

    Eigen::Map<Eigen::VectorXd> y_map(
        data.get_y().data(),
        data.rows()
    );

    // External normalization
    std::cout << "Applying external L2 normalization...\n";

    // Normalize X
    scaler::LpNormScaler l2scaler_X(scaler::LpNormScaler::NormType::L2, true);
    l2scaler_X.fit(X_map);
    l2scaler_X.transform_inplace(X_map);

    // Normalize D
    scaler::LpNormScaler l2scaler_D(scaler::LpNormScaler::NormType::L2, true);
    l2scaler_D.fit(D_map);
    l2scaler_D.transform_inplace(D_map);

    // Center y
    y_map.array() -= y_map.mean();

    // Run T-AFS
    tsolvers::TSolverAFS tafs(
        X_map,
        D_map,
        y_map,
        trex::tsolvers::ad::TSolverOptions{.normalize = false, .intercept = false, .verbose = true, .rho_afs = rho}
    );

    // Execute with early stopping
    tafs.execute_step(T_stop, /*early_stop=*/true);

    // Results
    // Print selection path
    cdiagnost::print_selection(tafs, true_support);
    // Print selection quality measures
    cdiagnost::print_selection_quality(tafs, true_support);

    std::cout << "\n\n";
}


// ============================================================================
// Demo 3: Serialization & Warm-Start
// ============================================================================

void demo_TAFS_serialization(double rho) {

    // Print Demo Header
    cdiagnost::print_section_header("=== Demo 3: T-AFS Serialization & Warm Start ===");

    // Setup
    const std::size_t n = 100, p = 50;
    const std::size_t num_dummies = p;
    const std::size_t T_stop_final = 15;
    const std::size_t T_stop_partial = 7;
    const double snr = 1.0;

    const std::vector<std::size_t> true_support = {10, 25, 40};
    const std::vector<double> true_coefs = {2.5, -1.8, 3.2};

    cdiagnost::print_talgo_demo_config(n, p, num_dummies,
                                       T_stop_final,
                                       true_support,
                                       true_coefs,
                                       /*snr=*/snr);

    // Generate data
    datagen::SyntheticData data(
        static_cast<Eigen::Index>(n),
        static_cast<Eigen::Index>(p),
        static_cast<Eigen::Index>(num_dummies),
        true_support,
        true_coefs,
        snr,
        /*seed=*/42,
        /*X_seed=*/-1,
        /*dummy_seed=*/-1,
        datagen::predictor_policy::Normal(),
        datagen::dummygen::DummyDistribution::normal(),
        datagen::noisegen::noise_policy::Normal()
    );

    // Create Maps
    Eigen::Map<Eigen::MatrixXd> X_map(data.get_X().data(), data.rows(),
                                        data.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(data.get_D().data(), data.rows(),
                                        data.num_dummies());
    Eigen::Map<Eigen::VectorXd> y_map(data.get_y().data(), data.rows());

    // --------- Normalize ONCE in front; the solvers below are READERS ---------
    // The three solvers of this section (reference, checkpoint, resumed) share
    // these maps. A solver constructed with normalize = true / intercept = true
    // is a WRITER that preprocesses X and D in place, so three writers on one
    // buffer would center and scale it three times, which moves the data by
    // rounding and makes the paths differ. Under the library's in-place
    // contract a second writer on a held buffer throws.
    // So: the statistics live in the scalers, the solvers run as constructed
    // (normalize = false, intercept = false), no copies, bit-identical paths.
    scaler::LpNormScaler l2scaler_X(scaler::LpNormScaler::NormType::L2, true);
    l2scaler_X.fit_transform_inplace(X_map);
    scaler::LpNormScaler l2scaler_D(scaler::LpNormScaler::NormType::L2, true);
    l2scaler_D.fit_transform_inplace(D_map);
    const double y_mean = y_map.mean();
    y_map.array() -= y_mean;


    // Create reference solver: run until T_stop_final
    tsolvers::TSolverAFS solver_ref(
        X_map,
        D_map,
        y_map,
        trex::tsolvers::ad::TSolverOptions{.normalize = false, .intercept = false, .verbose = false, .rho_afs = rho}
    );

    solver_ref.execute_step(T_stop_final, /*early_stop=*/true);
    std::cout << "✓ Reference completed with " << solver_ref.get_num_steps() << " steps\n\n";

    std::string filename = "tafs_checkpoint.bin";

    // --------- STEP 1: Run partial path and save checkpoint (scoped) ---------
    {
        tsolvers::TSolverAFS solver1(
            X_map,
            D_map,
            y_map,
            trex::tsolvers::ad::TSolverOptions{.normalize = false, .intercept = false, .verbose = false, .rho_afs = rho}
        );
        solver1.execute_step(/*T_stop=*/T_stop_partial, /*early_stop=*/true);

        std::cout << "Checkpoint at partial stop: " << solver1.get_num_steps() << " steps\n";
        const char* checkpoint = filename.c_str();
        solver1.save(checkpoint);
        std::cout << "✓ Checkpoint saved at '" << checkpoint << "'\n";
    }

    // --------- STEP 2: Load from checkpoint and continue (scoped) ---------
    {
        tsolvers::TSolverAFS solver2 =
            tsolvers::TSolverAFS::load(filename, X_map, D_map);

        std::cout << "Loaded from checkpoint: "
                  << solver2.get_num_steps() << " steps\n";
        solver2.execute_step(T_stop_final, /*early_stop=*/true); // Continue to full path

        // --------- Comparison to reference ---------
        std::cout << "\nCOMPARISON:\n";
        std::cout << "Reference steps: " << solver_ref.get_num_steps() << "\n";
        std::cout << "Reloaded steps:  " << solver2.get_num_steps() << "\n";
        std::cout << "RSS diff:   "
                  << std::abs(solver_ref.get_rss().back() - solver2.get_rss().back())
                  << "\n";
        std::cout << "R2 diff:    "
                  << std::abs(solver_ref.get_r2().back() - solver2.get_r2().back())
                  << "\n";
        auto& ref_path = solver_ref.get_actions();
        auto& loaded_path = solver2.get_actions();
        std::cout << (ref_path == loaded_path ? "✓ Paths match\n" :
                                                "✗ Paths differ!\n");
    }

    // Cleanup
    // Give the data back (the statistics are in the scalers)
    l2scaler_X.inverse_transform_inplace(X_map);
    l2scaler_D.inverse_transform_inplace(D_map);
    y_map.array() += y_mean;

    fs::remove(filename);
    std::cout << "✓ Checkpoint file removed\n";

    std::cout << "\n\n";
}


// =============================================================================
// Demo 4: Memory-Mapped Data
// =============================================================================

void demo_memory_mapped(bool high_dim, bool rnd_coef, std::size_t T_stop, double rho) {

    // Print Demo Header
    cdiagnost::print_section_header("=== Demo 4: T-AFS with Memory-Mapped Data ===");

    // Setup
    const std::size_t n = high_dim ? 1'000 : 5'000;
    const std::size_t p = high_dim ? 500'000 : 1'000;
    const std::size_t num_dummies = 10 * p;
    const double snr = 1.0;

    const std::vector<std::size_t> true_support = {4, 27, 149, 398, 420};
    const std::vector<double> true_coefs = rnd_coef ?
                            std::vector<double>{2.5, -0.4, -0.2, -0.8, 1.1} :
                            std::vector<double>{1.0, 1.0, 1.0, 1.0, 1.0};

    // Print demo config
    cdiagnost::print_talgo_demo_config(n, p, num_dummies, T_stop, true_support,
                                       true_coefs, /*snr=*/snr);

    std::cout << "Generating memory-mapped data...\n";

    // Separate file paths for X, D and y
    const std::string X_file = "demo_tafs_X.bin";
    const std::string D_file = "demo_tafs_D.bin";
    const std::string y_file = "demo_tafs_y.bin";

    // Generate memory-mapped data directly on disk using the unified class
    datagen::SyntheticDataMapped data(
        X_file,
        D_file,
        y_file,
        static_cast<Eigen::Index>(n),
        static_cast<Eigen::Index>(p),
        static_cast<Eigen::Index>(num_dummies),
        true_support,
        true_coefs,
        snr,
        /*seed=*/42
    );
    std::cout << "✓ Data generated on disk\n\n";

    // Retrieve Maps from the memory-mapped files
    auto X_map = data.get_X();
    auto D_map = data.get_D();
    Eigen::Map<Eigen::VectorXd> y_map(data.get_y().data(), data.rows());

    // Run T-AFS
    std::cout << "Running T-AFS on memory-mapped data...\n";
    tsolvers::TSolverAFS tafs(
        X_map,
        D_map,
        y_map,
        trex::tsolvers::ad::TSolverOptions{.normalize = true, .intercept = true, .verbose = true, .rho_afs = rho}
    );

    // Execute
    tafs.execute_step(T_stop, /*early_stop=*/true);
    std::cout << "✓ T-AFS completed\n\n";

    // Results
    // Print selection path
    cdiagnost::print_selection(tafs, true_support);
    // Print selection quality measures
    cdiagnost::print_selection_quality(tafs, true_support);

    // Cleanup
    std::cout << "\nCleaning up files...\n";
    fs::remove(X_file);
    fs::remove(D_file);
    fs::remove(y_file);
    std::cout << "✓ All files removed\n\n";
}

// ===========================================================================



// ============================================================================
// Demo 5: Terminated Solution Paths
// ============================================================================

/**
 * @brief Record the terminated solution paths of one T-AFS object with
 *        shrinkage @p rho that is warm-started T = 1 -> 2 -> 5 (setup of the
 *        R tlars vignette).
 *
 * @details Writes tafs_rho_<rho>_terminated_paths_{path,actions}.csv to
 *          DEMO_OUTPUT_DIR; generate_plots.sh draws one panel per rho.
 *
 * @param rho Shrinkage step size in (0, 1]: 1 is forward stepwise, rho -> 0 approaches LAR.
 */
void demo_TAFS_terminated_paths(double rho) {

    std::ostringstream rho_label;
    rho_label << std::fixed << std::setprecision(1) << rho;

    // Print Demo Header
    cdiagnost::print_section_header("=== Demo 5: T-AFS Terminated Solution Paths (rho = "
                                    + rho_label.str() + ") ===");

    // Setup of the tlars vignette: 5 actives with beta = 1 and noise sigma about 1
    const std::size_t n = 150, p = 300;
    const std::size_t num_dummies = p;
    const std::vector<std::size_t> true_support = {0, 1, 2, 3, 4};
    const std::vector<double> true_coefs = {1, 1, 1, 1, 1};
    const double snr = 5.0; // signal variance 5 over noise variance 1
    const std::vector<std::size_t> T_stops = {1, 2, 5};

    cdiagnost::print_talgo_demo_config(n, p, num_dummies, T_stops.back(), true_support,
                                       true_coefs, snr);

    // Generate data
    datagen::SyntheticData data(
        static_cast<Eigen::Index>(n),
        static_cast<Eigen::Index>(p),
        static_cast<Eigen::Index>(num_dummies),
        true_support,
        true_coefs,
        snr,
        /*seed=*/42,
        /*X_seed=*/-1,
        /*dummy_seed=*/-1,
        datagen::predictor_policy::Normal(),
        datagen::dummygen::DummyDistribution::normal(),
        datagen::noisegen::noise_policy::Normal()
    );

    // Create Maps
    Eigen::Map<Eigen::MatrixXd> X_map(data.get_X().data(), data.rows(), data.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(data.get_D().data(), data.rows(), data.num_dummies());
    Eigen::Map<Eigen::VectorXd> y_map(data.get_y().data(), data.rows());

    // One solver object; every execute_step() call continues its path
    tsolvers::TSolverAFS tafs(
        X_map,
        D_map,
        y_map,
        trex::tsolvers::ad::TSolverOptions{.normalize = true, .intercept = true, .verbose = false, .rho_afs = rho}
    );

    ts_perf::PathRecorder recorder("tafs_rho_" + rho_label.str() + "_terminated_paths");
    std::cout << std::fixed << std::setprecision(3);
    for (const std::size_t T_stop : T_stops) {
        tafs.execute_step(T_stop, /*early_stop=*/true);
        recorder.record(tafs, T_stop);

        const auto selected = tafs.get_active_predictor_indices();
        std::cout << "T_stop = " << T_stop << ": "
                  << "steps = " << std::setw(2) << tafs.get_num_steps() << ", "
                  << "predictors = " << std::setw(2) << selected.size() << ", "
                  << "dummies = " << tafs.get_active_dummy_indices().size() << ", "
                  << "FDP = " << metrics::fdp(selected, true_support) << ", "
                  << "TPP = " << metrics::tpp(selected, true_support) << "\n";
    }
    std::cout << std::defaultfloat;

    // Results
    cdiagnost::print_selection(tafs, true_support);

    std::cout << "\nPath data written to:\n  " << ts_perf::display_path(recorder.path_file())
              << "\n  " << ts_perf::display_path(recorder.actions_file()) << "\n\n";
}

// ===========================================================================
// Main
// ===========================================================================

int main(int argc, char** argv) {

    std::cout << "\n";
    // Print header
    cdiagnost::print_section_header("T-AFS Demo Suite");

    // Print OpenMP info
    omp_utils::print_info();
    // Six threads as the library's budget, one in a build without OpenMP
    omp_utils::set_num_threads(std::min(6, omp_utils::get_max_threads()));
    std::cout << "Running with " << omp_utils::get_num_threads() << " threads\n\n";

    try {

        // Optional arguments: the parts to run (default: all)
        const ts_perf::PartSelection run(argc, argv);

        // Demo 1: Basic usage with internal normalization
        if (run(1)) {
            demo_TAFS_early_stopping(/*high_dim=*/true, /*rnd_coef=*/false,
                                     /*T_stop=*/10, /*rho=*/1.0);
            demo_TAFS_early_stopping(/*high_dim=*/false, /*rnd_coef=*/false,
                                     /*T_stop=*/10, /*rho=*/1.0);
        }

        // Demo 2: External normalization
        if (run(2)) {
            demo_TAFS_with_external_normalizer(/*high_dim=*/false, /*rnd_coef=*/false,
                                               /*T_stop=*/10, /*rho=*/1.0);
            demo_TAFS_with_external_normalizer(/*high_dim=*/true, /*rnd_coef=*/false,
                                               /*T_stop=*/10, /*rho=*/1.0);
        }

        // Demo 3: Serialization
        if (run(3)) {
            demo_TAFS_serialization(/*rho=*/1.0);
        }

        // Demo 4: Memory-mapped
        if (run(4)) {
            demo_memory_mapped(/*high_dim=*/true, /*rnd_coef=*/false, /*T_stop=*/10, /*rho=*/1.0);
        }

        // Demo 5: Terminated solution paths (data for the path figure), one run per rho
        if (run(5)) {
            for (const double rho : {0.1, 0.3, 0.5, 1.0})
                demo_TAFS_terminated_paths(rho);
        }

        cdiagnost::print_section_header("✓ All demos completed successfully");

    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] " << e.what() << "\n\n";
        return 1;
    }

    return 0;
}
