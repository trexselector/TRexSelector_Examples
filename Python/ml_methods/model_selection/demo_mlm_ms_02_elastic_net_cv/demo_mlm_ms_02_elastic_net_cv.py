# ==============================================================================
# demo_mlm_ms_02_elastic_net_cv.py
# ==============================================================================
#
# Demo of coordinate-descent elastic-net path fitting (ElasticNet) and K-fold
# cross-validation (ElasticNetCV).
#
# Mirrors cpp/ml_methods/model_selection/demo_mlm_ms_02_elastic_net_cv/
#         demo_mlm_ms_02_elastic_net_cv.cpp.
#
# Scenarios:
#
#   Part A — ElasticNet (path fit):
#     A1. Auto-grid path for alpha = {0.0 (ridge), 0.5 (EN), 1.0 (lasso)},
#         low-dimensional (n=300, p=100, n > p); each auto path is also
#         reproduced via fit_grid() at the same explicit lambda grid.
#
#     A2. High-dimensional path (n=200, p=500, p > n) for alpha = 0.0 and 1.0.
#
#   Part B — ElasticNetCV (K-fold CV):
#     B1. CV lambda selection (lambda.min / lambda.1se) for each alpha,
#         low-dimensional (n=300, p=100, 10-fold).
#
#     B2. CV for pure ridge (alpha=0) as used by TRexGVS; shows the
#         lambda2_lars = lambda.{min,1se} * p / 2 conversion for both
#         selections.
#
# Algorithm notes:
#   - ElasticNet replicates glmnet's pathwise CCD with the sequential strong
#     rule and glmnet's fdev/devmax early termination, so the auto grid may
#     stop before n_lambda points for alpha > 0. ElasticNetCV builds the
#     full-data lambda grid once and reuses it across folds;
#     the grid is stored in glmnet's descending order (largest
#     penalty first), unlike RidgeCV's ascending grid.
#   - For alpha=0 (pure ridge) the returned lambdas are on glmnet's reported
#     scale; the T-Rex conversion is: lambda2_lars = lambda.{min,1se} * p / 2.
#
# Notes:
#   - Same n / p / alpha / fold values and data seeds as the C++ demo;
#     NumPy's PCG64 stream differs from std::mt19937, so results match
#     qualitatively, not bitwise.
#   - Arrays must be float64 and Fortran-ordered (column-major);
#     np.asfortranarray() provides the required layout.
#
# ==============================================================================

import numpy as np

from trexselector.ml_methods import ElasticNet, ElasticNetCV


def print_section_header(title):
    print("=" * 78)
    print(f" {title}")
    print("=" * 78 + "\n")


# ==============================================================================
# Shared data-generation helper
# ==============================================================================

def generate_data(n, p, sigma, seed, n_active=10):
    """Synthetic regression data with known sparse signal: n_active
    coefficients equal to 1.0 at evenly spaced column indices,
    y = X beta_true + N(0, sigma^2). Mirrors the C++ generate_data() helper.
    """
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.standard_normal((n, p)))
    beta_true = np.zeros(p)
    stride = max(1, p // n_active)
    beta_true[np.arange(n_active) * stride] = 1.0
    y = X @ beta_true + sigma * rng.standard_normal(n)
    return X, y, beta_true


# ==============================================================================
# Print helpers
# ==============================================================================

def print_path_summary(en, step=10):
    """Condensed coefficient path from an ElasticNet fit.

    Shows every `step`-th lambda along with the number of non-zero
    coefficients (l0-norm), the L1-norm of the coefficient vector, and the
    deviance ratio (fraction of null deviance explained — glmnet's dev.ratio,
    which increases as lambda decreases and the fit becomes less penalized).
    """
    lam = np.asarray(en.get_lambdas())
    B = np.asarray(en.get_coef())          # p x K coefficient path
    dev = np.asarray(en.get_dev_ratio())
    K = len(lam)

    tail = "" if en.get_converged() else f" [{en.get_num_nonconverged()} non-converged]"
    print(f"  Path: {K} lambdas fitted{tail}")
    print(f"  {'lambda':<12}{'nnz':<8}{'L1(beta)':<12}{'dev.ratio':<10}")

    def print_row(k):
        nnz = int(np.sum(np.abs(B[:, k]) > 1e-9))
        print(f"  {lam[k]:<12.5f}{nnz:<8d}"
              f"{np.sum(np.abs(B[:, k])):<12.5f}{dev[k]:<10.5f}")

    for k in range(0, K, step):
        print_row(k)
    # Always print the last point
    if (K - 1) % step != 0:
        print_row(K - 1)
    print()


def print_cv_summary(cv, step=10):
    """Condensed CV summary from an ElasticNetCV fit:
      - lambda.min: grid value minimizing the CV mean-squared error
      - lambda.1se: largest lambda whose CV-MSE is within one standard error
        of the minimum (more parsimonious / more heavily regularized choice)
    """
    lam = np.asarray(cv.get_lambdas())
    mse = np.asarray(cv.get_cv_mse())
    sem = np.asarray(cv.get_cv_sem())
    K = len(lam)
    imin = cv.get_index_min()
    i1se = cv.get_index_1se()

    print(f"  lambda.min : {cv.get_cv_min():.5f}  "
          f"(CV-MSE={mse[imin]:.5f} +/- {sem[imin]:.5f})")
    print(f"  lambda.1se : {cv.get_cv_1se():.5f}  "
          f"(CV-MSE={mse[i1se]:.5f} +/- {sem[i1se]:.5f})\n")

    print(f"  CV-MSE curve (every {step} steps):")
    print(f"    {'lambda':<14}{'CV-MSE':<12}{'SEM':<12}marker")

    def print_row(k, marker):
        print(f"    {lam[k]:<14.5f}{mse[k]:<12.5f}{sem[k]:<12.5f}{marker}")

    for k in range(0, K, step):
        marker = "  <-- min" if k == imin else "  <-- 1se" if k == i1se else ""
        print_row(k, marker)
    if imin % step != 0:
        print_row(imin, "  <-- min")
    if i1se % step != 0 and i1se != imin:
        print_row(i1se, "  <-- 1se")
    print()


def fit_and_print_path(X, y, alpha):
    """Fit an auto-grid ElasticNet path, print it, and apply two Python-side
    didactic checks (not in the cpp demo):
      - the deviance ratio is non-decreasing along the (descending-lambda)
        path — less penalty can only improve the training fit;
      - fit_grid() at the auto-generated grid reproduces the auto path
        exactly (fit() == fit_grid() when handed the same lambdas).
    """
    print(f"--- alpha={alpha:.1f} ---")
    en = ElasticNet().fit(X, y, alpha)
    print_path_summary(en, 10)

    dev = np.asarray(en.get_dev_ratio())
    assert np.all(np.diff(dev) >= -1e-12), \
        "dev.ratio must be non-decreasing along the path"

    lam_grid = np.asarray(en.get_lambdas(), dtype=np.float64)
    en_grid = ElasticNet().fit_grid(X, y, lam_grid, alpha)
    max_diff = np.max(np.abs(np.asarray(en.get_coef())
                             - np.asarray(en_grid.get_coef())))
    assert max_diff < 1e-12
    print(f"  fit_grid() reproduction check "
          f"(max |coef diff| = {max_diff:.2e}): PASS\n")


# ==============================================================================
# Part A — ElasticNet path demos
# ==============================================================================

def demo_path_low_dim():
    """A1: Auto-grid paths for alpha = 0.0 / 0.5 / 1.0, low-dim (n=300, p=100)."""
    print_section_header(
        "Demo MS-02 | ElasticNet path | Low-Dimensional (n=300, p=100)")

    n, p, sigma = 300, 100, 1.0

    X, y, beta_true = generate_data(n, p, sigma, seed=101)

    print(f"Data: n={n}, p={p}, active coefs={int(np.sum(beta_true != 0))}\n")

    for alpha in (0.0, 0.5, 1.0):
        fit_and_print_path(X, y, alpha)


def demo_path_high_dim():
    """A2: Auto-grid path, high-dimensional (n=200, p=500, p > n)."""
    print_section_header(
        "Demo MS-02 | ElasticNet path | High-Dimensional (n=200, p=500)")

    n, p, sigma = 200, 500, 1.0

    X, y, beta_true = generate_data(n, p, sigma, seed=202)

    print(f"Data: n={n}, p={p}, active coefs={int(np.sum(beta_true != 0))}\n")

    for alpha in (0.0, 1.0):
        fit_and_print_path(X, y, alpha)


# ==============================================================================
# Part B — ElasticNetCV CV demos
# ==============================================================================

def demo_cv_low_dim():
    """B1: CV lambda selection for alpha = 0.0 / 0.5 / 1.0, low-dim (n=300, p=100)."""
    print_section_header(
        "Demo MS-02 | ElasticNetCV | Low-Dimensional CV (n=300, p=100, 10-fold)")

    n, p, sigma, n_folds = 300, 100, 1.0, 10

    X, y, beta_true = generate_data(n, p, sigma, seed=303)

    print(f"Data: n={n}, p={p}, folds={n_folds}, "
          f"active coefs={int(np.sum(beta_true != 0))}\n")

    for alpha in (0.0, 0.5, 1.0):
        print(f"--- alpha={alpha:.1f} ---")
        cv = ElasticNetCV().fit(X, y, alpha=alpha, n_folds=n_folds, seed=0)
        print_cv_summary(cv, 10)

        order_ok = cv.get_cv_min() <= cv.get_cv_1se()
        print(f"  Ordering check (lambda.min <= lambda.1se): "
              f"{'PASS' if order_ok else 'FAIL'}\n")


def demo_cv_ridge_lars_conversion():
    """B2: Pure-ridge CV (alpha=0) with TRexGVS lambda2 conversion.

    TRexGVS converts the glmnet-scale lambda via
    lambda2_lars = lambda.1se * p / 2, mirroring R's `lm_dummy` and
    `cv.glmnet(alpha=0)`.
    """
    print_section_header(
        "Demo MS-02 | ElasticNetCV | Ridge CV + lambda2_lars Conversion")

    n, p, sigma, n_folds = 300, 200, 1.0, 10

    X, y, beta_true = generate_data(n, p, sigma, seed=404)

    print(f"Data: n={n}, p={p}, folds={n_folds}, "
          f"active coefs={int(np.sum(beta_true != 0))}\n")

    cv = ElasticNetCV().fit(X, y, alpha=0.0, n_folds=n_folds, seed=0)
    print_cv_summary(cv, 10)

    lambda2_min = cv.get_cv_min() * p / 2.0
    lambda2_1se = cv.get_cv_1se() * p / 2.0

    print(f"  lambda2_lars (min) = get_cv_min() * p/2 = "
          f"{cv.get_cv_min():.6f} * {p}/2 = {lambda2_min:.6f}")
    print(f"  lambda2_lars (1se) = get_cv_1se() * p/2 = "
          f"{cv.get_cv_1se():.6f} * {p}/2 = {lambda2_1se:.6f}\n")

    print("  (This is the value TRexGVS uses internally via CV_1SE_CCD.)\n")


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print_section_header(
        "ElasticNetCV Demo Suite  (demo_mlm_ms_02_elastic_net_cv)")

    # Part A: path fitting
    demo_path_low_dim()
    demo_path_high_dim()

    # Part B: K-fold CV
    demo_cv_low_dim()
    demo_cv_ridge_lars_conversion()

    print("\nAll ElasticNetCV demos complete.\n")
