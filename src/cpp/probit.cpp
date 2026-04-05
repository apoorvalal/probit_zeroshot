#include "probit.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace probit_zeroshot {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kSqrtTwo = 1.414213562373095048801688724209698079;
constexpr double kHalfLogTwoPi = 0.918938533204672741780329736405617639;
constexpr double kInvSqrtTwoPi = 0.398942280401432677939946059934381868;
constexpr double kProbabilityEpsilon = 1e-12;

struct PriorSpec {
    arma::vec beta0;
    arma::mat Sigma0;
    arma::mat Sigma0_inv;
};

struct MleStepState {
    arma::vec w;
    arma::vec d;
    double loglik;
};

double normal_pdf(const double x) {
    return kInvSqrtTwoPi * std::exp(-0.5 * x * x);
}

double normal_cdf(const double x) {
    return 0.5 * std::erfc(-x / kSqrtTwo);
}

double log_normal_cdf(const double x) {
    if (x > -10.0) {
        return std::log(normal_cdf(x));
    }

    const double x_sq = x * x;
    const double inv_x_sq = 1.0 / x_sq;
    const double series = 1.0 - inv_x_sq + 3.0 * inv_x_sq * inv_x_sq;
    return -0.5 * x_sq - std::log(-x) - kHalfLogTwoPi + std::log(series);
}

double inverse_normal_cdf(const double p) {
    if (!(p > 0.0 && p < 1.0)) {
        throw std::invalid_argument("Probability passed to inverse_normal_cdf must lie in (0, 1).");
    }

    static constexpr double a[] = {
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    };
    static constexpr double b[] = {
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    };
    static constexpr double c[] = {
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    };
    static constexpr double d[] = {
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    };

    constexpr double p_low = 0.02425;
    constexpr double p_high = 1.0 - p_low;

    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }

    if (p > p_high) {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }

    const double q = p - 0.5;
    const double r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
}

double truncated_normal_sample(
    std::mt19937_64& rng,
    const double mu,
    const double lo,
    const double hi
) {
    const double alpha = std::isfinite(lo) ? normal_cdf(lo - mu) : 0.0;
    const double beta = std::isfinite(hi) ? normal_cdf(hi - mu) : 1.0;

    if (!(beta >= alpha)) {
        throw std::runtime_error("Invalid truncation interval encountered.");
    }

    const double lower = std::clamp(alpha, kProbabilityEpsilon, 1.0 - kProbabilityEpsilon);
    const double upper = std::clamp(beta, kProbabilityEpsilon, 1.0 - kProbabilityEpsilon);
    double p = 0.5 * (lower + upper);

    if (upper - lower > 1e-15) {
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        p = lower + (upper - lower) * unif(rng);
    }

    return mu + inverse_normal_cdf(std::clamp(p, kProbabilityEpsilon, 1.0 - kProbabilityEpsilon));
}

std::mt19937_64 make_rng(const std::optional<std::uint64_t>& seed) {
    if (seed.has_value()) {
        return std::mt19937_64(*seed);
    }
    std::random_device rd;
    return std::mt19937_64(rd());
}

arma::mat inverse_spd(const arma::mat& x, const std::string& name) {
    arma::mat inv;
    if (arma::inv_sympd(inv, x)) {
        return inv;
    }

    arma::mat regularized = x + 1e-10 * arma::eye<arma::mat>(x.n_rows, x.n_cols);
    if (arma::inv_sympd(inv, regularized)) {
        return inv;
    }

    throw std::runtime_error("Failed to invert symmetric positive definite matrix for " + name + ".");
}

arma::mat cholesky_lower(const arma::mat& x, const std::string& name) {
    arma::mat chol_factor;
    if (arma::chol(chol_factor, x, "lower")) {
        return chol_factor;
    }

    arma::mat regularized = x + 1e-10 * arma::eye<arma::mat>(x.n_rows, x.n_cols);
    if (arma::chol(chol_factor, regularized, "lower")) {
        return chol_factor;
    }

    throw std::runtime_error("Failed to compute Cholesky factor for " + name + ".");
}

arma::vec solve_spd(const arma::mat& A, const arma::vec& b, const std::string& name) {
    arma::vec solution;
    if (arma::solve(solution, A, b, arma::solve_opts::likely_sympd)) {
        return solution;
    }

    arma::mat regularized = A + 1e-10 * arma::eye<arma::mat>(A.n_rows, A.n_cols);
    if (arma::solve(solution, regularized, b, arma::solve_opts::likely_sympd)) {
        return solution;
    }

    throw std::runtime_error("Failed to solve linear system for " + name + ".");
}

arma::vec standard_normal_draw(std::mt19937_64& rng, const arma::uword dim) {
    std::normal_distribution<double> normal(0.0, 1.0);
    arma::vec draw(dim);
    for (arma::uword idx = 0; idx < dim; ++idx) {
        draw(idx) = normal(rng);
    }
    return draw;
}

void validate_inputs(const arma::mat& X, const arma::vec& y) {
    if (X.n_rows == 0 || X.n_cols == 0) {
        throw std::invalid_argument("X must be a non-empty two-dimensional design matrix.");
    }

    if (y.n_elem != X.n_rows) {
        throw std::invalid_argument("y must have one element for each row of X.");
    }

    for (arma::uword idx = 0; idx < y.n_elem; ++idx) {
        if (!(y(idx) == 0.0 || y(idx) == 1.0)) {
            throw std::invalid_argument("y must contain only binary values encoded as 0 or 1.");
        }
    }
}

PriorSpec resolve_prior(
    const arma::uword k,
    const std::optional<arma::vec>& beta0_opt,
    const std::optional<arma::mat>& Sigma0_opt
) {
    PriorSpec prior;
    prior.beta0 = beta0_opt.value_or(arma::zeros<arma::vec>(k));
    prior.Sigma0 = Sigma0_opt.value_or(100.0 * arma::eye<arma::mat>(k, k));

    if (prior.beta0.n_elem != k) {
        throw std::invalid_argument("beta0 must have the same length as the number of columns in X.");
    }

    if (prior.Sigma0.n_rows != k || prior.Sigma0.n_cols != k) {
        throw std::invalid_argument("Sigma0 must be a square covariance matrix with dimension matching X.");
    }

    prior.Sigma0_inv = inverse_spd(prior.Sigma0, "prior covariance");
    return prior;
}

double loglik_from_q(const arma::mat& X, const arma::vec& q, const arma::vec& beta) {
    const arma::vec z = q % (X * beta);
    double total = 0.0;
    for (arma::uword idx = 0; idx < z.n_elem; ++idx) {
        total += log_normal_cdf(z(idx));
    }
    return total;
}

MleStepState compute_mle_step_state(const arma::mat& X, const arma::vec& q, const arma::vec& beta) {
    const arma::vec eta = X * beta;
    MleStepState step;
    step.w.set_size(X.n_rows);
    step.d.set_size(X.n_rows);
    step.loglik = 0.0;

    for (arma::uword idx = 0; idx < X.n_rows; ++idx) {
        const double z = q(idx) * eta(idx);
        const double log_phi = -0.5 * z * z - kHalfLogTwoPi;
        const double log_cdf = log_normal_cdf(z);
        const double lambda = std::exp(log_phi - log_cdf);

        step.w(idx) = q(idx) * lambda;
        step.d(idx) = std::max(lambda * (lambda + z), 1e-12);
        step.loglik += log_cdf;
    }

    return step;
}

double log_posterior(
    const arma::mat& X,
    const arma::vec& q,
    const arma::vec& beta,
    const PriorSpec& prior
) {
    const arma::vec centered = beta - prior.beta0;
    const double prior_term = arma::as_scalar(centered.t() * prior.Sigma0_inv * centered);
    return loglik_from_q(X, q, beta) - 0.5 * prior_term;
}

arma::vec default_mh_init(const arma::mat& X, const arma::vec& y) {
    try {
        return probit_mle(X, y).coefficients;
    } catch (const std::exception&) {
        return arma::zeros<arma::vec>(X.n_cols);
    }
}

arma::rowvec draw_summary_sd(const arma::mat& draws) {
    return arma::stddev(draws, 0, 0);
}

}  // namespace

MleResult probit_mle(const arma::mat& X, const arma::vec& y, const int max_iter, const double tol) {
    validate_inputs(X, y);

    if (max_iter <= 0) {
        throw std::invalid_argument("max_iter must be strictly positive.");
    }

    if (tol <= 0.0) {
        throw std::invalid_argument("tol must be strictly positive.");
    }

    const arma::vec q = 2.0 * y - 1.0;
    arma::vec beta(X.n_cols, arma::fill::zeros);
    double current_loglik = loglik_from_q(X, q, beta);
    int iterations = 0;
    bool converged = false;

    for (int iter = 0; iter < max_iter; ++iter) {
        const MleStepState state = compute_mle_step_state(X, q, beta);
        const arma::vec gradient = X.t() * state.w;
        const arma::mat xtdx = X.t() * (X.each_col() % state.d);
        const arma::vec newton_step = solve_spd(xtdx, gradient, "Newton step");

        double step_scale = 1.0;
        arma::vec candidate = beta + newton_step;
        double candidate_loglik = loglik_from_q(X, q, candidate);

        while (candidate_loglik + 1e-12 < state.loglik && step_scale > 1e-6) {
            step_scale *= 0.5;
            candidate = beta + step_scale * newton_step;
            candidate_loglik = loglik_from_q(X, q, candidate);
        }

        iterations = iter + 1;
        if (arma::norm(candidate - beta, 2) < tol) {
            beta = candidate;
            current_loglik = candidate_loglik;
            converged = true;
            break;
        }

        beta = candidate;
        current_loglik = candidate_loglik;
    }

    const MleStepState final_state = compute_mle_step_state(X, q, beta);
    const arma::mat final_xtdx = X.t() * (X.each_col() % final_state.d);
    const arma::mat vcov = inverse_spd(final_xtdx, "MLE covariance");

    current_loglik = final_state.loglik;

    return MleResult{
        beta,
        vcov,
        arma::sqrt(vcov.diag()),
        current_loglik,
        iterations,
        converged,
    };
}

GibbsResult probit_gibbs(
    const arma::mat& X,
    const arma::vec& y,
    const int n_iter,
    const int burn_in,
    const std::optional<arma::vec>& beta0_opt,
    const std::optional<arma::mat>& Sigma0_opt,
    const std::optional<std::uint64_t>& seed
) {
    validate_inputs(X, y);

    if (n_iter <= 0) {
        throw std::invalid_argument("n_iter must be strictly positive.");
    }
    if (burn_in < 0 || burn_in >= n_iter) {
        throw std::invalid_argument("burn_in must be non-negative and smaller than n_iter.");
    }

    const arma::uword k = X.n_cols;
    const arma::uword n = X.n_rows;
    const PriorSpec prior = resolve_prior(k, beta0_opt, Sigma0_opt);
    const arma::mat precision = prior.Sigma0_inv + X.t() * X;
    const arma::mat sigma_tilde = inverse_spd(precision, "Gibbs posterior covariance");
    const arma::mat chol_sigma_tilde = cholesky_lower(sigma_tilde, "Gibbs posterior covariance");
    const int n_keep = n_iter - burn_in;

    std::mt19937_64 rng = make_rng(seed);
    arma::vec beta(k, arma::fill::zeros);
    arma::vec y_star(n, arma::fill::zeros);
    arma::mat draws(n_keep, k, arma::fill::zeros);

    for (int iter = 0; iter < n_iter; ++iter) {
        const arma::vec mu = X * beta;
        for (arma::uword idx = 0; idx < n; ++idx) {
            if (y(idx) > 0.5) {
                y_star(idx) = truncated_normal_sample(rng, mu(idx), 0.0, std::numeric_limits<double>::infinity());
            } else {
                y_star(idx) = truncated_normal_sample(rng, mu(idx), -std::numeric_limits<double>::infinity(), 0.0);
            }
        }

        const arma::vec posterior_mean = sigma_tilde * (prior.Sigma0_inv * prior.beta0 + X.t() * y_star);
        beta = posterior_mean + chol_sigma_tilde * standard_normal_draw(rng, k);

        if (iter >= burn_in) {
            draws.row(iter - burn_in) = beta.t();
        }
    }

    return GibbsResult{
        draws,
        arma::mean(draws, 0).t(),
        draw_summary_sd(draws).t(),
    };
}

MhResult probit_mh(
    const arma::mat& X,
    const arma::vec& y,
    const int n_iter,
    const int burn_in,
    const double scale,
    const std::optional<arma::vec>& beta0_opt,
    const std::optional<arma::mat>& Sigma0_opt,
    const std::optional<arma::vec>& init_opt,
    const std::optional<std::uint64_t>& seed
) {
    validate_inputs(X, y);

    if (n_iter <= 0) {
        throw std::invalid_argument("n_iter must be strictly positive.");
    }
    if (burn_in < 0 || burn_in >= n_iter) {
        throw std::invalid_argument("burn_in must be non-negative and smaller than n_iter.");
    }
    if (scale <= 0.0) {
        throw std::invalid_argument("scale must be strictly positive.");
    }

    const arma::uword k = X.n_cols;
    const arma::vec q = 2.0 * y - 1.0;
    const PriorSpec prior = resolve_prior(k, beta0_opt, Sigma0_opt);
    const arma::mat proposal_cov = (scale * scale) * inverse_spd(X.t() * X, "proposal covariance");
    const arma::mat chol_proposal = cholesky_lower(proposal_cov, "proposal covariance");
    const int n_keep = n_iter - burn_in;

    arma::vec beta = init_opt.value_or(default_mh_init(X, y));
    if (beta.n_elem != k) {
        throw std::invalid_argument("init must have the same length as the number of columns in X.");
    }

    std::mt19937_64 rng = make_rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    double current_log_post = log_posterior(X, q, beta, prior);
    arma::mat draws(n_keep, k, arma::fill::zeros);
    int accept_count = 0;

    for (int iter = 0; iter < n_iter; ++iter) {
        const arma::vec proposal = beta + chol_proposal * standard_normal_draw(rng, k);
        const double proposal_log_post = log_posterior(X, q, proposal, prior);
        const double log_u = std::log(unif(rng));

        if (std::isfinite(proposal_log_post) && log_u < (proposal_log_post - current_log_post)) {
            beta = proposal;
            current_log_post = proposal_log_post;
            ++accept_count;
        }

        if (iter >= burn_in) {
            draws.row(iter - burn_in) = beta.t();
        }
    }

    return MhResult{
        draws,
        arma::mean(draws, 0).t(),
        draw_summary_sd(draws).t(),
        static_cast<double>(accept_count) / static_cast<double>(n_iter),
    };
}

}  // namespace probit_zeroshot
