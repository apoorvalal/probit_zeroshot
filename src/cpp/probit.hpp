#pragma once

#include <armadillo>

#include <cstdint>
#include <optional>

namespace probit_zeroshot {

struct MleResult {
    arma::vec coefficients;
    arma::mat vcov;
    arma::vec se;
    double loglik;
    int iterations;
    bool converged;
};

struct GibbsResult {
    arma::mat beta_draws;
    arma::vec posterior_mean;
    arma::vec posterior_sd;
};

struct MhResult {
    arma::mat beta_draws;
    arma::vec posterior_mean;
    arma::vec posterior_sd;
    double acceptance_rate;
};

MleResult probit_mle(
    const arma::mat& X,
    const arma::vec& y,
    int max_iter = 100,
    double tol = 1e-8
);

GibbsResult probit_gibbs(
    const arma::mat& X,
    const arma::vec& y,
    int n_iter = 3500,
    int burn_in = 500,
    const std::optional<arma::vec>& beta0 = std::nullopt,
    const std::optional<arma::mat>& Sigma0 = std::nullopt,
    const std::optional<std::uint64_t>& seed = std::nullopt
);

MhResult probit_mh(
    const arma::mat& X,
    const arma::vec& y,
    int n_iter = 10000,
    int burn_in = 2000,
    double scale = 1.0,
    const std::optional<arma::vec>& beta0 = std::nullopt,
    const std::optional<arma::mat>& Sigma0 = std::nullopt,
    const std::optional<arma::vec>& init = std::nullopt,
    const std::optional<std::uint64_t>& seed = std::nullopt
);

}  // namespace probit_zeroshot
