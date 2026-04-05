from __future__ import annotations

import numpy as np

import probit_zeroshot as pz


def main() -> None:
    dataset = pz.simulate_probit_data(1_000, seed=123)

    mle = pz.fit_mle(dataset.X, dataset.y)
    gibbs = pz.fit_gibbs(dataset.X, dataset.y, n_iter=2_000, burn_in=500, seed=124)
    mh = pz.fit_mh(dataset.X, dataset.y, n_iter=5_000, burn_in=1_000, scale=2.5, seed=125)

    print("True beta:", np.round(dataset.true_beta, 4))
    print("MLE:", np.round(mle.coefficients, 4))
    print("Gibbs posterior mean:", np.round(gibbs.posterior_mean, 4))
    print("MH posterior mean:", np.round(mh.posterior_mean, 4))
    print(f"MLE converged in {mle.iterations} iterations: {mle.converged}")
    print(f"MH acceptance rate: {mh.acceptance_rate:.3f}")


if __name__ == "__main__":
    main()
