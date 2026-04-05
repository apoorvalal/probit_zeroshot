from __future__ import annotations

import numpy as np
import pytest
from statsmodels.discrete.discrete_model import Probit

import probit_zeroshot as pz


@pytest.mark.parametrize(("sample_size", "seed"), [(400, 17), (1_000, 123)])
def test_mle_matches_statsmodels_probit_coefficients(sample_size: int, seed: int) -> None:
    dataset = pz.simulate_probit_data(sample_size, seed=seed)
    result = pz.fit_mle(dataset.X, dataset.y)
    reference = Probit(dataset.y, dataset.X).fit(disp=False)

    assert result.converged, "Compiled MLE did not converge on a dataset where statsmodels.Probit succeeded."
    np.testing.assert_allclose(result.coefficients, reference.params, atol=5e-3, rtol=1e-3)


def test_mle_matches_statsmodels_probit_inference_outputs() -> None:
    dataset = pz.simulate_probit_data(1_200, seed=202)
    result = pz.fit_mle(dataset.X, dataset.y)
    reference = Probit(dataset.y, dataset.X).fit(disp=False)

    np.testing.assert_allclose(result.se, reference.bse, atol=5e-3, rtol=1e-3)
    np.testing.assert_allclose(result.vcov, reference.cov_params(), atol=8e-3, rtol=2e-3)
    np.testing.assert_allclose(result.confint(), reference.conf_int(), atol=1e-2, rtol=2e-3)
    assert abs(result.loglik - float(reference.llf)) < 1e-6


def test_bayesian_estimators_track_mle() -> None:
    dataset = pz.simulate_probit_data(800, seed=321)
    mle = pz.fit_mle(dataset.X, dataset.y)
    gibbs = pz.fit_gibbs(dataset.X, dataset.y, n_iter=2_000, burn_in=500, seed=322)
    mh = pz.fit_mh(dataset.X, dataset.y, n_iter=5_000, burn_in=1_000, scale=2.5, seed=323)

    np.testing.assert_allclose(gibbs.posterior_mean, mle.coefficients, atol=0.12, rtol=0.05)
    np.testing.assert_allclose(mh.posterior_mean, mle.coefficients, atol=0.12, rtol=0.05)
    assert 0.20 <= mh.acceptance_rate <= 0.50
    assert gibbs.draws.shape == (1_500, 2)
    assert mh.draws.shape == (4_000, 2)


def test_monte_carlo_study_returns_expected_metrics() -> None:
    rows = pz.monte_carlo_study(
        sample_sizes=(200,),
        replications=4,
        gibbs_kwargs={"n_iter": 500, "burn_in": 100},
        mh_kwargs={"n_iter": 1_000, "burn_in": 200, "scale": 2.5},
        seed=99,
    )

    assert len(rows) == 6
    methods = {row["method"] for row in rows}
    parameters = {row["parameter"] for row in rows}
    assert methods == {"mle", "gibbs", "mh"}
    assert parameters == {"beta_0", "beta_1"}
    assert all("coverage" in row for row in rows)
