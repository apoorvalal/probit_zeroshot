from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from time import perf_counter
from typing import Any, Iterable

import numpy as np
from numpy.typing import NDArray

from .api import MLEResult, PosteriorResult, fit_gibbs, fit_mh, fit_mle

FloatArray = NDArray[np.float64]
_STANDARD_NORMAL = NormalDist()


@dataclass(frozen=True)
class ProbitDataset:
    X: FloatArray
    y: FloatArray
    latent: FloatArray
    true_beta: FloatArray


def simulate_probit_data(
    n: int,
    *,
    beta: Iterable[float] = (-1.0, 0.5),
    seed: int | None = None,
) -> ProbitDataset:
    if n <= 0:
        raise ValueError("n must be strictly positive.")

    beta_array = np.asarray(tuple(beta), dtype=np.float64)
    if beta_array.ndim != 1 or beta_array.shape[0] != 2:
        raise ValueError("The default simulator expects a length-2 beta vector for intercept and one covariate.")

    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    X = np.column_stack((np.ones(n, dtype=np.float64), x1))
    latent = X @ beta_array + rng.normal(size=n)
    y = (latent > 0.0).astype(np.float64)
    return ProbitDataset(X=X, y=y, latent=latent, true_beta=beta_array)


def _interval(result: MLEResult | PosteriorResult, level: float = 0.95) -> FloatArray:
    if isinstance(result, MLEResult):
        return result.confint(level)
    return result.credible_interval(level)


def _point_estimate(result: MLEResult | PosteriorResult) -> FloatArray:
    if isinstance(result, MLEResult):
        return result.coefficients
    return result.posterior_mean


def _time_call(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    start = perf_counter()
    out = fn(*args, **kwargs)
    return out, perf_counter() - start


def monte_carlo_study(
    *,
    sample_sizes: Iterable[int] = (200, 500, 1000, 5000),
    replications: int = 500,
    true_beta: Iterable[float] = (-1.0, 0.5),
    mle_kwargs: dict[str, Any] | None = None,
    gibbs_kwargs: dict[str, Any] | None = None,
    mh_kwargs: dict[str, Any] | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    if replications <= 0:
        raise ValueError("replications must be strictly positive.")

    true_beta_array = np.asarray(tuple(true_beta), dtype=np.float64)
    z_score = _STANDARD_NORMAL.inv_cdf(0.975)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    mle_options = dict(mle_kwargs or {})
    gibbs_options = dict(gibbs_kwargs or {})
    mh_options = dict(mh_kwargs or {})

    for n in sample_sizes:
        estimates: dict[str, list[FloatArray]] = {"mle": [], "gibbs": [], "mh": []}
        intervals: dict[str, list[FloatArray]] = {"mle": [], "gibbs": [], "mh": []}
        timings: dict[str, list[float]] = {"mle": [], "gibbs": [], "mh": []}
        mh_acceptance: list[float] = []

        for _ in range(replications):
            dataset = simulate_probit_data(n, beta=true_beta_array, seed=int(rng.integers(0, 2**32 - 1)))

            mle_result, mle_time = _time_call(fit_mle, dataset.X, dataset.y, **mle_options)
            gibbs_result, gibbs_time = _time_call(
                fit_gibbs,
                dataset.X,
                dataset.y,
                seed=int(rng.integers(0, 2**32 - 1)),
                **gibbs_options,
            )
            mh_result, mh_time = _time_call(
                fit_mh,
                dataset.X,
                dataset.y,
                seed=int(rng.integers(0, 2**32 - 1)),
                **mh_options,
            )

            estimates["mle"].append(mle_result.coefficients)
            estimates["gibbs"].append(gibbs_result.posterior_mean)
            estimates["mh"].append(mh_result.posterior_mean)

            intervals["mle"].append(np.column_stack((mle_result.coefficients - z_score * mle_result.se, mle_result.coefficients + z_score * mle_result.se)))
            intervals["gibbs"].append(gibbs_result.credible_interval())
            intervals["mh"].append(mh_result.credible_interval())

            timings["mle"].append(mle_time)
            timings["gibbs"].append(gibbs_time)
            timings["mh"].append(mh_time)
            if mh_result.acceptance_rate is not None:
                mh_acceptance.append(mh_result.acceptance_rate)

        for method in ("mle", "gibbs", "mh"):
            method_estimates = np.stack(estimates[method], axis=0)
            method_intervals = np.stack(intervals[method], axis=0)
            method_times = np.asarray(timings[method], dtype=np.float64)

            for index in range(true_beta_array.shape[0]):
                lower = method_intervals[:, index, 0]
                upper = method_intervals[:, index, 1]
                rows.append(
                    {
                        "sample_size": n,
                        "method": method,
                        "parameter": f"beta_{index}",
                        "bias": float(np.mean(method_estimates[:, index] - true_beta_array[index])),
                        "rmse": float(np.sqrt(np.mean((method_estimates[:, index] - true_beta_array[index]) ** 2))),
                        "coverage": float(np.mean((lower <= true_beta_array[index]) & (true_beta_array[index] <= upper))),
                        "avg_time_seconds": float(np.mean(method_times)),
                        "mean_acceptance_rate": float(np.mean(mh_acceptance)) if method == "mh" and mh_acceptance else None,
                    }
                )

    return rows
