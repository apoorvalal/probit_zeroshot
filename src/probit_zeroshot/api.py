from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core

FloatArray = NDArray[np.float64]
_STANDARD_NORMAL = NormalDist()


def _as_design_matrix(X: ArrayLike) -> FloatArray:
    array = np.asarray(X, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("X must be non-empty.")
    return np.ascontiguousarray(array)


def _as_binary_vector(y: ArrayLike, *, n_rows: int) -> FloatArray:
    array = np.asarray(y, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("y must be a one-dimensional array.")
    if array.shape[0] != n_rows:
        raise ValueError("y must have one entry for each row in X.")
    if not np.all(np.isin(array, (0.0, 1.0))):
        raise ValueError("y must contain only binary values encoded as 0 or 1.")
    return np.ascontiguousarray(array)


def _as_optional_vector(value: ArrayLike | None, *, expected_size: int, name: str) -> FloatArray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or array.shape[0] != expected_size:
        raise ValueError(f"{name} must be a one-dimensional array with length {expected_size}.")
    return np.ascontiguousarray(array)


def _as_optional_matrix(value: ArrayLike | None, *, expected_size: int, name: str) -> FloatArray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape != (expected_size, expected_size):
        raise ValueError(f"{name} must have shape ({expected_size}, {expected_size}).")
    return np.ascontiguousarray(array)


@dataclass(frozen=True)
class MLEResult:
    coefficients: FloatArray
    vcov: FloatArray
    se: FloatArray
    loglik: float
    iterations: int
    converged: bool

    def confint(self, level: float = 0.95) -> FloatArray:
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1).")
        z_score = _STANDARD_NORMAL.inv_cdf(0.5 + level / 2.0)
        half_width = z_score * self.se
        return np.column_stack((self.coefficients - half_width, self.coefficients + half_width))


@dataclass(frozen=True)
class PosteriorResult:
    draws: FloatArray
    posterior_mean: FloatArray
    posterior_sd: FloatArray
    acceptance_rate: float | None = None

    def credible_interval(self, level: float = 0.95) -> FloatArray:
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1).")
        tail = (1.0 - level) / 2.0
        return np.quantile(self.draws, [tail, 1.0 - tail], axis=0).T


def _wrap_mle_result(payload: dict[str, Any]) -> MLEResult:
    return MLEResult(
        coefficients=np.asarray(payload["coefficients"], dtype=np.float64),
        vcov=np.asarray(payload["vcov"], dtype=np.float64),
        se=np.asarray(payload["se"], dtype=np.float64),
        loglik=float(payload["loglik"]),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
    )


def _wrap_posterior_result(payload: dict[str, Any], *, acceptance_rate: float | None = None) -> PosteriorResult:
    return PosteriorResult(
        draws=np.asarray(payload["beta_draws"], dtype=np.float64),
        posterior_mean=np.asarray(payload["posterior_mean"], dtype=np.float64),
        posterior_sd=np.asarray(payload["posterior_sd"], dtype=np.float64),
        acceptance_rate=acceptance_rate,
    )


def fit_mle(X: ArrayLike, y: ArrayLike, *, max_iter: int = 100, tol: float = 1e-8) -> MLEResult:
    X_array = _as_design_matrix(X)
    y_array = _as_binary_vector(y, n_rows=X_array.shape[0])
    return _wrap_mle_result(_core.probit_mle(X_array, y_array, max_iter=max_iter, tol=tol))


def fit_gibbs(
    X: ArrayLike,
    y: ArrayLike,
    *,
    n_iter: int = 3500,
    burn_in: int = 500,
    beta0: ArrayLike | None = None,
    Sigma0: ArrayLike | None = None,
    seed: int | None = None,
) -> PosteriorResult:
    X_array = _as_design_matrix(X)
    y_array = _as_binary_vector(y, n_rows=X_array.shape[0])
    k = X_array.shape[1]
    payload = _core.probit_gibbs(
        X_array,
        y_array,
        n_iter=n_iter,
        burn_in=burn_in,
        beta0=_as_optional_vector(beta0, expected_size=k, name="beta0"),
        Sigma0=_as_optional_matrix(Sigma0, expected_size=k, name="Sigma0"),
        seed=seed,
    )
    return _wrap_posterior_result(payload)


def fit_mh(
    X: ArrayLike,
    y: ArrayLike,
    *,
    n_iter: int = 10000,
    burn_in: int = 2000,
    scale: float = 1.0,
    beta0: ArrayLike | None = None,
    Sigma0: ArrayLike | None = None,
    init: ArrayLike | None = None,
    seed: int | None = None,
) -> PosteriorResult:
    X_array = _as_design_matrix(X)
    y_array = _as_binary_vector(y, n_rows=X_array.shape[0])
    k = X_array.shape[1]
    payload = _core.probit_mh(
        X_array,
        y_array,
        n_iter=n_iter,
        burn_in=burn_in,
        scale=scale,
        beta0=_as_optional_vector(beta0, expected_size=k, name="beta0"),
        Sigma0=_as_optional_matrix(Sigma0, expected_size=k, name="Sigma0"),
        init=_as_optional_vector(init, expected_size=k, name="init"),
        seed=seed,
    )
    acceptance_rate = float(payload["acceptance_rate"])
    return _wrap_posterior_result(payload, acceptance_rate=acceptance_rate)
