# probit-zeroshot

`probit-zeroshot` is a Python package implementing three probit regression estimators with a compiled C++ backend:

- Maximum likelihood estimation via Newton-Raphson
- Bayesian Gibbs sampling via Albert-Chib latent-variable augmentation
- Random-walk Metropolis-Hastings MCMC

The package exists as a direct response to an implementation prompt and a PDF specification supplied in this repository. This README is intentionally detailed. It documents:

- what the original assignment required
- what the reference material specified
- how that specification was translated into a Python package
- why the implementation took the shape it did
- what was validated, what was adapted, and where the implementation deliberately differs from the source document

## Quick Summary

The high-level result is:

- the numerical core is implemented in C++ using `pybind11` and `armadillo`
- the package is built with `scikit-build-core` and `CMake`
- the public Python API lives under `src/probit_zeroshot/`
- the repository includes examples, a CLI, tests, and a Quarto report
- the Monte Carlo data-generating process in the PDF is implemented in Python
- the package was verified with local runs of the demo, CLI, pytest suite, and Quarto render

## Original Prompt

The direct user request that drove this repository was:

> read probit.pdf for a spec of 3 methods for implementing probit regression. Implement it in a python package with underlying numerically intensive steps implemented in cpp (bound via pybind11 - linalg in armadillo) or rust (bound via pyo3 + maturin - linalg in ndarray). Write a full fledged package with demos and tests.

That prompt imposed several explicit requirements:

1. The implementation had to be based on the contents of `probit.pdf`, not on a guessed or generic probit implementation.
2. The project had to be a real Python package, not a one-off script.
3. The computationally intensive parts had to live in native code.
4. The native layer had to use one of two allowed paths:
   - C++ with `pybind11` and linear algebra in `armadillo`
   - Rust with `pyo3` and `maturin` and linear algebra in `ndarray`
5. The package had to include demos and tests.

There were also repository-level working instructions provided through `AGENTS.md` and the environment context. Those instructions mattered because they influenced tooling and deliverables even though they were not statistical requirements.

## Reference Material Provided

Two categories of reference material shaped the implementation.

### 1. Statistical and algorithmic specification: `probit.pdf`

The file [`probit.pdf`](probit.pdf) is the primary technical specification. Its title is:

`Probit Model: Three C++ Estimators via Rcpp - MLE (Newton-Raphson) · Bayesian Gibbs · Metropolis-Hastings`

The document is written in the language of an Rcpp/StatsClaw workflow, but it cleanly specifies the underlying statistical model, algorithmic steps, interfaces, and simulation targets. The relevant sections are:

- Section 1: model and notation
- Section 2: MLE via Newton-Raphson
- Section 3: Bayesian Gibbs sampler
- Section 4: Metropolis-Hastings MCMC
- Section 5: shared utilities
- Section 6: Monte Carlo simulation study

### 2. Repository and workflow instructions: `AGENTS.md`

The session also included repository instructions that constrained tooling and style. The important ones were:

- use `uv` for environment management instead of `pip`
- create and use a `uv` virtual environment if one does not already exist
- use Quarto for rendered reports
- set `embed-resources: true` for HTML reports
- use full-width report rendering
- keep code present in the report but folded
- keep code and output professional in tone
- avoid decorative or playful output
- do not commit or push changes automatically
- if on `master` or `main`, suggest a branch before committing

These instructions affected package setup, reporting, and local verification.

## What The PDF Specification Says

This section translates the PDF into plain project requirements.

### Model and notation

The PDF defines a latent-variable probit model:

```text
y_i* = x_i' beta + epsilon_i
epsilon_i ~ N(0, 1)
y_i = 1(y_i* > 0)
```

This implies:

```text
Pr(y_i = 1 | x_i) = Phi(x_i' beta)
```

The document uses the following notation:

- `N`: sample size
- `k`: number of covariates, including intercept
- `X in R^(N x k)`: design matrix
- `phi(.)`: standard normal PDF
- `Phi(.)`: standard normal CDF

For the simulation study, the PDF specifies the data-generating process:

```text
Pr(y = 1 | x1) = Phi(-1 + 0.5 x1)
x1 ~ N(0, 1)
true beta = (-1, 0.5)'
```

That DGP is implemented directly in the package simulator.

### Method 1: MLE via Newton-Raphson

The PDF gives the log-likelihood:

```text
l(beta) = sum_i [ y_i log Phi(x_i' beta) + (1 - y_i) log(1 - Phi(x_i' beta)) ]
```

It then rewrites the problem using:

- `q_i = 2 y_i - 1`
- `eta_i = x_i' beta`
- `lambda_i = phi(q_i eta_i) / Phi(q_i eta_i)`

From there the score and Hessian are:

- `grad = X' w`
- `w_i = q_i lambda_i`
- `H = -X' D X`
- `d_i = lambda_i (lambda_i + q_i eta_i)`

The specified algorithm is:

1. initialize `beta = 0`
2. repeatedly compute `w` and `D`
3. update with a Newton step
4. stop when the coefficient change norm is below `1e-8`
5. return coefficients, covariance matrix, standard errors, and log-likelihood

The PDF also explicitly says:

- use log-space normal CDF computations for stability
- solve linear systems rather than explicitly inverting the Hessian

### Method 2: Bayesian Gibbs sampler

The PDF specifies a Gaussian prior:

```text
beta ~ N(beta0, Sigma0)
```

with default diffuse choice:

- `beta0 = 0`
- `Sigma0 = 100 I`

The Gibbs sampler is the standard Albert-Chib latent-variable construction. It introduces latent Gaussian values `y*` and alternates between:

1. sampling `y_i*` from a truncated normal implied by the observed `y_i`
2. sampling `beta` from a Gaussian full conditional

The full conditional is:

```text
beta | X, y* ~ N(beta_tilde, Sigma_tilde)
Sigma_tilde = (Sigma0^(-1) + X'X)^(-1)
beta_tilde = Sigma_tilde (Sigma0^(-1) beta0 + X'y*)
```

The truncated normal draw is specified through inverse-CDF sampling. The PDF also highlights one implementation optimization:

- `Sigma_tilde` and its Cholesky factor depend only on `X` and the prior, so compute them once outside the Gibbs loop

### Method 3: Metropolis-Hastings MCMC

The PDF defines the log-posterior up to an additive constant as:

```text
log p(beta | X, y) = l(beta) - 0.5 (beta - beta0)' Sigma0^(-1) (beta - beta0)
```

The proposal is a random walk:

```text
beta' = beta^(t) + epsilon
epsilon ~ N(0, s^2 (X'X)^(-1))
```

The sampler accepts with standard probability:

```text
alpha = min(1, exp(log p(beta' | .) - log p(beta^(t) | .)))
```

The PDF also recommends:

- initializing the chain at the MLE for faster convergence
- tuning the scale `s` to obtain acceptance in the rough range of 25 percent to 40 percent

### Shared utilities

The PDF lists three shared computational utilities:

- a stable `log Phi`
- a regular `Phi`
- a truncated normal sampler based on inverse CDF

These were implemented inside the C++ core rather than as a separate `utils.cpp` file, because in this package structure there was no practical benefit to splitting them from the estimator implementation.

### Monte Carlo study

The PDF specifies a simulation design with:

- sample sizes `{200, 500, 1000, 5000}`
- `R = 500` replications per scenario
- MLE settings `max_iter = 100`, `tol = 1e-8`
- Gibbs settings `n_iter = 3500`, `burn_in = 500`
- MH settings `n_iter = 10000`, `burn_in = 2000`, `s = 1`
- diffuse prior `beta0 = 0`, `Sigma0 = 100 I_2`

It also defines evaluation metrics:

- bias
- RMSE
- coverage
- runtime

And it states acceptance criteria, including:

- MLE should agree with `glm(..., link="probit")` within 0.05
- Gibbs and MH posterior means should be within 0.1 of MLE for `N >= 500`
- MH acceptance should fall between 20 percent and 50 percent
- coverage should fall between 90 percent and 99 percent
- MLE should be materially faster than Gibbs
- R package checks should pass

Those criteria were used as guidance, but because the target artifact here is a Python package rather than an R package, the R-specific installation and `R CMD check` criteria were adapted rather than copied literally.

## Translation From PDF To Python Package

The PDF is written for an Rcpp package. The implementation request, however, explicitly asked for a Python package. That required a careful translation layer between:

- the original statistical specification
- the desired public language interface
- the allowed native-code backends

The main translation decisions were:

1. Preserve the statistical algorithms exactly where possible.
2. Preserve the default prior and algorithm defaults from the PDF unless there was a strong operational reason not to.
3. Translate the Rcpp interface concepts into Python-native result objects.
4. Replace R-specific tooling requirements with Python packaging and test equivalents.
5. Keep the package structured enough that a reviewer can trace every part of the PDF to a concrete file.

## Why C++ Was Chosen Instead Of Rust

The original prompt allowed either:

- C++ with `pybind11` and `armadillo`
- Rust with `pyo3` and `maturin` and `ndarray`

The implementation uses the C++ path for concrete reasons:

1. The PDF itself is framed as a C++ implementation specification.
2. The local machine already had a working C++ toolchain and `armadillo` installed.
3. `pybind11` plus `armadillo` is a natural fit for dense linear algebra and NumPy interop.
4. The C++ path reduced environmental risk and avoided introducing a Rust packaging stack that the prompt did not require.
5. The user asked for a full package with demos and tests, so minimizing build-system fragility mattered.

This was a pragmatic decision. The Rust path would also have been valid, but would not have added value relative to the specification and available toolchain.

## Package Architecture

The package is organized into a thin Python API over a compiled numerical backend.

### Build and packaging files

- [`pyproject.toml`](pyproject.toml): project metadata, Python dependencies, pytest settings, and build backend configuration
- [`CMakeLists.txt`](CMakeLists.txt): native extension build definition
- [`uv.lock`](uv.lock): locked environment state after dependency resolution

### Native layer

- [`src/cpp/probit.hpp`](src/cpp/probit.hpp): C++ result structs and function declarations
- [`src/cpp/probit.cpp`](src/cpp/probit.cpp): implementation of MLE, Gibbs, MH, and supporting numeric utilities
- [`src/cpp/bindings.cpp`](src/cpp/bindings.cpp): `pybind11` bindings that translate between NumPy arrays and Armadillo objects

### Python layer

- [`src/probit_zeroshot/__init__.py`](src/probit_zeroshot/__init__.py): public package exports
- [`src/probit_zeroshot/api.py`](src/probit_zeroshot/api.py): user-facing fit functions and typed result containers
- [`src/probit_zeroshot/simulation.py`](src/probit_zeroshot/simulation.py): simulation DGP and Monte Carlo study helper
- [`src/probit_zeroshot/cli.py`](src/probit_zeroshot/cli.py): command-line demonstration entry point

### Documentation and examples

- [`examples/run_demo.py`](examples/run_demo.py): small executable demo on simulated data
- [`reports/probit_demo.qmd`](reports/probit_demo.qmd): Quarto report with folded code and full-width HTML rendering
- [`reports/probit_demo.html`](reports/probit_demo.html): rendered HTML output

### Tests

- [`tests/test_api.py`](tests/test_api.py): statistical smoke tests and integration checks

## Implementation Choices In Detail

This is the core design-rationale section.

### 1. Thin Python wrapper, heavy C++ core

The prompt specifically required that numerically intensive steps be implemented in native code. That means the main computational loops had to stay out of pure Python. The chosen split is:

- Python handles input validation, result packaging, user ergonomics, and convenience helpers.
- C++ handles repeated linear algebra, iterative optimization, MCMC state transitions, and truncated-normal sampling.

This split keeps the package pleasant to use from Python without violating the native-core requirement.

### 2. `pybind11` rather than a handwritten Python C API

`pybind11` was chosen because:

- it is explicitly compatible with the prompt
- it handles NumPy conversion cleanly
- it reduces low-level binding boilerplate
- it keeps the focus on the numerical algorithms rather than extension plumbing

### 3. `armadillo` for matrix algebra

`armadillo` was chosen because:

- the prompt explicitly named it for the C++ path
- the algorithms are dense-matrix oriented
- it provides clean access to solves, Cholesky factors, inverse symmetric positive definite routines, and matrix products

Important linear algebra operations implemented with Armadillo include:

- `X'X`
- `X'DX`
- SPD inversion for covariance matrices
- linear system solves for Newton updates
- Cholesky factors for posterior Gaussian draws and MH proposals

### 4. `scikit-build-core` and `CMake` for builds

The compiled extension needed a modern Python packaging path. `scikit-build-core` plus `CMake` was used because:

- it is a clean fit for `pybind11` projects
- it integrates well with `uv`
- it avoids ad hoc shell build steps
- it keeps the build configuration explicit and reproducible

### 5. Public Python result objects instead of raw dictionaries

The PDF proposes Rcpp functions returning lists. The binding layer still emits simple payload dictionaries, but the Python public API wraps those into dataclasses:

- `MLEResult`
- `PosteriorResult`

This improves usability without changing the numerical core. It also makes it natural to add convenience methods:

- `MLEResult.confint()`
- `PosteriorResult.credible_interval()`

### 6. Input validation in Python and in C++

Validation exists in both layers:

- Python validates dimensions and shapes before calling the extension.
- C++ validates again so the core is not dependent on Python behaving perfectly.

This is defensive design. It makes the extension safer to call directly and gives clearer failure modes.

### 7. Numerical-stability decisions

Several implementation choices were made specifically to make the algorithms more robust.

#### Stable normal CDF computations

The PDF recommends log-space computation for `log Phi(x)`. In the original Rcpp framing, that would likely use `R::pnorm(..., log=TRUE)`. In this standalone Python/C++ package there is no embedded R runtime, so the implementation instead uses:

- `std::erfc` for the regular normal CDF
- a left-tail asymptotic approximation for very negative arguments in `log_normal_cdf`

This was done to avoid numerical underflow when the Newton or MH routines evaluate extreme tail probabilities.

#### Inverse normal CDF implementation

The truncated normal sampler in the PDF is inverse-CDF based. To support that without pulling in a heavy special-functions dependency, the C++ code implements a rational approximation to the inverse normal CDF. This keeps the extension self-contained.

#### Truncated normal sampling

The Gibbs sampler needs repeated draws from:

- `TN(mu, 1; 0, +inf)` when `y = 1`
- `TN(mu, 1; -inf, 0)` when `y = 0`

The implementation follows the PDF's inverse-CDF logic. It converts bounds into probability space, samples uniformly between the truncated CDF endpoints, and maps back through the inverse normal CDF.

#### Solves instead of explicit inverse for the Newton step

The PDF explicitly says to solve linear systems rather than explicitly invert the Hessian. The implementation follows that instruction:

- Newton updates use a linear solve for the SPD system associated with `X'DX`
- covariance matrices are only inverted when an actual covariance matrix is part of the returned result

#### Small regularization fallbacks

For SPD inversion and Cholesky operations, the code applies a tiny diagonal regularization if the exact operation fails. This is a practical safeguard for near-singular or borderline numerical cases.

### 8. Newton-Raphson with step-halving safeguard

The pure PDF algorithm describes a standard Newton step. In practice, full Newton updates can overshoot when the current iterate is poor or the likelihood surface is locally sharp. The implementation therefore adds a simple backtracking rule:

- compute the full Newton step
- if the candidate reduces the log-likelihood, halve the step repeatedly until the log-likelihood no longer worsens or the step becomes very small

This is a common stabilization strategy. It is not a change to the target estimator; it is an implementation safeguard that improves reliability.

### 9. MLE warm start for MH

The PDF recommends initializing MH from the MLE. The package follows that recommendation by default:

- if the caller supplies `init`, use it
- otherwise compute an MLE and start from that
- if MLE fails for some reason, fall back to zeros rather than failing before the sampler begins

This keeps the default user experience aligned with the specification while still handling edge cases.

### 10. Prior defaults

The default prior in both Bayesian methods follows the PDF:

- `beta0 = 0`
- `Sigma0 = 100 I`

The Python API exposes both as optional overrides so the package remains usable beyond the exact Monte Carlo setup.

### 11. Maintaining the PDF's MH API default while tuning demos separately

The PDF's formal interface uses `scale = 1.0` for MH. The package preserves that default in `fit_mh`, because the goal was to stay faithful to the specification.

However, in empirical local testing on the PDF's DGP:

- `scale = 1.0` often produced acceptance above the PDF's target range
- a value around `2.5` produced acceptance closer to the target 20 percent to 50 percent band

Because of that:

- the library default remains `scale = 1.0`
- the demo script, CLI default, report, and tests use `scale = 2.5`

This is an intentional distinction between API fidelity and practical demonstration behavior.

### 12. Python-friendly simulation utilities

The PDF specifies a Monte Carlo study design but not a Python interface. The package adds:

- `simulate_probit_data()`
- `monte_carlo_study()`

These functions make the specification executable from Python. They are convenience layers, not alternative estimators.

### 13. Quarto report as the requested demo artifact

The user asked for demos. The repository instructions additionally required Quarto for rendered reports. That led to two complementary demo forms:

- a lightweight executable script for quick terminal use
- a Quarto report for literate, reproducible exposition

The report obeys the repo instructions:

- `embed-resources: true`
- `page-layout: full`
- code included but folded

### 14. Testing strategy

The tests are designed as development-time verification rather than a full 500-replication certification suite. They cover:

- MLE agreement with a trusted reference implementation
- Gibbs and MH posterior means being close to MLE on simulated data
- MH acceptance falling in a reasonable tuned range
- Monte Carlo helper output shape and metric fields

The MLE reference is `statsmodels.Probit`, which is the natural Python analogue to the PDF's R `glm(..., link="probit")` comparison.

## Exact Mapping From Specification To Files

This section exists so a reviewer can trace the PDF requirements directly into the codebase.

### MLE

Specification items:

- log-likelihood
- gradient and Hessian in terms of `q`, `lambda`, and `D`
- Newton-Raphson iterations
- coefficient, covariance, standard-error, and log-likelihood output

Implementation locations:

- C++ algorithm: [`src/cpp/probit.cpp`](src/cpp/probit.cpp)
- binding entry point: [`src/cpp/bindings.cpp`](src/cpp/bindings.cpp)
- Python public function: [`src/probit_zeroshot/api.py`](src/probit_zeroshot/api.py)

### Gibbs

Specification items:

- Gaussian prior
- latent truncated-normal `y*` update
- Gaussian conditional draw for `beta`
- precompute posterior covariance and Cholesky factor

Implementation locations:

- C++ algorithm: [`src/cpp/probit.cpp`](src/cpp/probit.cpp)
- Python public function: [`src/probit_zeroshot/api.py`](src/probit_zeroshot/api.py)

### MH

Specification items:

- log-posterior
- random-walk Gaussian proposal using `(X'X)^(-1)`
- MLE warm start
- acceptance-rate output

Implementation locations:

- C++ algorithm: [`src/cpp/probit.cpp`](src/cpp/probit.cpp)
- Python public function: [`src/probit_zeroshot/api.py`](src/probit_zeroshot/api.py)

### Shared utilities

Specification items:

- stable `log Phi`
- regular `Phi`
- inverse-CDF truncated-normal sampler

Implementation locations:

- helper functions inside [`src/cpp/probit.cpp`](src/cpp/probit.cpp)

### Monte Carlo study

Specification items:

- DGP
- sample-size scenarios
- bias, RMSE, coverage, and timing metrics

Implementation locations:

- simulator and study helper: [`src/probit_zeroshot/simulation.py`](src/probit_zeroshot/simulation.py)
- rendered demonstration: [`reports/probit_demo.qmd`](reports/probit_demo.qmd)

## Deviations, Adaptations, And Honest Limits

Not every line of the PDF was copied literally, because the target artifact changed from an Rcpp package to a Python package.

### Adaptation 1: Rcpp interfaces became Python APIs

The PDF shows Rcpp-style exported interfaces returning `Rcpp::List`. In this repository those became:

- `fit_mle(...) -> MLEResult`
- `fit_gibbs(...) -> PosteriorResult`
- `fit_mh(...) -> PosteriorResult`

This is a translation of interface shape, not a change in estimator behavior.

### Adaptation 2: R probability helpers were replaced with standalone C++ numerics

The PDF mentions `R::pnorm`. That is appropriate inside an Rcpp extension but not appropriate inside a standalone Python package. Equivalent functionality was implemented directly in C++.

### Adaptation 3: R package checks were replaced with Python-package verification

The PDF includes R-specific acceptance items such as:

- `R CMD check`
- `R CMD INSTALL`

Those are not applicable to a Python package. The operational equivalents used here were:

- `uv sync`
- import and run the package locally
- `uv run pytest`
- run the demo script
- run the CLI
- render the Quarto report

### Adaptation 4: the full 500-replication certification study was not baked into automated tests

The PDF's full Monte Carlo design is computationally heavier than what is appropriate for a routine unit-test suite. The code supports running that full study, but the included tests use smaller settings so that local verification remains fast.

### Adaptation 5: `utils.cpp` was folded into `probit.cpp`

The PDF refers to a shared `utils.cpp`. In this codebase, those utilities are implemented as internal functions in the main C++ file. This is a packaging/layout simplification, not a substantive algorithm change.

## Environment And Tooling Choices

The repo instructions required `uv`, and the implementation follows that.

### Environment setup

The local environment was created with:

```bash
uv venv .venv
uv sync
```

### Why `uv`

`uv` was used because:

- the repository explicitly required it
- it manages the environment and dependency resolution in one workflow
- it works cleanly with modern `pyproject.toml` builds

### Development dependencies added

The project uses development dependencies for:

- `pytest` for tests
- `statsmodels` for reference MLE comparison
- `pandas` and `matplotlib` for report/demo support
- `ipykernel`, `nbformat`, `nbclient`, and `pyyaml` so Quarto can execute Python notebooks correctly

## Installation

For local development in this repository:

```bash
uv sync
```

That resolves dependencies, builds the extension, and installs the package into the repository environment.

## Usage

### Basic example

```python
import probit_zeroshot as pz

dataset = pz.simulate_probit_data(1_000, seed=123)

mle = pz.fit_mle(dataset.X, dataset.y)
gibbs = pz.fit_gibbs(dataset.X, dataset.y, n_iter=3500, burn_in=500, seed=124)
mh = pz.fit_mh(dataset.X, dataset.y, n_iter=10000, burn_in=2000, scale=2.5, seed=125)

print(mle.coefficients)
print(mle.se)
print(gibbs.posterior_mean)
print(mh.posterior_mean)
print(mh.acceptance_rate)
```

### CLI demo

```bash
uv run python -m probit_zeroshot.cli --n 400 --gibbs-iter 1000 --gibbs-burn 200 --mh-iter 3000 --mh-burn 500 --mh-scale 2.5
```

### Scripted demo

```bash
uv run python examples/run_demo.py
```

### Render the Quarto report

```bash
QUARTO_PYTHON=.venv/bin/python quarto render reports/probit_demo.qmd
```

The explicit `QUARTO_PYTHON` setting matters because Quarto needs to execute against the repository environment rather than a global interpreter.

### Run tests

```bash
uv run pytest
```

## Verification Performed During Implementation

The following checks were run locally during development:

- import the package after build
- fit MLE on simulated data
- run the example script
- tune and inspect MH acceptance behavior
- run `uv run pytest`
- render `reports/probit_demo.qmd`
- run the CLI demo

Observed outcomes during those checks:

- MLE converged quickly on simulated data
- Gibbs and MH posterior means tracked the MLE on the PDF-style DGP
- MH acceptance was more in line with the PDF target when the demo used `scale = 2.5`
- the Quarto report rendered successfully after adding the notebook-side execution dependencies

## Acceptance-Criteria Interpretation

The PDF's acceptance criteria were used as guidance. Here is how they map into this Python repository.

### C1: MLE agreement with probit GLM

Interpreted as:

- compare against `statsmodels.Probit` instead of R `glm`

Status:

- addressed in tests

### C2: Gibbs and MH posterior means close to MLE

Interpreted as:

- posterior means should be near the MLE on moderate sample sizes

Status:

- addressed in tests using simulated data and tolerances aligned with the spirit of the PDF

### C3: MH acceptance between 20 percent and 50 percent

Interpreted as:

- tune the demonstration settings, not necessarily the formal API default

Status:

- addressed in tests and demos with `scale = 2.5`

### C4: 95 percent interval coverage between 90 percent and 99 percent

Interpreted as:

- supported by the Monte Carlo helper, but not exhaustively certified in routine tests

Status:

- partially addressed; tooling exists, but a full-scale certification run is left to the user

### C5: MLE faster than Gibbs

Interpreted as:

- runtime metrics are collected in the Monte Carlo helper

Status:

- supported by the study tooling, not hard-coded as a unit test

### C6 and C7: R package installation and checks

Interpreted as:

- not applicable because this is intentionally a Python package

Status:

- replaced by Python package build, import, tests, demos, and report rendering

## File Guide

If you want to audit the implementation quickly, start here:

- [`src/cpp/probit.cpp`](src/cpp/probit.cpp): all core estimators and low-level numerics
- [`src/cpp/bindings.cpp`](src/cpp/bindings.cpp): Python binding layer
- [`src/probit_zeroshot/api.py`](src/probit_zeroshot/api.py): public API and result dataclasses
- [`src/probit_zeroshot/simulation.py`](src/probit_zeroshot/simulation.py): DGP and Monte Carlo study logic
- [`tests/test_api.py`](tests/test_api.py): correctness and integration checks
- [`reports/probit_demo.qmd`](reports/probit_demo.qmd): narrative demo

## Final Notes

This repository is best understood as a faithful Python adaptation of an Rcpp-oriented probit specification. The important design principle throughout was:

- preserve the statistical methods
- preserve the requested compiled-core architecture
- adapt the interface and tooling to Python in a way that remains inspectable and maintainable

The package is therefore not just a collection of functions. It is a traceable implementation of a specific assignment, with the original task, the source specification, the adaptation decisions, and the local verification steps documented in one place.
