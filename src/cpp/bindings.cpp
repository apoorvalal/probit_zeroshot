#include "probit.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>

namespace py = pybind11;

namespace {

arma::mat array_to_mat(const py::array_t<double, py::array::c_style | py::array::forcecast>& array) {
    const py::buffer_info buffer = array.request();
    if (buffer.ndim != 2) {
        throw std::invalid_argument("Expected a two-dimensional NumPy array.");
    }

    const auto n_rows = static_cast<arma::uword>(buffer.shape[0]);
    const auto n_cols = static_cast<arma::uword>(buffer.shape[1]);
    const auto* data = static_cast<const double*>(buffer.ptr);

    arma::mat out(n_rows, n_cols);
    for (arma::uword row = 0; row < n_rows; ++row) {
        for (arma::uword col = 0; col < n_cols; ++col) {
            out(row, col) = data[row * n_cols + col];
        }
    }
    return out;
}

arma::vec array_to_vec(const py::array_t<double, py::array::c_style | py::array::forcecast>& array) {
    const py::buffer_info buffer = array.request();
    if (buffer.ndim != 1) {
        throw std::invalid_argument("Expected a one-dimensional NumPy array.");
    }

    const auto n_elem = static_cast<arma::uword>(buffer.shape[0]);
    const auto* data = static_cast<const double*>(buffer.ptr);

    arma::vec out(n_elem);
    for (arma::uword idx = 0; idx < n_elem; ++idx) {
        out(idx) = data[idx];
    }
    return out;
}

std::optional<arma::vec> maybe_vec(py::handle obj) {
    if (obj.is_none()) {
        return std::nullopt;
    }
    return array_to_vec(py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj));
}

std::optional<arma::mat> maybe_mat(py::handle obj) {
    if (obj.is_none()) {
        return std::nullopt;
    }
    return array_to_mat(py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj));
}

std::optional<std::uint64_t> maybe_seed(py::handle obj) {
    if (obj.is_none()) {
        return std::nullopt;
    }
    return py::cast<std::uint64_t>(obj);
}

py::array_t<double> vec_to_array(const arma::vec& vec) {
    py::array_t<double> out(vec.n_elem);
    auto view = out.mutable_unchecked<1>();
    for (arma::uword idx = 0; idx < vec.n_elem; ++idx) {
        view(idx) = vec(idx);
    }
    return out;
}

py::array_t<double> mat_to_array(const arma::mat& mat) {
    py::array_t<double> out({mat.n_rows, mat.n_cols});
    auto view = out.mutable_unchecked<2>();
    for (arma::uword row = 0; row < mat.n_rows; ++row) {
        for (arma::uword col = 0; col < mat.n_cols; ++col) {
            view(row, col) = mat(row, col);
        }
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_core, module) {
    module.doc() = "Compiled probit regression backends.";

    module.def(
        "probit_mle",
        [](const py::array_t<double, py::array::c_style | py::array::forcecast>& X,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
           const int max_iter,
           const double tol) {
            const auto result = probit_zeroshot::probit_mle(array_to_mat(X), array_to_vec(y), max_iter, tol);
            py::dict out;
            out["coefficients"] = vec_to_array(result.coefficients);
            out["vcov"] = mat_to_array(result.vcov);
            out["se"] = vec_to_array(result.se);
            out["loglik"] = result.loglik;
            out["iterations"] = result.iterations;
            out["converged"] = result.converged;
            return out;
        },
        py::arg("X"),
        py::arg("y"),
        py::arg("max_iter") = 100,
        py::arg("tol") = 1e-8
    );

    module.def(
        "probit_gibbs",
        [](const py::array_t<double, py::array::c_style | py::array::forcecast>& X,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
           const int n_iter,
           const int burn_in,
           py::object beta0,
           py::object Sigma0,
           py::object seed) {
            const auto result = probit_zeroshot::probit_gibbs(
                array_to_mat(X),
                array_to_vec(y),
                n_iter,
                burn_in,
                maybe_vec(beta0),
                maybe_mat(Sigma0),
                maybe_seed(seed)
            );
            py::dict out;
            out["beta_draws"] = mat_to_array(result.beta_draws);
            out["posterior_mean"] = vec_to_array(result.posterior_mean);
            out["posterior_sd"] = vec_to_array(result.posterior_sd);
            return out;
        },
        py::arg("X"),
        py::arg("y"),
        py::arg("n_iter") = 3500,
        py::arg("burn_in") = 500,
        py::arg("beta0") = py::none(),
        py::arg("Sigma0") = py::none(),
        py::arg("seed") = py::none()
    );

    module.def(
        "probit_mh",
        [](const py::array_t<double, py::array::c_style | py::array::forcecast>& X,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
           const int n_iter,
           const int burn_in,
           const double scale,
           py::object beta0,
           py::object Sigma0,
           py::object init,
           py::object seed) {
            const auto result = probit_zeroshot::probit_mh(
                array_to_mat(X),
                array_to_vec(y),
                n_iter,
                burn_in,
                scale,
                maybe_vec(beta0),
                maybe_mat(Sigma0),
                maybe_vec(init),
                maybe_seed(seed)
            );
            py::dict out;
            out["beta_draws"] = mat_to_array(result.beta_draws);
            out["posterior_mean"] = vec_to_array(result.posterior_mean);
            out["posterior_sd"] = vec_to_array(result.posterior_sd);
            out["acceptance_rate"] = result.acceptance_rate;
            return out;
        },
        py::arg("X"),
        py::arg("y"),
        py::arg("n_iter") = 10000,
        py::arg("burn_in") = 2000,
        py::arg("scale") = 1.0,
        py::arg("beta0") = py::none(),
        py::arg("Sigma0") = py::none(),
        py::arg("init") = py::none(),
        py::arg("seed") = py::none()
    );
}
