from __future__ import annotations

import argparse

import numpy as np

from .api import fit_gibbs, fit_mh, fit_mle
from .simulation import monte_carlo_study, simulate_probit_data


def _format_vector(label: str, values: np.ndarray) -> str:
    joined = ", ".join(f"{value:.4f}" for value in values)
    return f"{label}: [{joined}]"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run compiled probit estimators on simulated data.")
    parser.add_argument("--n", type=int, default=1000, help="Sample size for the single-dataset demo.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for the demo dataset.")
    parser.add_argument("--gibbs-iter", type=int, default=3500, help="Total Gibbs iterations.")
    parser.add_argument("--gibbs-burn", type=int, default=500, help="Gibbs burn-in iterations.")
    parser.add_argument("--mh-iter", type=int, default=10000, help="Total MH iterations.")
    parser.add_argument("--mh-burn", type=int, default=2000, help="MH burn-in iterations.")
    parser.add_argument(
        "--mh-scale",
        type=float,
        default=2.5,
        help="MH proposal scale. The demo default is tuned for the spec's DGP.",
    )
    parser.add_argument(
        "--study-replications",
        type=int,
        default=0,
        help="If positive, also run a Monte Carlo study for the chosen sample size.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = simulate_probit_data(args.n, seed=args.seed)

    mle = fit_mle(dataset.X, dataset.y)
    gibbs = fit_gibbs(dataset.X, dataset.y, n_iter=args.gibbs_iter, burn_in=args.gibbs_burn, seed=args.seed + 1)
    mh = fit_mh(
        dataset.X,
        dataset.y,
        n_iter=args.mh_iter,
        burn_in=args.mh_burn,
        scale=args.mh_scale,
        seed=args.seed + 2,
    )

    print(_format_vector("True beta", dataset.true_beta))
    print(_format_vector("MLE", mle.coefficients))
    print(_format_vector("Gibbs posterior mean", gibbs.posterior_mean))
    print(_format_vector("MH posterior mean", mh.posterior_mean))
    print(f"MLE converged: {mle.converged} in {mle.iterations} iterations")
    print(f"MH acceptance rate: {mh.acceptance_rate:.3f}")

    if args.study_replications > 0:
        study = monte_carlo_study(
            sample_sizes=(args.n,),
            replications=args.study_replications,
            gibbs_kwargs={"n_iter": args.gibbs_iter, "burn_in": args.gibbs_burn},
            mh_kwargs={"n_iter": args.mh_iter, "burn_in": args.mh_burn, "scale": args.mh_scale},
            seed=args.seed + 100,
        )
        print("\nMonte Carlo summary")
        for row in study:
            if row["sample_size"] != args.n:
                continue
            acceptance = row["mean_acceptance_rate"]
            acceptance_text = f", mean acceptance={acceptance:.3f}" if acceptance is not None else ""
            print(
                f"{row['method']:>5} {row['parameter']}: "
                f"bias={row['bias']:.4f}, rmse={row['rmse']:.4f}, "
                f"coverage={row['coverage']:.3f}, avg_time={row['avg_time_seconds']:.3f}s"
                f"{acceptance_text}"
            )


if __name__ == "__main__":
    main()
