from __future__ import annotations

import argparse
from dataclasses import replace

from .config import DEFAULT_CONFIG
from .experiments import run_all, run_clustering, run_heterogeneity, run_real
from .plotting import make_all_outputs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SC452 immunization-on-networks experiments")
    p.add_argument(
        "command",
        choices=["heterogeneity", "clustering", "real", "all", "plot"],
        help="Experiment/output stage to run",
    )
    p.add_argument("--n-jobs", type=int, default=None, help="joblib workers; -1 uses all cores")
    p.add_argument(
        "--quick",
        action="store_true",
        help="Tiny smoke-test configuration (NOT for final reported results)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DEFAULT_CONFIG
    if args.n_jobs is not None:
        cfg = replace(cfg, n_jobs=args.n_jobs)
    if args.quick:
        cfg = replace(
            cfg,
            n_synthetic=500,
            network_reps=1,
            gammas=(2.3, 4.0),
            transmissibilities=(0.0, 0.4, 0.8),
            vaccination_fractions=(0.0, 0.2, 0.6, 0.9),
            sir_runs_per_condition=2,
            clustering_transmissibilities=(0.4,),
            clustering_vaccination_fractions=(0.0, 0.2, 0.6, 0.9),
            real_transmissibilities=(0.4,),
            real_vaccination_fractions=(0.0, 0.2, 0.6, 0.9),
        )

    if args.command == "heterogeneity":
        run_heterogeneity(cfg)
    elif args.command == "clustering":
        run_clustering(cfg)
    elif args.command == "real":
        run_real(cfg)
    elif args.command == "all":
        run_all(cfg)
    elif args.command == "plot":
        make_all_outputs(cfg)


if __name__ == "__main__":
    main()
