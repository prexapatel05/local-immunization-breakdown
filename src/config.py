from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class ExperimentConfig:
    # Reproducibility / parallelism
    base_seed: int = 452
    n_jobs: int = -1

    # Synthetic network size
    n_synthetic: int = 5000
    target_mean_degree: float = 8.0
    network_reps: int = 3

    # Experiment 1: heterogeneity
    gammas: Tuple[float, ...] = (2.1, 2.3, 2.6, 3.0, 3.5, 4.0, 4.5)
    powerlaw_kmax_factor: float = 1.0  # k_max ~= factor * sqrt(N)

    # SIR / percolation sweeps
    transmissibilities: Tuple[float, ...] = tuple(round(x / 20, 2) for x in range(21))  # 0..1 step .05
    vaccination_fractions: Tuple[float, ...] = tuple(round(x / 20, 2) for x in range(20))  # 0..0.95 step .05
    sir_runs_per_condition: int = 20
    initial_infected: int = 5
    major_outbreak_fraction: float = 0.10
    breakdown_advantage_threshold: float = 0.05

    # Experiment 2: clustering. Same degree sequence, altered via degree-preserving swaps.
    holme_kim_m: int = 4
    holme_kim_triangle_p: float = 0.85
    clustering_swap_multipliers: Tuple[float, ...] = (0.0, 2.0, 10.0)  # high, medium, low clustering
    clustering_levels: Tuple[str, ...] = ("high", "medium", "low")
    clustering_transmissibilities: Tuple[float, ...] = (0.20, 0.40, 0.60, 0.80)
    clustering_vaccination_fractions: Tuple[float, ...] = tuple(round(x / 20, 2) for x in range(20))

    # Real networks
    real_transmissibilities: Tuple[float, ...] = (0.20, 0.40, 0.60, 0.80)
    real_vaccination_fractions: Tuple[float, ...] = tuple(round(x / 20, 2) for x in range(20))
    sociopatterns_path: Path = Path("data/sociopatterns_highschool.txt")
    facebook_path: Path = Path("data/facebook_combined.txt")

    # Output
    raw_dir: Path = Path("results/raw")
    summary_dir: Path = Path("results/summary")
    figures_dir: Path = Path("figures")
    tables_dir: Path = Path("tables")

    strategies: Tuple[str, ...] = (
        "random",
        "acquaintance",
        "gallos",
        "targeted",
    )


DEFAULT_CONFIG = ExperimentConfig()
