from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import ExperimentConfig
from .metrics import (
    add_relative_advantage,
    estimate_fc,
    mark_major_outbreak,
    network_metrics,
    summarize_raw,
    vaccinated_degree_metrics,
)
from .networks import (
    generate_clustering_family,
    generate_configuration_powerlaw,
    load_real_networks,
)
from .sir import run_sir
from .utils import ensure_dirs, stable_seed
from .vaccination import select_vaccinated


def _residual_graph(g: nx.Graph, vaccinated: set[int]) -> nx.Graph:
    remain = [u for u in g.nodes() if u not in vaccinated]
    return g.subgraph(remain).copy()


def _run_condition_block(
    *,
    g: nx.Graph,
    experiment: str,
    network_name: str,
    network_id: int,
    strategy: str,
    f: float,
    T_values: Sequence[float],
    sir_runs: int,
    initial_infected: int,
    major_threshold: float,
    base_seed: int,
    gamma: Optional[float] = None,
    clustering_level: Optional[str] = None,
) -> tuple[list[dict], dict]:
    n_orig = g.number_of_nodes()
    vacc_seed = stable_seed(base_seed, experiment, network_name, network_id, gamma, clustering_level, strategy, f, "vacc")
    vacc_rng = np.random.default_rng(vacc_seed)
    vaccinated = select_vaccinated(g, strategy, f, vacc_rng)
    gres = _residual_graph(g, vaccinated)

    resid = network_metrics(gres, denominator_n=n_orig)
    vmet = vaccinated_degree_metrics(g, vaccinated)

    static_row = {
        "experiment": experiment,
        "network_name": network_name,
        "network_id": network_id,
        "gamma": gamma,
        "clustering_level": clustering_level,
        "strategy": strategy,
        "f": f,
        "n_original": n_orig,
        **{f"residual_{k}": v for k, v in resid.items()},
        **vmet,
    }

    rows: list[dict] = []
    for T in T_values:
        r0_residual = T * resid["branching_factor"]
        for run in range(sir_runs):
            sir_seed = stable_seed(
                base_seed, experiment, network_name, network_id, gamma,
                clustering_level, strategy, f, T, run, "sir"
            )
            rng = np.random.default_rng(sir_seed)
            sim = run_sir(
                gres,
                T=T,
                initial_infected_count=initial_infected,
                rng=rng,
                total_population_n=n_orig,
                keep_history=False,
            )
            rows.append({
                "experiment": experiment,
                "network_name": network_name,
                "network_id": network_id,
                "gamma": gamma,
                "clustering_level": clustering_level,
                "strategy": strategy,
                "f": f,
                "T": T,
                "sir_run": run,
                "final_infected": sim["final_infected"],
                "final_fraction": sim["final_fraction"],
                "peak_infected": sim["peak_infected"],
                "peak_fraction": sim["peak_fraction"],
                "duration": sim["duration"],
                "major_outbreak": mark_major_outbreak(float(sim["final_fraction"]), major_threshold),
                # Exact empirical residual moments requested for Phase II
                "mean_k_f": resid["mean_k"],
                "mean_k2_f": resid["mean_k2"],
                "tc_analytic": resid["tc_analytic"],
                "r0_residual": r0_residual,
                "giant_component_fraction": resid["giant_component_fraction"],
                "clustering_f": resid["clustering"],
                "heterogeneity_H_f": resid["heterogeneity_H"],
                "vaccinated_mean_degree": vmet["vaccinated_mean_degree"],
            })

    return rows, static_row


def _heterogeneity_worker(cfg: ExperimentConfig, gamma: float, network_id: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    seed = stable_seed(cfg.base_seed, "heterogeneity", gamma, network_id, "graph")
    g = generate_configuration_powerlaw(
        n=cfg.n_synthetic,
        gamma=gamma,
        target_mean_degree=cfg.target_mean_degree,
        seed=seed,
        kmax_factor=cfg.powerlaw_kmax_factor,
    )
    base = network_metrics(g, denominator_n=g.number_of_nodes())
    base_row = {
        "experiment": "heterogeneity",
        "network_name": "configuration_powerlaw",
        "network_id": network_id,
        "gamma": gamma,
        "clustering_level": None,
        **base,
    }

    raw_rows: list[dict] = []
    static_rows: list[dict] = []
    for strategy in cfg.strategies:
        for f in cfg.vaccination_fractions:
            r, s = _run_condition_block(
                g=g,
                experiment="heterogeneity",
                network_name="configuration_powerlaw",
                network_id=network_id,
                strategy=strategy,
                f=f,
                T_values=cfg.transmissibilities,
                sir_runs=cfg.sir_runs_per_condition,
                initial_infected=cfg.initial_infected,
                major_threshold=cfg.major_outbreak_fraction,
                base_seed=cfg.base_seed,
                gamma=gamma,
            )
            raw_rows.extend(r)
            static_rows.append(s)

    return pd.DataFrame(raw_rows), pd.DataFrame(static_rows), base_row


def _save_bundle(cfg: ExperimentConfig, prefix: str, raw: pd.DataFrame, static: pd.DataFrame, networks: pd.DataFrame) -> None:
    ensure_dirs(cfg.raw_dir, cfg.summary_dir)
    raw_path = cfg.raw_dir / f"{prefix}_raw.csv"
    static_path = cfg.summary_dir / f"{prefix}_static.csv"
    network_path = cfg.summary_dir / f"{prefix}_networks.csv"
    summary_path = cfg.summary_dir / f"{prefix}_summary.csv"
    fc_path = cfg.summary_dir / f"{prefix}_fc.csv"

    raw.to_csv(raw_path, index=False)
    static.to_csv(static_path, index=False)
    networks.to_csv(network_path, index=False)

    summary = summarize_raw(raw)
    summary = add_relative_advantage(summary)
    summary.to_csv(summary_path, index=False)
    estimate_fc(summary, p_major_cutoff=0.05).to_csv(fc_path, index=False)


def run_heterogeneity(cfg: ExperimentConfig) -> None:
    jobs = [(gamma, rep) for gamma in cfg.gammas for rep in range(cfg.network_reps)]
    results = Parallel(n_jobs=cfg.n_jobs, verbose=10)(
        delayed(_heterogeneity_worker)(cfg, gamma, rep) for gamma, rep in jobs
    )
    raw = pd.concat([x[0] for x in results], ignore_index=True)
    static = pd.concat([x[1] for x in results], ignore_index=True)
    networks = pd.DataFrame([x[2] for x in results])
    _save_bundle(cfg, "heterogeneity", raw, static, networks)


def _clustering_worker(cfg: ExperimentConfig, network_id: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed = stable_seed(cfg.base_seed, "clustering", network_id, "graph")
    family = generate_clustering_family(
        n=cfg.n_synthetic,
        m=cfg.holme_kim_m,
        triangle_p=cfg.holme_kim_triangle_p,
        swap_multipliers=cfg.clustering_swap_multipliers,
        level_names=cfg.clustering_levels,
        seed=seed,
    )

    raw_rows: list[dict] = []
    static_rows: list[dict] = []
    network_rows: list[dict] = []

    for level, g in family.items():
        base = network_metrics(g, denominator_n=g.number_of_nodes())
        network_rows.append({
            "experiment": "clustering",
            "network_name": "holme_kim_degree_preserved",
            "network_id": network_id,
            "gamma": None,
            "clustering_level": level,
            **base,
        })

        for strategy in cfg.strategies:
            for f in cfg.clustering_vaccination_fractions:
                r, s = _run_condition_block(
                    g=g,
                    experiment="clustering",
                    network_name="holme_kim_degree_preserved",
                    network_id=network_id,
                    strategy=strategy,
                    f=f,
                    T_values=cfg.clustering_transmissibilities,
                    sir_runs=cfg.sir_runs_per_condition,
                    initial_infected=cfg.initial_infected,
                    major_threshold=cfg.major_outbreak_fraction,
                    base_seed=cfg.base_seed,
                    clustering_level=level,
                )
                raw_rows.extend(r)
                static_rows.append(s)

    return pd.DataFrame(raw_rows), pd.DataFrame(static_rows), pd.DataFrame(network_rows)


def run_clustering(cfg: ExperimentConfig) -> None:
    results = Parallel(n_jobs=cfg.n_jobs, verbose=10)(
        delayed(_clustering_worker)(cfg, rep) for rep in range(cfg.network_reps)
    )
    raw = pd.concat([x[0] for x in results], ignore_index=True)
    static = pd.concat([x[1] for x in results], ignore_index=True)
    networks = pd.concat([x[2] for x in results], ignore_index=True)
    _save_bundle(cfg, "clustering", raw, static, networks)


def _real_worker(
    cfg: ExperimentConfig,
    name: str,
    g: nx.Graph,
    network_id: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    base = network_metrics(g, denominator_n=g.number_of_nodes())
    base_row = {
        "experiment": "real",
        "network_name": name,
        "network_id": network_id,
        "gamma": None,
        "clustering_level": None,
        **base,
    }

    raw_rows: list[dict] = []
    static_rows: list[dict] = []
    for strategy in cfg.strategies:
        for f in cfg.real_vaccination_fractions:
            r, s = _run_condition_block(
                g=g,
                experiment="real",
                network_name=name,
                network_id=network_id,
                strategy=strategy,
                f=f,
                T_values=cfg.real_transmissibilities,
                sir_runs=cfg.sir_runs_per_condition,
                initial_infected=cfg.initial_infected,
                major_threshold=cfg.major_outbreak_fraction,
                base_seed=cfg.base_seed,
            )
            raw_rows.extend(r)
            static_rows.append(s)

    return pd.DataFrame(raw_rows), pd.DataFrame(static_rows), base_row


def run_real(cfg: ExperimentConfig) -> None:
    nets = load_real_networks(cfg.sociopatterns_path, cfg.facebook_path)
    jobs = [(name, g, rep) for name, g in nets.items() for rep in range(cfg.network_reps)]
    results = Parallel(n_jobs=cfg.n_jobs, verbose=10)(
        delayed(_real_worker)(cfg, name, g, rep) for name, g, rep in jobs
    )
    raw = pd.concat([x[0] for x in results], ignore_index=True)
    static = pd.concat([x[1] for x in results], ignore_index=True)
    networks = pd.DataFrame([x[2] for x in results])
    _save_bundle(cfg, "real", raw, static, networks)


def run_all(cfg: ExperimentConfig) -> None:
    run_heterogeneity(cfg)
    run_clustering(cfg)
    run_real(cfg)
