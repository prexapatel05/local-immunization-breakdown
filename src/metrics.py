from __future__ import annotations

from typing import Dict, Iterable, Optional, Set

import networkx as nx
import numpy as np
import pandas as pd


def degree_moments(g: nx.Graph) -> Dict[str, float]:
    if g.number_of_nodes() == 0:
        return {"mean_k": 0.0, "mean_k2": 0.0, "degree_var": 0.0, "heterogeneity_H": 0.0}
    deg = np.fromiter((d for _, d in g.degree()), dtype=float)
    mean_k = float(deg.mean())
    mean_k2 = float(np.mean(deg ** 2))
    degree_var = float(np.var(deg))
    H = float(mean_k2 / (mean_k ** 2)) if mean_k > 0 else 0.0
    return {"mean_k": mean_k, "mean_k2": mean_k2, "degree_var": degree_var, "heterogeneity_H": H}


def residual_threshold_from_moments(mean_k: float, mean_k2: float) -> float:
    """T_c = <k> / (<k^2> - <k>) for a locally tree-like residual network."""
    denom = mean_k2 - mean_k
    if mean_k <= 0 or denom <= 0:
        return float("inf")
    return float(mean_k / denom)


def giant_component_fraction(g: nx.Graph, denominator_n: Optional[int] = None) -> float:
    denom = int(denominator_n or g.number_of_nodes())
    if denom == 0 or g.number_of_nodes() == 0:
        return 0.0
    largest = max((len(c) for c in nx.connected_components(g)), default=0)
    return largest / denom


def network_metrics(g: nx.Graph, denominator_n: Optional[int] = None) -> Dict[str, float]:
    m = degree_moments(g)
    tc = residual_threshold_from_moments(m["mean_k"], m["mean_k2"])
    try:
        assort = float(nx.degree_assortativity_coefficient(g)) if g.number_of_edges() else float("nan")
    except Exception:
        assort = float("nan")

    return {
        "n": g.number_of_nodes(),
        "m": g.number_of_edges(),
        **m,
        "max_k": max((d for _, d in g.degree()), default=0),
        "clustering": float(nx.average_clustering(g)) if g.number_of_nodes() else 0.0,
        "assortativity": assort,
        "giant_component_fraction": giant_component_fraction(g, denominator_n),
        "tc_analytic": tc,
        "branching_factor": (m["mean_k2"] - m["mean_k"]) / m["mean_k"] if m["mean_k"] > 0 else 0.0,
    }


def vaccinated_degree_metrics(g_original: nx.Graph, vaccinated: Set[int]) -> Dict[str, float]:
    if not vaccinated:
        return {
            "vaccinated_count": 0,
            "vaccinated_mean_degree": 0.0,
            "vaccinated_median_degree": 0.0,
            "vaccinated_max_degree": 0.0,
        }
    deg = np.asarray([g_original.degree(u) for u in vaccinated], dtype=float)
    return {
        "vaccinated_count": len(vaccinated),
        "vaccinated_mean_degree": float(deg.mean()),
        "vaccinated_median_degree": float(np.median(deg)),
        "vaccinated_max_degree": float(deg.max()),
    }


def mark_major_outbreak(final_fraction: float, threshold: float) -> int:
    return int(final_fraction >= threshold)


def summarize_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate SIR repetitions while retaining all design factors."""
    group_cols = [
        c for c in [
            "experiment", "network_name", "network_id", "gamma", "clustering_level",
            "strategy", "f", "T",
        ] if c in raw.columns
    ]
    out = (
        raw.groupby(group_cols, dropna=False)
        .agg(
            mean_final_fraction=("final_fraction", "mean"),
            std_final_fraction=("final_fraction", "std"),
            mean_peak_fraction=("peak_fraction", "mean"),
            mean_duration=("duration", "mean"),
            p_major=("major_outbreak", "mean"),
            n_runs=("major_outbreak", "size"),
            tc_analytic=("tc_analytic", "first"),
            r0_residual=("r0_residual", "first"),
            giant_component_fraction=("giant_component_fraction", "first"),
            mean_k_f=("mean_k_f", "first"),
            mean_k2_f=("mean_k2_f", "first"),
            vaccinated_mean_degree=("vaccinated_mean_degree", "first"),
        )
        .reset_index()
    )
    return out


def add_relative_advantage(summary: pd.DataFrame, eps: float = 1e-12) -> pd.DataFrame:
    """A_s = (R_random - R_s) / R_random on matched conditions."""
    df = summary.copy()
    keys = [c for c in ["experiment", "network_name", "network_id", "gamma", "clustering_level", "f", "T"] if c in df.columns]
    random_df = df[df["strategy"] == "random"][keys + ["mean_final_fraction"]].rename(
        columns={"mean_final_fraction": "random_final_fraction"}
    )
    df = df.merge(random_df, on=keys, how="left")
    denom = df["random_final_fraction"].clip(lower=eps)
    df["relative_advantage"] = (df["random_final_fraction"] - df["mean_final_fraction"]) / denom
    # If random itself has essentially zero outbreak, define advantage as 0: there
    # is no meaningful room for improvement and ratios would be unstable.
    df.loc[df["random_final_fraction"] < 1e-6, "relative_advantage"] = 0.0
    return df


def estimate_fc(summary: pd.DataFrame, p_major_cutoff: float = 0.05) -> pd.DataFrame:
    """Smallest sampled f for which P_major <= cutoff, by matched T/network/strategy."""
    keys = [c for c in ["experiment", "network_name", "network_id", "gamma", "clustering_level", "strategy", "T"] if c in summary.columns]
    rows = []
    for vals, grp in summary.groupby(keys, dropna=False):
        if not isinstance(vals, tuple):
            vals = (vals,)
        g = grp.sort_values("f")
        eligible = g[g["p_major"] <= p_major_cutoff]
        fc = float(eligible["f"].iloc[0]) if not eligible.empty else float("nan")
        row = dict(zip(keys, vals))
        row["f_c"] = fc
        rows.append(row)
    return pd.DataFrame(rows)
