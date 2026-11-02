from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, Tuple

import networkx as nx
import numpy as np
import pandas as pd


def _expected_degree_for_kmin(gamma: float, k_min: int, k_max: int) -> float:
    ks = np.arange(k_min, k_max + 1, dtype=float)
    w = ks ** (-gamma)
    w /= w.sum()
    return float(np.sum(ks * w))


def _kmin_mixture_for_target(gamma: float, k_max: int, target_mean: float) -> tuple[int, int, float]:
    """Return adjacent lower cutoffs and a mixing weight matching target mean.

    A single integer k_min can make the realized mean jump substantially as gamma
    changes. Mixing two adjacent truncated power-law distributions keeps the same
    tail exponent while matching the desired mean much more closely.
    """
    candidates = list(range(1, max(2, min(k_max, int(target_mean * 3) + 12))))
    means = [_expected_degree_for_kmin(gamma, k, k_max) for k in candidates]

    if target_mean <= means[0]:
        return candidates[0], candidates[0], 0.0
    if target_mean >= means[-1]:
        return candidates[-1], candidates[-1], 0.0

    for i in range(len(candidates) - 1):
        m0, m1 = means[i], means[i + 1]
        if m0 <= target_mean <= m1:
            p_upper = (target_mean - m0) / (m1 - m0)
            return candidates[i], candidates[i + 1], float(p_upper)

    k = min(candidates, key=lambda x: abs(_expected_degree_for_kmin(gamma, x, k_max) - target_mean))
    return k, k, 0.0


def _sample_powerlaw_with_kmin(rng: np.random.Generator, size: int, gamma: float, k_min: int, k_max: int) -> np.ndarray:
    if size <= 0:
        return np.empty(0, dtype=int)
    ks = np.arange(k_min, k_max + 1)
    probs = ks.astype(float) ** (-gamma)
    probs /= probs.sum()
    return rng.choice(ks, size=size, replace=True, p=probs).astype(int)


def sample_truncated_powerlaw_degrees(
    n: int,
    gamma: float,
    target_mean_degree: float,
    seed: int,
    kmax_factor: float = 1.0,
) -> np.ndarray:
    """Sample a truncated power-law degree sequence P(k) ~ k^-gamma.

    To avoid confounding gamma with edge density, two adjacent lower cutoffs may
    be mixed so the expected mean degree closely matches target_mean_degree. A
    structural cutoff k_max ~ sqrt(N) limits pathological hub sizes.
    """
    rng = np.random.default_rng(seed)
    k_max = max(3, min(n - 1, int(kmax_factor * math.sqrt(n))))
    k0, k1, p_upper = _kmin_mixture_for_target(gamma, k_max, target_mean_degree)

    if k0 == k1:
        deg = _sample_powerlaw_with_kmin(rng, n, gamma, k0, k_max)
    else:
        upper_mask = rng.random(n) < p_upper
        deg = np.empty(n, dtype=int)
        deg[~upper_mask] = _sample_powerlaw_with_kmin(rng, int((~upper_mask).sum()), gamma, k0, k_max)
        deg[upper_mask] = _sample_powerlaw_with_kmin(rng, int(upper_mask.sum()), gamma, k1, k_max)

    deg = np.clip(deg, 0, n - 1)

    # Configuration model requires an even degree sum.
    if deg.sum() % 2 == 1:
        idx = int(rng.integers(0, n))
        if deg[idx] < k_max:
            deg[idx] += 1
        elif deg[idx] > 0:
            deg[idx] -= 1
    return deg


def generate_configuration_powerlaw(
    n: int,
    gamma: float,
    target_mean_degree: float,
    seed: int,
    kmax_factor: float = 1.0,
    attempts: int = 12,
) -> nx.Graph:
    """Generate a simple configuration-model graph with controlled heterogeneity.

    Parallel edges and self-loops from the multigraph are removed. Several
    deterministic re-samples are tried and the graph whose realized mean degree
    is closest to the target is returned.
    """
    best_g = None
    best_err = float("inf")

    for a in range(attempts):
        deg = sample_truncated_powerlaw_degrees(
            n=n,
            gamma=gamma,
            target_mean_degree=target_mean_degree * 1.015,
            seed=seed + a,
            kmax_factor=kmax_factor,
        )
        mg = nx.configuration_model(deg, seed=seed + 10_000 + a)
        g = nx.Graph(mg)
        g.remove_edges_from(nx.selfloop_edges(g))
        g.add_nodes_from(range(n))

        mean_k = 2.0 * g.number_of_edges() / n
        err = abs(mean_k - target_mean_degree)
        if err < best_err:
            best_g, best_err = g, err
        if err <= 0.25:
            break

    assert best_g is not None
    return nx.convert_node_labels_to_integers(best_g, first_label=0)


def _safe_degree_preserving_swaps(g: nx.Graph, nswap: int, seed: int) -> nx.Graph:
    if nswap <= 0:
        return g.copy()

    out = g.copy()
    # Large one-shot double_edge_swap calls can fail late in dense/localized
    # regions. Batching keeps the operation robust while preserving every degree.
    rng = np.random.default_rng(seed)
    remaining = int(nswap)
    batch = max(100, min(10_000, remaining))

    while remaining > 0:
        this_batch = min(batch, remaining)
        try:
            nx.double_edge_swap(
                out,
                nswap=this_batch,
                max_tries=max(1000, this_batch * 30),
                seed=int(rng.integers(0, 2**32 - 1)),
            )
            remaining -= this_batch
        except nx.NetworkXAlgorithmError:
            # If the requested batch is too aggressive, reduce it. If even tiny
            # batches fail, stop; the graph remains degree-preserving.
            if this_batch <= 10:
                break
            batch = max(10, this_batch // 2)
    return out


def generate_clustering_family(
    n: int,
    m: int,
    triangle_p: float,
    swap_multipliers: Iterable[float],
    level_names: Iterable[str],
    seed: int,
) -> Dict[str, nx.Graph]:
    """Create high/medium/low clustering graphs with the same degree sequence.

    The high-clustering graph is Holme-Kim. Lower-clustering copies are obtained
    only through degree-preserving double-edge swaps, so N, E, and every node's
    degree are identical across the family.
    """
    base = nx.powerlaw_cluster_graph(n=n, m=m, p=triangle_p, seed=seed)
    e = base.number_of_edges()

    family: Dict[str, nx.Graph] = {}
    for i, (name, mult) in enumerate(zip(level_names, swap_multipliers)):
        family[name] = _safe_degree_preserving_swaps(
            base,
            nswap=int(round(mult * e)),
            seed=seed + 1000 + i,
        )
    return family


def load_sociopatterns_static(path: Path) -> nx.Graph:
    """Load a SocioPatterns contact file and aggregate all temporal contacts.

    Expected format: whitespace-separated rows where columns 0,1,2 are
    timestamp, node_i, node_j. Extra columns (e.g. class labels) are ignored.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, comment="#")
    if df.shape[1] < 3:
        raise ValueError(f"SocioPatterns file {path} must contain at least 3 columns")

    g = nx.Graph()
    for i, j in df.iloc[:, [1, 2]].itertuples(index=False, name=None):
        if i == j:
            continue
        if g.has_edge(i, j):
            g[i][j]["contacts"] += 1
        else:
            g.add_edge(i, j, contacts=1)

    return nx.convert_node_labels_to_integers(g, first_label=0)


def load_snap_facebook(path: Path) -> nx.Graph:
    """Load SNAP facebook_combined.txt (two integer node IDs per line)."""
    g = nx.read_edgelist(path, nodetype=int, data=False, create_using=nx.Graph)
    g.remove_edges_from(nx.selfloop_edges(g))
    return nx.convert_node_labels_to_integers(g, first_label=0)


def load_real_networks(sociopatterns_path: Path, facebook_path: Path) -> Dict[str, nx.Graph]:
    nets: Dict[str, nx.Graph] = {}
    if sociopatterns_path.exists():
        nets["sociopatterns_highschool"] = load_sociopatterns_static(sociopatterns_path)
    if facebook_path.exists():
        nets["snap_ego_facebook"] = load_snap_facebook(facebook_path)
    if not nets:
        raise FileNotFoundError(
            "No real-network files found. Expected at least one of:\n"
            f"  {sociopatterns_path}\n  {facebook_path}"
        )
    return nets
