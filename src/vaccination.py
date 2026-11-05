from __future__ import annotations

from typing import Dict, Iterable, Set

import networkx as nx
import numpy as np


def _target_count(g: nx.Graph, f: float) -> int:
    if not 0.0 <= f <= 1.0:
        raise ValueError("vaccination fraction f must lie in [0,1]")
    return min(g.number_of_nodes(), int(round(f * g.number_of_nodes())))


def vaccinate_random(g: nx.Graph, f: float, rng: np.random.Generator) -> Set[int]:
    n_v = _target_count(g, f)
    if n_v == 0:
        return set()
    nodes = np.asarray(list(g.nodes()))
    chosen = rng.choice(nodes, size=n_v, replace=False)
    return set(map(int, chosen))


def vaccinate_targeted(g: nx.Graph, f: float) -> Set[int]:
    """Static global degree targeting on the original graph (oracle benchmark)."""
    n_v = _target_count(g, f)
    ranked = sorted(g.degree(), key=lambda x: (-x[1], x[0]))
    return {u for u, _ in ranked[:n_v]}


def vaccinate_acquaintance(
    g: nx.Graph,
    f: float,
    rng: np.random.Generator,
    local_attempts_before_fallback: int = 100,
) -> Set[int]:
    """Cohen-style acquaintance immunization with guaranteed termination.

    Pick a random seed u and vaccinate a random *unvaccinated* neighbor. Near
    saturation, if repeated random seeds have no remaining candidate, vaccinate
    a random remaining node so exactly fN unique nodes are always selected.
    The fallback is only relevant at very high f.
    """
    n_v = _target_count(g, f)
    if n_v == 0:
        return set()

    nodes = list(g.nodes())
    vaccinated: Set[int] = set()

    while len(vaccinated) < n_v:
        selected = None
        for _ in range(local_attempts_before_fallback):
            u = nodes[int(rng.integers(0, len(nodes)))]
            candidates = [v for v in g.neighbors(u) if v not in vaccinated]
            if candidates:
                selected = candidates[int(rng.integers(0, len(candidates)))]
                break

        if selected is None:
            remaining = [u for u in nodes if u not in vaccinated]
            selected = remaining[int(rng.integers(0, len(remaining)))]

        vaccinated.add(selected)

    return vaccinated


def vaccinate_gallos_eai(
    g: nx.Graph,
    f: float,
    rng: np.random.Generator,
    local_attempts_before_global_fallback: int = 200,
) -> Set[int]:
    """Gallos-style enhanced acquaintance immunization, safe up to f -> 1.

    For a random seed u:
      1) Find unimmunized neighbors with k_v > k_u. If any exist, select one
         uniformly at random.
      2) REQUIRED HIGH-f FALLBACK: if such neighbors are exhausted, choose the
         highest-degree unimmunized neighbor of u.
      3) If u has no unimmunized neighbors, try another seed.

    To make non-termination impossible near saturation, after many failed seed
    attempts choose the highest-degree remaining node globally. This terminal
    guard is recorded conceptually as a saturation fallback, not the normal EAI
    rule, and affects only extreme states where no usable local nomination was
    found.
    """
    n_v = _target_count(g, f)
    if n_v == 0:
        return set()

    nodes = list(g.nodes())
    degree: Dict[int, int] = dict(g.degree())
    vaccinated: Set[int] = set()

    while len(vaccinated) < n_v:
        selected = None

        for _ in range(local_attempts_before_global_fallback):
            u = nodes[int(rng.integers(0, len(nodes)))]
            unvaccinated_neighbors = [v for v in g.neighbors(u) if v not in vaccinated]
            if not unvaccinated_neighbors:
                continue

            better = [v for v in unvaccinated_neighbors if degree[v] > degree[u]]
            if better:
                # Gallos-style local improvement: only local degree information.
                selected = better[int(rng.integers(0, len(better)))]
            else:
                # Explicit TA/user-requested safe fallback at high f.
                max_k = max(degree[v] for v in unvaccinated_neighbors)
                tied = [v for v in unvaccinated_neighbors if degree[v] == max_k]
                selected = tied[int(rng.integers(0, len(tied)))]
            break

        if selected is None:
            # Absolute termination guard: no local seed produced a candidate.
            remaining = [u for u in nodes if u not in vaccinated]
            max_k = max(degree[u] for u in remaining)
            tied = [u for u in remaining if degree[u] == max_k]
            selected = tied[int(rng.integers(0, len(tied)))]

        vaccinated.add(selected)

    return vaccinated


def select_vaccinated(
    g: nx.Graph,
    strategy: str,
    f: float,
    rng: np.random.Generator,
) -> Set[int]:
    strategy = strategy.lower()
    if strategy == "random":
        return vaccinate_random(g, f, rng)
    if strategy == "acquaintance":
        return vaccinate_acquaintance(g, f, rng)
    if strategy == "gallos":
        return vaccinate_gallos_eai(g, f, rng)
    if strategy == "targeted":
        return vaccinate_targeted(g, f)
    raise ValueError(f"Unknown strategy: {strategy}")
