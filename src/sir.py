from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np


def rates_to_transmissibility(beta: float, mu: float) -> float:
    """Continuous-time SIR rates -> bond transmissibility.

    If infection along an S-I edge occurs at exponential rate beta and recovery
    occurs at exponential rate mu, the probability that transmission happens
    before recovery is T = beta / (beta + mu).
    """
    if beta < 0 or mu < 0 or beta + mu <= 0:
        raise ValueError("Require beta >= 0, mu >= 0, beta + mu > 0")
    return beta / (beta + mu)


def network_r0_from_moments(T: float, mean_k: float, mean_k2: float) -> float:
    if mean_k <= 0:
        return 0.0
    return T * (mean_k2 - mean_k) / mean_k


def run_sir(
    g_remaining: nx.Graph,
    T: float,
    initial_infected_count: int,
    rng: np.random.Generator,
    total_population_n: Optional[int] = None,
    keep_history: bool = False,
) -> Dict[str, object]:
    """Discrete-generation SIR equivalent to bond-percolation transmissibility T.

    Each infectious node gets one chance to transmit to each susceptible neighbor
    with probability T, then recovers. Vaccinated nodes are absent from
    g_remaining. Fractions are reported relative to the *pre-vaccination* N when
    total_population_n is provided, which makes strategies/f values comparable.
    """
    if not 0.0 <= T <= 1.0:
        raise ValueError("T must lie in [0,1]")

    n_orig = int(total_population_n or g_remaining.number_of_nodes())
    nodes = list(g_remaining.nodes())
    if not nodes or initial_infected_count <= 0:
        return {
            "final_infected": 0,
            "final_fraction": 0.0,
            "peak_infected": 0,
            "peak_fraction": 0.0,
            "duration": 0,
            "history": [] if keep_history else None,
        }

    i0 = min(initial_infected_count, len(nodes))
    initial = set(rng.choice(np.asarray(nodes), size=i0, replace=False).tolist())
    susceptible = set(nodes) - initial
    infected = set(initial)
    recovered = set()

    peak = len(infected)
    duration = 0
    history: List[Tuple[int, int, int]] = []

    while infected:
        if keep_history:
            history.append((len(susceptible), len(infected), len(recovered)))
        peak = max(peak, len(infected))
        new_infected = set()

        # Susceptible nodes are removed immediately after their first successful
        # exposure within this generation, preventing duplicate infections.
        for u in infected:
            for v in g_remaining.neighbors(u):
                if v in susceptible and rng.random() < T:
                    susceptible.remove(v)
                    new_infected.add(v)

        recovered.update(infected)
        infected = new_infected
        duration += 1

    if keep_history:
        history.append((len(susceptible), 0, len(recovered)))

    final_infected = len(recovered)
    return {
        "final_infected": final_infected,
        "final_fraction": final_infected / n_orig if n_orig else 0.0,
        "peak_infected": peak,
        "peak_fraction": peak / n_orig if n_orig else 0.0,
        "duration": duration,
        "history": history if keep_history else None,
    }
