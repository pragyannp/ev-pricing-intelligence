"""The city as a graph: 247 zones, and a line wherever two of them share a border.

The brief asked who sits in the middle. The answers of the usual centralities are here, together with the question that comes before
them: do neighbours have anything to do with each other at all?"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from . import settings as s
from .data import City
from .response import neighbours


def network(city: City) -> nx.Graph:
    """Zones as points, borders as lines. The length of a line is the way between the two middles, in km."""
    g = nx.Graph()
    g.add_nodes_from(range(len(city.zones)))
    for i, j in zip(*np.nonzero(np.triu(city.links + city.links.T, 1)), strict=True):
        g.add_edge(int(i), int(j), km=float(city.km[i, j]), near=float(np.exp(-city.km[i, j] / 3)))
    return g


def centralities(city: City) -> pd.DataFrame:
    """Four ways of being in the middle: many neighbours, on many shortest ways, near to everybody, next to important ones."""
    g = network(city)
    rank = nx.pagerank(g, weight="near")
    table = pd.DataFrame({
        "zone": city.zones["zone"].to_numpy(),
        "degree": [d for _, d in sorted(g.degree)],
        "betweenness": [v for _, v in sorted(nx.betweenness_centrality(g, weight="km").items())],
        "closeness": [v for _, v in sorted(nx.closeness_centrality(g, distance="km").items())],
        "pagerank": [v for _, v in sorted(rank.items())],
    })  # fmt: skip
    return table


def key_zones(city: City, next_door: float) -> np.ndarray:
    """The centrality of Katz and Bonacich, with the measured weight: if a driver is sent away here, in how many zones is it felt?"""
    flows = neighbours(city)
    return np.linalg.solve(np.eye(len(flows)) - next_door * flows.T, np.ones(len(flows)))


def quarters(city: City, seed: int = s.SEED) -> np.ndarray:
    """The communities of Louvain: zones that hang together more than with the rest. Numbered from the largest to the smallest."""
    groups = sorted(nx.community.louvain_communities(network(city), weight="near", seed=seed), key=len, reverse=True)
    label = np.zeros(len(city.zones), dtype=int)
    for k, group in enumerate(groups):
        label[list(group)] = k
    return label


def moran(surprise: np.ndarray, weights: np.ndarray, draws: int = 199, seed: int = s.SEED) -> dict[str, float]:
    """Moran's I: when a zone has a busy hour, do its neighbours have one as well? The range comes from shuffled maps."""
    e = surprise - surprise.mean(0)
    e = e - e.mean(1, keepdims=True)  # what the whole city does together doesn't count
    down = (e**2).sum()
    index = lambda w: float((e * (e @ w.T)).sum() / down)
    rng = np.random.default_rng(seed)
    other = []
    for _ in range(draws):
        p = rng.permutation(e.shape[1])
        other.append(index(weights[np.ix_(p, p)]))
    low, high = np.quantile(other, [0.025, 0.975])
    return {"moran": index(weights), "shuffled low": float(low), "shuffled high": float(high)}
