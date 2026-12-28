"""The plan of an A/B test. It hasn't been run: these prices have only ever been asked in the practice city.

Drivers of one zone all see the same price, so the coin is tossed for zones and days, not for people: every zone switches between today's
prices and the agent's, day by day (a switchback). The practice city says how many weeks it takes until the effect stands out from the noise."""

from __future__ import annotations

from math import ceil

import numpy as np
import torch
from scipy.stats import norm

from .twin import Twin


def coin(days: int, zones: int, rng: np.random.Generator) -> np.ndarray:
    """In each pair of days, one of each kind, for every zone (days x zones)."""
    first = rng.random((ceil(days / 2), zones)) < 0.5
    return np.stack([first, ~first], 1).reshape(-1, zones)[:days]


def read_out(value: np.ndarray, agent: np.ndarray) -> tuple[float, float]:
    """The effect for one zone and day, with zone and day means taken out, and its error with zones as the unit."""
    clear = lambda x: x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()
    x, y = clear(agent.astype(float)), clear(value)
    effect = (x * y).sum() / (x**2).sum()
    score = (x * (y - effect * x)).sum(0)
    n = value.shape[1]
    return float(effect), float(np.sqrt((score**2).sum() * n / (n - 1)) / (x**2).sum())


def worth(run: dict) -> np.ndarray:
    """What a zone is worth on a day: margin minus waiting (days x zones)."""
    return (run["earned"] - run["queueing"]).sum(1).numpy()


def rehearse(twin: Twin, today: torch.Tensor, agent: torch.Tensor, days: list[int], growth: float = 1.0, times: int = 40, seed: int = 0, clean_hours: int = 3) -> dict[str, float]:
    """Play the test in the practice city. The first hours of a day don't count, because the drivers put off last night still belong to yesterday."""
    rng = np.random.default_rng(seed)
    scale = (twin.ordinary.sum(0) / twin.ordinary.sum(0).mean()).numpy()
    count = lambda run: (run["earned"] - run["queueing"])[:, clean_hours:].sum(1).numpy()
    truth = float((count(twin.live(agent, days, growth)) - count(twin.live(today, days, growth))).mean())
    found = []
    for _ in range(times):
        toss = coin(len(days), twin.n, rng)
        mixed = torch.where(torch.tensor(toss)[:, None, :], agent, today)
        found.append(read_out(count(twin.live(mixed, days, growth)), toss))
    effect, error = np.array(found).T
    inside = np.abs(effect - truth) < 1.96 * error
    return {
        "truth": truth,
        "mean effect": float(effect.mean()),
        "error": float(error.mean()),
        "range holds": float(inside.mean()),
        "seen": float((effect / error > 1.96).mean()),
        "largest zone": float(scale.max()),
    }


def days_needed(effect: float, error: float, days: int, power: float = 0.8, level: float = 0.05) -> int:
    """How many days until an effect of this size is found in 80 of 100 tests? The error shrinks with the square root of the days."""
    need = (norm.ppf(1 - level / 2) + norm.ppf(power)) * error / abs(effect)
    return max(2, 2 * ceil(days * need**2 / 2))
