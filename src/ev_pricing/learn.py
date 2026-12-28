"""The monitoring and learning agent. It has two questions: how do drivers react here, and do they still react like that?

The first is the calibration of a price for somebody who has no history: try a few well chosen prices, then play the odds
(a barycentric spanner and Thompson sampling, after Amballa, Gupta and Bhat, 2021). The second is an alarm that rings when the city has changed
(a cumulative sum), and then the reaction is learnt again from the newest days only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---- how do drivers react here?


def spanner(points: np.ndarray, stretch: float = 1.05) -> list[int]:
    """The few points from which all others can be mixed with weights between -1 and 1 (Awerbuch and Kleinberg, 2008)."""
    n, k = points.shape
    basis = np.eye(k)
    chosen = [0] * k
    volume = lambda b: abs(np.linalg.det(b))
    swap = lambda i, j: np.vstack([basis[:i], points[j], basis[i + 1 :]])
    for i in range(k):
        chosen[i] = int(np.argmax([volume(swap(i, j)) for j in range(n)]))
        basis = swap(i, chosen[i])
    better = True
    while better:
        better = False
        for i in range(k):
            sizes = [volume(swap(i, j)) for j in range(n)]
            j = int(np.argmax(sizes))
            if sizes[j] > stretch * volume(basis):
                chosen[i], basis, better = j, swap(i, j), True
    return chosen


@dataclass
class Seller:
    """Knows that the demand is a polynomial of the price, and nothing about its numbers. Learns them, one day at a time."""

    prices: np.ndarray
    cost: float
    degree: int = 2
    noise: float = 0.1
    wide: float = 3.0  # how unsure it is at the beginning
    precision: np.ndarray = field(init=False)
    weighted: np.ndarray = field(init=False)

    def __post_init__(self):
        self.x = np.vander((self.prices - self.prices.mean()) / np.ptp(self.prices), self.degree + 1, increasing=True)
        self.precision = np.eye(self.degree + 1) / self.wide**2
        self.weighted = self.precision @ np.r_[1.0, np.zeros(self.degree)]

    def see(self, i: int, demand: float) -> None:
        self.precision = self.precision + np.outer(self.x[i], self.x[i]) / self.noise**2
        self.weighted = self.weighted + self.x[i] * demand / self.noise**2

    def belief(self) -> tuple[np.ndarray, np.ndarray]:
        cover = np.linalg.inv(self.precision)
        return cover @ self.weighted, cover

    def best(self, numbers: np.ndarray) -> int:
        return int(np.argmax((self.prices - self.cost) * (self.x @ numbers)))


def sell(way: str, demand, prices: np.ndarray, cost: float, days: int, noise: float, rng: np.random.Generator, degree: int = 2) -> np.ndarray:
    """The money missed on each day, against somebody who knows the drivers. demand(price) is the truth.

    ways: 'spanner' (try the spanner first, then Thompson), 'thompson' (from the first day), 'greedy' (always what looks best),
    'curious' (what looks best, and one day in ten something else)."""
    seller = Seller(prices, cost, degree, noise)
    true = np.array([demand(p) for p in prices])
    gain = (prices - cost) * true
    first = spanner(seller.x) if way == "spanner" else []
    missed = np.zeros(days)
    for day in range(days):
        mean, cover = seller.belief()
        if day < 2 * len(first):
            i = first[day % len(first)]
        elif way == "greedy" or (way == "curious" and rng.random() > 0.1):
            i = seller.best(mean)
        elif way == "curious":
            i = int(rng.integers(len(prices)))
        else:
            i = seller.best(rng.multivariate_normal(mean, cover))
        seller.see(i, true[i] + noise * rng.normal())
        missed[day] = gain.max() - gain[i]
    return missed / gain.max()


# ---- do they still react like that?


@dataclass
class Alarm:
    """Page's cumulative sum (1954): small surprises in the same direction add up until the line is crossed."""

    slack: float = 0.5  # surprises smaller than this, in standard deviations, are forgiven
    line: float = 5.0
    up: float = 0.0
    down: float = 0.0

    def ring(self, surprise: float) -> bool:
        self.up = max(0.0, self.up + surprise - self.slack)
        self.down = max(0.0, self.down - surprise - self.slack)
        return max(self.up, self.down) > self.line


def reaction(price: np.ndarray, use: np.ndarray, usual: np.ndarray) -> tuple[float, float]:
    """How strongly do drivers react per yuan? A regression through the hours of one day, zones side by side, with its error.
    price and use have the shape (hours, zones); usual is what the demand agent expects at the usual price."""
    y = np.log(np.maximum(use, 0.05) / np.maximum(usual, 0.05))
    w = np.sqrt(usual / usual.mean())
    x, y = price - np.average(price, axis=1, weights=w)[:, None], y - np.average(y, axis=1, weights=w)[:, None]
    slope = (w * x * y).sum() / (w * x * x).sum()
    score = (w * x * (y - slope * x)).sum(0)  # zones are the unit: hours of one zone aren't independent
    return float(-slope), float(np.sqrt((score**2).sum()) / (w * x * x).sum())
