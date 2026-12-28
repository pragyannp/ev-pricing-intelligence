"""The rivals of the agent: prices that are fixed in advance and don't look out of the window.

The best timetable is found with linear programming. The city isn't linear, but close to any timetable it nearly is: the simulator says what
one yuan more would bring in each zone and hour, a linear programme takes a careful step in the best direction, and so on until nothing
can be gained any more. The promise to the drivers is a constraint of every step, and its dual says what the promise costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from . import settings as s
from .twin import Drivers, Twin


@dataclass
class Timetable:
    prices: torch.Tensor  # hours x zones, or days x hours x zones
    value: float  # margin minus the cost of waiting, yuan per day
    promise: np.ndarray  # for each zone: what one yuan more on the ordinary bill would be worth
    history: list[float]


def bounds(twin: Twin) -> tuple[torch.Tensor, torch.Tensor]:
    """The lowest and the highest price of every hour. (hours, zones)"""
    high = twin.highest()[:, None].expand(24, twin.n)
    return torch.full_like(high, s.LEAST_PRICE), high


def on_the_bill(twin: Twin, shape, promise: float = 1.0) -> torch.Tensor:
    """Move a timetable up or down until an ordinary day costs in every zone what it costs today (times the promise)."""
    low, high = bounds(twin)
    a, b = torch.full((twin.n,), -2.0), torch.full((twin.n,), 2.0)
    for _ in range(40):
        middle = (a + b) / 2
        fits = (twin.ordinary * torch.minimum(torch.maximum(shape + middle, low), high)).sum(0) <= promise * twin.bill
        a, b = torch.where(fits, middle, a), torch.where(fits, b, middle)
    return torch.minimum(torch.maximum(shape + a, low), high)


def flat(twin: Twin, promise: float = 1.0) -> torch.Tensor:
    """One price all day long."""
    return on_the_bill(twin, torch.zeros(24, twin.n), promise)


def follow_the_grid(twin: Twin, promise: float = 1.0) -> torch.Tensor:
    """The tariff of the grid plus the same fee at every hour (cost plus)."""
    return on_the_bill(twin, twin.tariff[:, None].expand(24, twin.n), promise)


def surge_rule(twin: Twin, days: list[int], promise: float = 1.0) -> torch.Tensor:
    """The rule of the brief: 30% dearer where more than 80% is usually taken, 25% cheaper where it is less than 30%."""
    load = ((twin.charging0 + twin.idle)[days] / twin.piles).mean(0)
    base = twin.usual_price.expand(24, twin.n)
    return on_the_bill(twin, base * (1 + 0.30 * (load > 0.8) - 0.25 * (load < 0.3)), promise)


def value(twin: Twin, prices: torch.Tensor, days: list[int], growth: float = 1.0, drivers: Drivers | None = None) -> torch.Tensor:
    run = twin.live(prices, days, growth, drivers)
    return (run["earned"] - run["queueing"]).sum() / len(days)


def best(
    twin: Twin, days: list[int], growth: float = 1.0, start: torch.Tensor | None = None, promise: float = 1.0, steps: int = 40, step: float = 0.16, every_day: bool = False
) -> Timetable:
    """The best fixed timetable for the given days. With every_day it may differ from day to day and knows each day
    in advance. Nobody can have that one, and so it is the ceiling for everybody else."""
    low, high = bounds(twin)
    prices = (flat(twin, promise) if start is None else start).clone()
    if every_day and prices.dim() == 2:
        prices = prices.expand(len(days), 24, twin.n).clone()
    low, high = low.expand_as(prices), high.expand_as(prices)
    repeats, n, hours = (len(days) if every_day else 1), twin.n, 24
    row = np.tile(np.arange(repeats * n).reshape(repeats, 1, n), (1, hours, 1)).ravel()
    basket = np.tile(twin.ordinary.double().numpy()[None], (repeats, 1, 1))
    scale = np.maximum(basket.sum(1, keepdims=True), 1e-9)
    left = csr_matrix(((basket / scale).ravel(), (row, np.arange(len(row)))), shape=(repeats * n, len(row)))
    right = np.tile(np.maximum(promise * twin.bill.double().numpy(), (twin.ordinary * low.reshape(-1, 24, n)[0]).sum(0).double().numpy()) / scale[0, 0], repeats)
    history, dual = [], np.zeros(repeats * n)
    now = float(value(twin, prices, days, growth))
    for _ in range(steps):
        p = prices.clone().requires_grad_(True)
        slope = torch.autograd.grad(value(twin, p, days, growth), p)[0].double().numpy().ravel()
        while step > 0.004:
            a = np.maximum((prices - step).numpy(), low.numpy()).ravel()
            b = np.minimum((prices + step).numpy(), high.numpy()).ravel()
            answer = linprog(-slope, A_ub=left, b_ub=right, bounds=np.c_[a, np.maximum(a, b)], method="highs")
            if answer.status != 0:
                raise RuntimeError(answer.message)
            new = torch.tensor(answer.x, dtype=torch.float32).reshape(prices.shape)
            then = float(value(twin, new, days, growth))
            if then > now + 1e-6 * abs(now):
                break
            step /= 2  # the city isn't linear that far away: a smaller step
        else:
            break
        prices, now, dual = new, then, -answer.ineqlin.marginals / scale[0, 0].repeat(repeats).reshape(n, repeats).T.ravel()
        history.append(now)
    return Timetable(prices, now, dual.reshape(repeats, n).mean(0) * (len(days) if every_day else 1), history)
