"""Where the agents go to school: which days they learn from, what they are told, and how they are marked.

Everything that is chosen (settings, width, how long to learn) is chosen on days 16 to 22. The exam week comes after that."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from . import settings as s
from .agent import Practice, Pricer, World, live_run
from .demand import AHEAD, Series, Trained, departures, train, truth
from .twin import Twin, summary

CHECK = [*s.STOP, *s.SET]  # the week before the exam week
GROWTH = (1.0, 1.5, 2.0)


@dataclass
class Class:
    """One school year: the days to learn from, the days to be marked on, and the forecasts for them."""

    world: World
    practice: Practice
    forecasts: torch.Tensor  # (days, 24, zones, 6): at the beginning of every hour, the load of this hour and the next five
    learn: list[int]
    marked: list[int]
    demand: dict[str, Trained]  # the demand agent, with and without the graph

    def demand_says(self, model: str, x: Series, hours: np.ndarray) -> np.ndarray:
        return self.demand[model].forecast(x, hours)

    def mark(self, net: Pricer, growth: float = 1.0, **kw) -> dict[str, torch.Tensor]:
        return live_run(net, self.world, self.marked, self.forecasts, growth, **kw)


def forecasts(model: Trained, x: Series) -> np.ndarray:
    """What the demand agent says at the beginning of every hour. On the first day, before it has seen anything, it says: as usual."""
    total, n = x.load.shape
    out = np.stack([np.concatenate([x.usual[k:], np.repeat(x.usual[-1:], k, 0)]) for k in range(AHEAD)], -1)
    hours = departures(range(total // 24), total)
    out[hours + 1] = np.clip(model.forecast(x, hours), 0, None)
    return out.reshape(-1, 24, n, AHEAD)


def how_good(model: Trained, x: Series, days: list[int]) -> np.ndarray:
    """The share of the surprises that the forecast sees coming, for each hour ahead."""
    hours = departures(days, len(x.load))
    y, ok = truth(x, hours)
    base = np.stack([x.usual[hours + k] for k in range(1, AHEAD + 1)], -1)
    f = model.forecast(x, hours)
    return np.array([1 - ((y - f)[..., k][ok[..., k]] ** 2).sum() / ((y - base)[..., k][ok[..., k]] ** 2).sum() for k in range(AHEAD)])


def enrol(twin: Twin, final: bool = False, growth: tuple[float, float] = (0.9, 2.0), **kw) -> Class:
    """For choosing: learn on days 0 to 15, marks on 16 to 22. Final: learn on 0 to 22, marks on the exam week."""
    learn = [*s.LEARN, *CHECK] if final else list(s.LEARN)
    marked = list(s.EXAM) if final else CHECK
    x = Series.of(twin.city, twin.needs.numpy(), learn)
    first = Series.of(twin.city, twin.needs.numpy(), list(s.LEARN))
    honest = train(first, s.LEARN, s.STOP, **kw)
    share = np.clip(how_good(honest, first, list(s.SET)), 0.05, 0.95)  # practice with mistakes as large as the real ones
    kw = kw | {"epochs": honest.epochs}
    model = train(x, learn, **kw) if final else honest
    both = {"graph network": model}
    if final:
        both["network without graph"] = train(x, learn, graph=False, **kw)
    says = torch.tensor(forecasts(model, x), dtype=torch.float32)
    practice = Practice(twin, torch.tensor(x.usual[24:72], dtype=torch.float32), torch.tensor(share, dtype=torch.float32), learn, growth)
    return Class(World(twin), practice, says, learn, marked, both)


def worth(run: dict[str, torch.Tensor]) -> float:
    """The mark: margin minus the cost of the queues, yuan per day."""
    return float((run["earned"] - run["queueing"]).sum() / len(run["earned"]))


def by_day(run: dict[str, torch.Tensor]) -> np.ndarray:
    return (run["earned"] - run["queueing"]).sum((1, 2)).numpy()


def report(school: Class, runs: dict[str, dict[str, torch.Tensor]], growth: float) -> pd.DataFrame:
    """One line for each way of pricing. runs must contain 'today'."""
    rows = []
    for name, run in runs.items():
        row = summary(school.world.twin, run, runs["today"])
        rows.append({"growth": growth, "prices": name, "worth": worth(run), "more than today": worth(run) - worth(runs["today"]), **row})
    return pd.DataFrame(rows)
