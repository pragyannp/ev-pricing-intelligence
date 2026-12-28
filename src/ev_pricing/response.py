"""How do drivers react when the price changes? The timetables of the city answer it like an experiment.

About seventy zones change their price by the clock, and not all of them at the same hour. The others never do. So at every
switch there are zones whose price has just moved and zones at the very same minute whose price hasn't. The prices follow the tariff of
the grid, and not the crowd in front of the station, so it isn't the demand that moves them."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from . import settings as s
from .data import City


@dataclass
class Effect:
    name: str
    estimate: float
    error: float
    n: int = 0

    @property
    def low(self) -> float:
        return self.estimate - 1.96 * self.error

    @property
    def high(self) -> float:
        return self.estimate + 1.96 * self.error


def five_minutes(db: duckdb.DuckDBPyConnection) -> dict[str, np.ndarray]:
    """The clean five-minute tables, steps x zones."""
    rows = db.execute("SELECT charging, busy, price, unsure FROM clean ORDER BY step, zone").fetchnumpy()
    zones = db.execute("SELECT count(DISTINCT zone) FROM clean").fetchone()[0]
    return {k: np.asarray(v).reshape(-1, zones) for k, v in rows.items()}


def compare(y: np.ndarray, xs: list[np.ndarray], groups: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zones against other zones of the same kind at the same moment. Rows are moments, columns are zones.
    The errors allow for everything that one zone does over the whole month (clustered by zone)."""
    w = ok.astype(float)

    def within(m: np.ndarray) -> np.ndarray:
        out = m * w
        for g in np.unique(groups):
            c = groups == g
            out[:, c] -= w[:, c] * out[:, c].sum(1, keepdims=True) / np.maximum(w[:, c].sum(1, keepdims=True), 1)
        return out

    yy, xx = within(y), np.stack([within(x) for x in xs], -1)
    flat = xx.reshape(-1, xx.shape[-1])
    bread = np.linalg.pinv(flat.T @ flat)
    b = bread @ (flat.T @ yy.ravel())
    scores = np.einsum("tzk,tz->zk", xx, yy - xx @ b)
    return b, np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread))


class Switches:
    """All moments at which some price moves, and what the piles do before and after."""

    def __init__(self, tables: dict[str, np.ndarray], city: City, days: range = range(0, 23)):
        self.city = city
        self.unsure = tables["unsure"].astype(bool)
        self.price = tables["price"]
        self.step = np.zeros_like(self.price)
        self.step[1:] = np.diff(self.price, axis=0)
        self.step[np.abs(self.step) < 0.002] = 0
        self.level = {k: np.where(self.unsure, np.nan, tables[k]) for k in ("charging", "busy")}
        self.mean = {k: np.nanmean(v[: 23 * 288], axis=0) for k, v in self.level.items()}
        self.groups = city.zones["centre"].to_numpy(int)
        self.use = self.mean["charging"] > 1  # a zone with less than one car can't show a percentage
        moving = np.where((self.step != 0).any(1))[0]
        inside = (moving >= max(days[0] * 288, 37)) & (moving < min((days[-1] + 1) * 288, len(self.price)) - 37)
        self.at = moving[inside]

    def path(self, minutes: range, what: str = "charging", zones: np.ndarray | None = None, hours: list[int] | None = None, step: np.ndarray | None = None) -> pd.DataFrame:
        """The change since an hour before the switch, for one yuan more, as a share of what is usual in the zone."""
        at = self.at if hours is None else self.at[np.isin((self.at % 288) // 12, hours)]
        y = self.level[what] / self.mean[what]
        x = (self.step if step is None else step)[at]
        rows = []
        for m in minutes:
            change = y[at + m // 5] - y[at - 12]
            ok = np.isfinite(change) & self.use
            if zones is not None:
                ok &= zones | ~(self.step != 0).any(0)  # the chosen zones against those without a timetable
            b, e = compare(np.nan_to_num(change), [x], self.groups, ok)
            rows.append((m, b[0], e[0]))
        return pd.DataFrame(rows, columns=["minutes", "estimate", "error"])

    def placebo(self, minute: int = 55, draws: int = 200, seed: int = s.SEED) -> np.ndarray:
        """Give the timetables to zones that never had one, and look for a response that can't be there."""
        rng = np.random.default_rng(seed)
        has = np.where((self.step[self.at] != 0).any(0))[0]
        never = np.where(~(self.step != 0).any(0) & self.use)[0]
        y = (self.level["charging"] / self.mean["charging"])[:, never]
        change = y[self.at + minute // 5] - y[self.at - 12]
        ok, out = np.isfinite(change), []
        for _ in range(draws):
            x = np.zeros_like(change)
            pick = rng.permutation(len(never))[: min(len(has), len(never) // 2)]
            x[:, pick] = self.step[self.at][:, rng.permutation(has)[: len(pick)]]
            out.append(compare(np.nan_to_num(change), [x], self.groups[never], ok)[0][0])
        return np.array(out)

    def next_door(self, minute: int = 55, reach: float = 3.0) -> Effect:
        """Of ten piles that a price empties, how many fill up in the neighbouring zones? (a share, so 0 is nobody and 1 is everybody)"""
        flows = neighbours(self.city, reach)
        own = -self.step[self.at] * self.mean["charging"]  # piles that would come for one yuan less
        ahead = own @ flows.T / np.maximum(self.mean["charging"], 1)
        y = self.level["charging"] / self.mean["charging"]
        change = y[self.at + minute // 5] - y[self.at - 12]
        ok = np.isfinite(change) & self.use
        b, e = compare(np.nan_to_num(change), [-self.step[self.at], -np.clip(ahead, -2, 2)], self.groups, ok)
        return Effect("goes next door", b[1] / b[0], e[1] / abs(b[0]), len(self.at))


def neighbours(city: City, reach: float = 3.0) -> np.ndarray:
    """flows[i, j]: of the drivers who leave zone j for a neighbour, the share that goes to zone i. Near and large zones win."""
    pull = city.links * np.exp(-city.km / reach) * city.piles[:, None]
    return pull / np.maximum(pull.sum(0, keepdims=True), 1e-9)


def by_the_hour(charging: np.ndarray, price: np.ndarray, ok: np.ndarray, groups: np.ndarray, mean: np.ndarray, lags: range = range(-1, 4)) -> tuple[np.ndarray, np.ndarray]:
    """The same comparison with whole hours: today's change of the piles on the price changes of the next, this and the last hours.
    These few numbers are the fingerprint that the simulator has to reproduce."""
    y = np.diff(charging / mean, axis=0)
    x = np.diff(price, axis=0)
    good = ok[1:] & ok[:-1]
    start, stop = max(lags[-1], 0), len(y) + min(lags[0], 0)
    rows = np.arange(start, stop)
    return compare(y[rows], [x[rows - k] for k in lags], groups, good[rows])
