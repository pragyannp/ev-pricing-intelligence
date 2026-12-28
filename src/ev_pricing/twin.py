"""The practice city: Shenzhen hour by hour, where prices can be tried without annoying anybody.

A driver who needs a charge looks at the price. Most stay. Of those who don't, some wait for the next price window, a few drive to
the next zone, and the rest don't charge here that day. Four numbers describe this, and they are chosen so that the invented city reacts to
the real timetables like the real one did."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from . import settings as s
from .data import City
from .response import by_the_hour, neighbours


@dataclass(frozen=True)
class Drivers:
    react: float = 0.75  # how fast the wish to charge now falls with the price, per yuan (the price weight of a logit)
    late: float = 0.10  # the share that reacts an hour later, because the car is already plugged in
    wait: float = 0.33  # of those put off by the price: the share that waits for a better hour
    back: float = 0.60  # they come back after two hours at the earliest, and then this share of them in each hour
    next_door: float = 0.07  # and the share that drives to a neighbouring zone


class State(NamedTuple):
    """What one hour leaves to the next."""

    fresh: torch.Tensor  # put off just now, they come back in two hours at the earliest
    ready: torch.Tensor  # waiting for longer, some of them come back every hour
    price: torch.Tensor  # the price of the last hour


def erlang_wait(piles: np.ndarray, load: np.ndarray, gives_up: float = 1.0) -> np.ndarray:
    """Erlang's formula of 1917: how long a driver waits at a station with so many piles, in lengths of a visit. Who has to wait at all, waits
    for an exponential time, and drives away when it takes longer than a visit (gives_up)."""
    piles = np.maximum(np.round(piles).astype(int), 1)
    load = np.clip(load, 1e-6, 0.999)
    offered = piles * load
    blocked = np.ones_like(offered)
    for k in range(1, piles.max() + 1):
        blocked = np.where(k <= piles, offered * blocked / (k + offered * blocked), blocked)
    waits = blocked / (1 - load * (1 - blocked))  # the share that has to wait
    long = 1 / (piles * (1 - load))
    return waits * long * -np.expm1(-gives_up / long)


class Twin:
    """Everything about the city that doesn't depend on the price."""

    LEVELS = 201  # the table of waiting times has a row for every half per cent

    def __init__(self, city: City, drivers: Drivers | None = None, station: np.ndarray | None = None):
        self.city, self.drivers = city, drivers or Drivers()
        t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
        days, n = city.days, len(city.zones)
        self.n = n
        charging, busy = filled(city)
        self.price0 = t(city.price.reshape(days, 24, n))  # what was really asked
        self.charging0 = t(charging.reshape(days, 24, n))  # and what really happened
        self.idle = t(np.maximum(busy - charging, 0).reshape(days, 24, n))
        self.piles, self.kw = t(city.piles), t(city.kw)
        self.tariff = t(s.TARIFF)
        self.usual_price = t(city.price.reshape(days, 24, n)[: s.SET[-1] + 1].mean((0, 1)))
        self.flows = t(neighbours(city))
        size = station_size(city) if station is None else station
        grid = np.linspace(0, 1, self.LEVELS)
        self.wait_table = t(np.stack([erlang_wait(size, np.full(n, u)) for u in grid]))
        # an ordinary day: how much is charged at which hour, from the days on which the models learn
        self.ordinary = self.charging0[list(s.LEARN)].mean(0) * self.kw
        self.bill = (self.ordinary * self.price0[list(s.LEARN) + list(s.STOP) + list(s.SET)].mean(0)).sum(0)  # and what it costs today
        self.needs = self.take_prices_out()

    # ---- the drivers

    def start(self, *shape: int) -> State:
        """Nobody is waiting yet, and the last price was the usual one."""
        zero = torch.zeros(*shape, self.n)
        return State(zero, zero, self.usual_price.expand(*shape, self.n))

    def step(self, need: torch.Tensor, state: State, price: torch.Tensor, idle: torch.Tensor, d: Drivers | None = None):
        """One hour. Everything has the shape (..., zones). Gives back who charges, how full it is, and who is on the way back."""
        d = d or self.drivers
        want = (need + d.back * state.ready).clamp(min=0)
        felt = (1 - d.late) * price + d.late * state.price
        stay = torch.exp(-d.react * (felt - self.usual_price))
        put_off = want * (1 - stay)  # negative when a low price brings people forward
        charging = (want * stay + d.next_door * put_off @ self.flows.T).clamp(min=0)
        room = (self.piles - idle).clamp(min=0)
        sent_away = (charging - room).clamp(min=0)
        charging = charging - sent_away
        ready = (1 - d.back) * state.ready + state.fresh
        return charging, ((charging + idle) / self.piles).clamp(max=1), State(d.wait * put_off + sent_away, ready, price)

    def take_prices_out(self, drivers: Drivers | None = None) -> torch.Tensor:
        """How many would have come at the zone's usual price? What happened, with the effect of the real timetable taken out."""
        d = drivers or self.drivers
        state, needs = self.start(), torch.zeros_like(self.charging0)
        for day in range(len(self.charging0)):
            for hour in range(24):
                seen, price = self.charging0[day, hour], self.price0[day, hour]
                stay = torch.exp(-d.react * ((1 - d.late) * price + d.late * state.price - self.usual_price))
                want = seen / stay
                for _ in range(4):
                    want = ((seen - d.next_door * (want * (1 - stay)) @ self.flows.T) / stay).clamp(min=0)
                needs[day, hour] = want - d.back * state.ready
                state = State(d.wait * want * (1 - stay), (1 - d.back) * state.ready + state.fresh, price)
        return needs

    # ---- the money

    def waits(self, load: torch.Tensor) -> torch.Tensor:
        """The usual wait at this load, in hours (a visit needs about an hour of charging)."""
        at = load.clamp(0, 1) * (self.LEVELS - 1)
        low, zone = at.detach().floor().long().clamp(max=self.LEVELS - 2), torch.arange(self.n)
        a, b = self.wait_table[low, zone], self.wait_table[low + 1, zone]
        return a + (b - a) * (at - low)

    def earned(self, charging: torch.Tensor, price: torch.Tensor, hour: int) -> torch.Tensor:
        return charging * self.kw * (price - self.tariff[hour])

    def queueing(self, charging: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        return charging * self.waits(load) * s.HOUR_OF_WAITING

    def highest(self) -> torch.Tensor:
        """The law allows the tariff plus the fee, and the agent stays within prices that the city has seen. (hours,)"""
        return (self.tariff + s.MOST_FEE).clamp(max=s.MOST_PRICE)

    def live(self, prices: torch.Tensor, days: list[int], growth: float = 1.0, drivers: Drivers | None = None, truth: Drivers | None = None) -> dict[str, torch.Tensor]:
        """Several days in a row under given prices, (days, hours, zones) or (hours, zones) for the same timetable every day."""
        needs = self.needs if truth is None else self.take_prices_out(truth)
        d = truth or drivers or self.drivers
        state, out = self.start(), {k: [] for k in ("charging", "load", "earned", "queueing")}
        for i, day in enumerate(days):
            for hour in range(24):
                p = prices[hour] if prices.dim() == 2 else prices[i, hour]
                idle = torch.minimum(self.idle[day, hour] * growth, self.piles)
                c, load, state = self.step(needs[day, hour] * growth, state, p, idle, d)
                for k, v in (("charging", c), ("load", load), ("earned", self.earned(c, p, hour)), ("queueing", self.queueing(c, load))):
                    out[k].append(v)
        return {k: torch.stack(v).reshape(len(days), 24, self.n) for k, v in out.items()} | {"prices": prices.expand(len(days), 24, self.n)}

    def today(self, days: list[int]) -> torch.Tensor:
        return self.price0[days]


def filled(city: City) -> tuple[np.ndarray, np.ndarray]:
    """Where a counter was stuck or silent, the usual value of that zone at that hour of the day."""
    out = []
    for x in (city.charging, city.busy):
        x = np.where(city.unsure, np.nan, x).reshape(-1, 24, len(city.zones))
        with np.errstate(all="ignore"):
            usual = np.nanmean(x[: s.SET[-1] + 1], axis=0)
        usual = np.where(np.isnan(usual), np.nanmean(np.where(city.unsure, np.nan, city.charging), axis=0), usual)
        out.append(np.where(np.isnan(x), np.nan_to_num(usual), x).reshape(-1, len(city.zones)))
    return out[0], np.maximum(out[0], out[1])


def station_size(city: City) -> np.ndarray:
    """How many piles does a driver find at one place? From the list of single stations, each given to the nearest zone."""
    stations = pd.read_csv(s.RAW / "stations.csv")
    x = np.cos(np.radians(22.6)) * (stations["longitude"].to_numpy()[:, None] - city.zones["lon"].to_numpy())
    y = stations["latitude"].to_numpy()[:, None] - city.zones["lat"].to_numpy()
    zone = np.argmin(x**2 + y**2, axis=1)
    piles, count = np.bincount(zone, stations["count"], len(city.zones)), np.bincount(zone, minlength=len(city.zones))
    size = np.where(count > 0, piles / np.maximum(count, 1), stations["count"].median())
    return np.clip(np.minimum(size, city.piles), 1, 60)


def summary(twin: Twin, run: dict[str, torch.Tensor], today: dict[str, torch.Tensor] | None = None) -> dict[str, float]:
    """What a day looks like, in the words of the business. Money in yuan per day."""
    days = len(run["earned"])
    kwh = run["charging"] * twin.kw
    paid = (kwh * run["prices"]).sum() / days
    out = {
        "margin": float(run["earned"].sum() / days),
        "revenue": float(paid),
        "energy": float(kwh.sum() / days),
        "paid per kWh": float(paid / (kwh.sum() / days)),
        "cost per kWh": float((kwh * twin.tariff[:, None]).sum() / kwh.sum()),
        "crowded hours": float((run["load"] > s.CROWDED).sum() / days),
        "waiting": float(run["queueing"].sum() / days),
        "ordinary bill": float((twin.ordinary * run["prices"].mean(0)).sum() / twin.bill.sum()),
    }
    if today is not None:  # the rule of a half: old and new use, times the change of the price, divided by two
        old = today["charging"] * twin.kw
        out["drivers gain"] = float((0.5 * (old + kwh) * (today["prices"] - run["prices"])).sum() / days)
        out["margin gain"] = out["margin"] / float(today["earned"].sum() / days) - 1
        out["welfare gain"] = out["drivers gain"] + out["margin"] - float(today["earned"].sum() / days) - out["waiting"] + float(today["queueing"].sum() / days)
    return out


# ---- calibration: the invented city has to leave the same fingerprint as the real one


def fingerprint(city: City, days: int = 23) -> tuple[np.ndarray, np.ndarray]:
    """The answer of the real drivers to real switches, hour by hour (see response.by_the_hour)."""
    t = days * 24
    mean = np.nanmean(np.where(city.unsure[:t], np.nan, city.charging[:t]), axis=0)
    ok = ~city.unsure[:t] & (mean > 1)
    return by_the_hour(np.where(city.unsure[:t], 0, city.charging[:t]), city.price[:t], ok, city.zones["centre"].to_numpy(int), np.maximum(mean, 1e-6))


class Imitation:
    """Zones that never had a timetable lend their days to those that have one. Then the drivers of the model react to the real prices,
    and the same comparison is made as with the real city."""

    def __init__(self, city: City, days: int = 23, copies: int = 4, seed: int = s.SEED):
        t = days * 24
        rng = np.random.default_rng(seed)
        self.price, self.centre = city.price[:t], city.zones["centre"].to_numpy(int)
        level = np.where(city.unsure[:t], np.nan, city.charging[:t])
        mean = np.nanmean(level, axis=0)
        has = self.price.std(0) > 1e-3
        self.ok = ~city.unsure[:t] & (mean > 1)
        self.needs = []
        for _ in range(copies):
            need = level / np.maximum(mean, 1e-6)
            for g in np.unique(self.centre):
                calm = np.where(~has & (self.centre == g) & (mean > 1))[0]
                for i in np.where(has & (self.centre == g))[0]:
                    need[:, i] = need[:, rng.choice(calm)]
            self.needs.append(np.nan_to_num(need, nan=1.0))

    def fingerprint(self, d: Drivers) -> np.ndarray:
        need = np.stack(self.needs)  # copies x hours x zones
        away = self.price - self.price.mean(0)
        felt = (1 - d.late) * away + d.late * np.vstack([away[:1], away[:-1]])
        stay = np.exp(-d.react * felt)
        fresh, ready, seen = np.zeros(need[:, 0].shape), np.zeros(need[:, 0].shape), np.zeros_like(need)
        for h in range(need.shape[1]):
            want = np.maximum(need[:, h] + d.back * ready, 0)
            seen[:, h] = want * stay[h]
            fresh, ready = d.wait * want * (1 - stay[h]), (1 - d.back) * ready + fresh
        one = np.ones(need.shape[-1])
        return np.mean([by_the_hour(x, self.price, self.ok, self.centre, one)[0] for x in seen], axis=0)


def calibrate(city: City, target: np.ndarray, error: np.ndarray, start: Drivers | None = None, copies: int = 4) -> Drivers:
    """The four numbers for which model and city leave the same fingerprint (indirect inference)."""
    start, world = start or Drivers(), Imitation(city, copies=copies)
    curve, line = lambda x: float(1 / (1 + np.exp(-x))), lambda p: float(np.log(p / (1 - p)))
    read = lambda x: replace(start, react=float(np.exp(x[0])), late=curve(x[1]), wait=curve(x[2]), back=curve(x[3]))
    distance = lambda x: float((((world.fingerprint(read(x)) - target) / error)[1:] ** 2).sum())  # the hour before isn't modelled
    x0 = np.array([np.log(start.react), line(start.late), line(start.wait), line(start.back)])
    best = minimize(distance, x0, method="Nelder-Mead", options={"xatol": 0.02, "fatol": 0.02, "maxiter": 90, "initial_simplex": np.vstack([x0, x0 + 0.5 * np.eye(4)])})
    return read(best.x)


def other_drivers(city: City, d: Drivers, error: np.ndarray, draws: int = 40, next_door_error: float = 0.05, seed: int = s.SEED) -> list[Drivers]:
    """The measurement has an error, and so have the four numbers. These drivers would all fit to what was measured (delta method)."""
    world, rng = Imitation(city), np.random.default_rng(seed)
    curve, line = lambda x: float(1 / (1 + np.exp(-x))), lambda p: float(np.log(p / (1 - p)))
    read = lambda x: replace(d, react=float(np.exp(x[0])), late=curve(x[1]), wait=curve(x[2]), back=curve(x[3]))
    x0 = np.array([np.log(d.react), line(d.late), line(d.wait), line(min(d.back, 0.95))])
    slope = np.stack([(world.fingerprint(read(x0 + h)) - world.fingerprint(read(x0 - h)))[1:] / 0.4 for h in 0.2 * np.eye(4)], 1)
    inside = slope.T @ (slope / error[1:, None] ** 2) + np.eye(4) / 1.5**2  # a wide prior, where the measurement says nothing
    out = []
    for x in rng.multivariate_normal(x0, np.linalg.inv(inside), draws):
        out.append(replace(read(x), next_door=float(np.clip(d.next_door + next_door_error * rng.normal(), 0, 0.3))))
    return out


def table(drivers: Drivers) -> dict[str, float]:
    return {k: round(v, 4) for k, v in asdict(drivers).items()}
