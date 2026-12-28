"""Watching: is the city still the one that the prices were made for?

Every evening the learning agent measures how strongly drivers reacted that day. As long as this moves within its usual noise, nothing happens.
When the alarm rings, it measures again from the days since the change, tells the pricing agent, and the prices follow the next morning
without a new training."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch

from .agent import Orders, drive
from .learn import Alarm, reaction
from .school import Class
from .twin import Drivers

WORTH_HEARING = 0.3  # a reaction that is stronger or weaker by less than this isn't worth a night's sleep: the prices would hardly change


@dataclass
class Normal:
    """What a calm day looks like: the reaction that the measurement shows, and how much it jumps from day to day."""

    level: float
    noise: float

    def bell(self) -> Alarm:
        """Page's rule for the slack: half of the change that is worth hearing. The reaction drifts a little over a month, and with
        the usual slack of half a noise such a drift adds up to a false alarm."""
        return Alarm(slack=max(0.5, 0.5 * WORTH_HEARING * self.level / self.noise))


def evening(run: dict, says: torch.Tensor, twin, growth: float = 1.0) -> float:
    """The reaction of one day: what came at each price, against what the demand agent had expected at the usual price."""
    price = (run["prices"][0] - twin.usual_price).numpy()
    use = (run["charging"][0] / twin.piles).numpy()
    usual = says[..., 0].numpy() * growth
    pick = twin.piles.numpy() >= 20
    return reaction(price[:, pick], use[:, pick], np.maximum(usual[:, pick], 0.02))[0]


def watch(
    net,
    school: Class,
    days: list[int],
    change_on: int | None,
    times: float,
    listen: bool,
    normal: Normal | None = None,
    growth: float = 1.0,
    memory: int = 3,
    drivers: Drivers | None = None,
) -> pd.DataFrame:
    """Day after day with the agent at the wheel. From change_on, drivers react `times` as strongly. listen: does the agent get told?
    drivers: a city with other drivers than the measured ones."""
    world, t = school.world, school.world.twin
    us, needs = drivers or t.drivers, t.needs if drivers is None else t.take_prices_out(drivers)
    state, alarm, told, since, rows = None, normal.bell() if normal else Alarm(), 1.0, None, []
    for i, day in enumerate(days):
        real = us if change_on is None or i < change_on else replace(us, react=us.react * times)
        says = school.forecasts[day]
        with torch.no_grad():
            idle = torch.minimum(t.idle[day] * growth, t.piles)
            run = drive(net, world, needs[day][None] * growth, idle[None], says[None] * growth, drivers=real, orders=Orders(temper=told), state=state)
        state = run["last"]
        seen, rang = evening(run, says, t, growth), False
        if normal is not None:
            rang = alarm.ring((seen / normal.level - told) * normal.level / normal.noise)
            if since is None and rang:
                since = i
            if since is not None and listen:  # the mean of the newest days, once the alarm has rung
                fresh = [r["seen"] for r in rows[max(0, i - memory + 1) :]] + [seen]
                told = float(np.clip(np.mean(fresh) / normal.level, 0.4, 2.2))
                if rang:
                    alarm = normal.bell()
        rows.append(
            {
                "day": i,
                "seen": seen,
                "rang": rang,
                "told": told,
                "worth": float((run["earned"] - run["queueing"]).sum()),
                "margin": float(run["earned"].sum()),
                "waiting": float(run["queueing"].sum()),
            }
        )
    return pd.DataFrame(rows)


def normal(net, school: Class, days: list[int], growth: float = 1.0, drivers: Drivers | None = None) -> Normal:
    calm = watch(net, school, days, None, 1.0, listen=False, growth=growth, drivers=drivers)["seen"]
    return Normal(float(calm.mean()), float(calm.std(ddof=1)))
