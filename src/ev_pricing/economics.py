"""The industrial organisation of a kilowatt hour.

Different prices at different hours aren't yet price discrimination. That word is kept for differences that no cost explains
(Stigler, and the slides of my IO course). So every price is taken apart: what the electricity costs, what one more car costs all
the others in the queue, and the rest. Only the rest is market power."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import settings as s
from .twin import Drivers, Twin


def crowding(twin: Twin, run: dict[str, torch.Tensor]) -> torch.Tensor:
    """What one more kWh costs all the other drivers here, because they wait longer (yuan per kWh; Pigou, 1920)."""
    step = 1 / (twin.LEVELS - 1)
    load = run["load"].clamp(max=1 - step)
    steeper = (twin.waits(load + step) - twin.waits(load)) / step / twin.piles
    return run["charging"] * steeper * s.HOUR_OF_WAITING / twin.kw


def parts(twin: Twin, run: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Price = electricity + crowding + the rest, for every day, hour and zone."""
    cost = twin.tariff[None, :, None].expand_as(run["prices"])
    crowd = torch.minimum(crowding(twin, run), (run["prices"] - cost).clamp(min=0))
    return {"electricity": cost, "crowding": crowd, "the rest": run["prices"] - cost - crowd}


def by_hour(twin: Twin, run: dict[str, torch.Tensor]) -> pd.DataFrame:
    """The parts of the price at every hour of the day, weighted with what is charged."""
    w = run["charging"] * twin.kw
    mean = lambda x: ((x * w).sum((0, 2)) / w.sum((0, 2))).numpy()
    table = pd.DataFrame({k: mean(v) for k, v in parts(twin, run).items()}, index=pd.Index(range(24), name="hour"))
    table["price"] = mean(run["prices"])
    table["lerner"] = 1 - table["electricity"] / table["price"]  # Lerner (1934): the share of the price that isn't cost
    return table


def passed_on(twin: Twin, run: dict[str, torch.Tensor]) -> dict[str, float]:
    """Price discrimination in one number: when a kilowatt hour costs a yuan more, how much of it reaches the price? One for one, and the
    margin is the same everywhere. Less, and whoever charges at a cheap hour pays for those who charge at a dear one."""
    w = (run["charging"] * twin.kw).double().numpy().ravel()
    p = run["prices"].double().numpy().ravel()
    split = {k: v.double().numpy().ravel() for k, v in parts(twin, run).items()}
    mean = lambda x: (x * w).sum() / w.sum()
    along = lambda x, y: mean((x - mean(x)) * (y - mean(y)))
    cost = split["electricity"] + split["crowding"]
    return {
        "passed on": along(cost, p) / max(along(cost, cost), 1e-12),
        "spread of the price": along(p, p) ** 0.5,
        "spread of the margin": along(split["the rest"], split["the rest"]) ** 0.5,
    }


def alone_in_town(twin: Twin, days: list[int], growth: float = 1.0, drivers: Drivers | None = None) -> pd.DataFrame:
    """What would a seller do who thinks of money only and has promised nothing? The same fee at every hour, higher and higher."""
    rows = []
    d = drivers or twin.drivers
    for fee in np.round(np.arange(0, 3.01, 0.1), 2):
        prices = (twin.tariff + float(fee))[:, None].expand(24, twin.n)
        run = twin.live(prices, days, growth, d)
        rows.append(
            {"fee": fee, "margin": float(run["earned"].sum() / len(days)), "energy": float((run["charging"] * twin.kw).sum() / len(days)), "allowed": fee <= s.MOST_FEE + 1e-9}
        )
    return pd.DataFrame(rows)


def who_gains(twin: Twin, run: dict[str, torch.Tensor], today: dict[str, torch.Tensor]) -> pd.DataFrame:
    """The drivers' gain in every zone (rule of a half, plus the shorter queues), next to what the operator gains there. Yuan per day."""
    days = len(run["earned"])
    old, new = today["charging"] * twin.kw, run["charging"] * twin.kw
    money = (0.5 * (old + new) * (today["prices"] - run["prices"])).sum((0, 1)) / days
    queue = (today["queueing"] - run["queueing"]).sum((0, 1)) / days
    return pd.DataFrame({
        "zone": twin.city.zones["zone"].to_numpy(),
        "piles": twin.city.zones["piles"].to_numpy(),
        "drivers, price": money.numpy(),
        "drivers, queue": queue.numpy(),
        "operator": ((run["earned"] - today["earned"]).sum((0, 1)) / days).numpy(),
    })  # fmt: skip


def full_enough(sizes: list[int], worth_of_a_kwh: float, kw: float = 40.0, hour_of_waiting: float = s.HOUR_OF_WAITING) -> pd.DataFrame:
    """Threshold calibration. From which load on does one more car cost all the others more than the station earns with it?
    The brief drew the line at 80% for everybody. Erlang draws another one for every size of a station."""
    from .twin import erlang_wait

    load = np.linspace(0.01, 0.99, 197)
    rows = []
    for size in sizes:
        wait = erlang_wait(np.full_like(load, size), load)
        crowd = load * np.gradient(wait, load) * hour_of_waiting / kw  # yuan per kWh
        above = np.nonzero(crowd > worth_of_a_kwh)[0]
        rows.append(
            {
                "piles at one place": size,
                "line": load[above[0]] if len(above) else np.nan,
                "wait at 80%, minutes": 60 * np.interp(0.8, load, wait),
                "cost of one more car at 80%": np.interp(0.8, load, crowd),
            }
        )
    return pd.DataFrame(rows)
