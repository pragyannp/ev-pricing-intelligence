"""The demand agent: how many piles will be wanted in the next six hours, zone by zone?

What it forecasts is the load at the zone's usual price, so that the pricing agent isn't misled by its own prices. Its network reads
the last day of every zone and then lets neighbouring zones talk to each other (a recurrent network on a graph). It races against ridge
regression, a random forest and gradient boosting, and all of them get the same information, the neighbours included."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from . import settings as s
from .data import City

AHEAD = 6  # hours
BACK = 24  # every model needs a day of history
READ = 12  # and the network reads the last twelve hours one by one
LAGS = (0, 1, 2, 3, 5, 11, 23)


def road_map(city: City, reach: float = 3.0) -> np.ndarray:
    """Who listens to whom: neighbours, near ones more, and every row adds up to one."""
    w = city.links * np.exp(-city.km / reach)
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9)


@dataclass
class Series:
    """The load of every zone, hour by hour, and what is usual at that hour (learnt from the learning days only)."""

    load: np.ndarray  # hours x zones
    usual: np.ndarray
    ok: np.ndarray
    zones: np.ndarray  # zones x facts
    roads: np.ndarray
    piles: np.ndarray

    @classmethod
    def of(cls, city: City, needs: np.ndarray, days: list[int] | None = None) -> Series:
        load = np.clip(needs.reshape(-1, len(city.zones)) / city.piles, 0, 1.5)
        return cls(load, usual_load(load, ~city.unsure, days or list(s.LEARN)), ~city.unsure, facts(city), road_map(city), city.piles)

    @property
    def surprise(self) -> np.ndarray:
        return np.where(self.ok, self.load - self.usual, 0.0)


def weekend(day: np.ndarray) -> np.ndarray:
    return np.isin(np.asarray(day) % 7, (0, 6))  # 19 June 2022 was a Sunday


def usual_load(load: np.ndarray, ok: np.ndarray, days: list[int]) -> np.ndarray:
    """The mean of the learning days at this hour, with weekends on their own but pulled towards the common mean."""
    n = load.shape[1]
    x, w = load.reshape(-1, 24, n), ok.reshape(-1, 24, n).astype(float)
    day = np.arange(len(x))
    learn = np.isin(day, days)
    common = (x * w)[learn].sum(0) / np.maximum(w[learn].sum(0), 1)
    out = np.zeros_like(x)
    for kind in (True, False):
        pick = learn & (weekend(day) == kind)
        out[weekend(day) == kind] = ((x * w)[pick].sum(0) + 4 * common) / (w[pick].sum(0) + 4)
    return out.reshape(load.shape)


def facts(city: City) -> np.ndarray:
    z = city.zones
    x = np.c_[np.log(z["piles"]), z["fast"] / z["piles"], z["centre"], np.log(z["kw"]), np.log(z["area"])]
    return (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)


# ---- feature engineering for the models that read tables

NAMES = [f"surprise {k} h ago" for k in LAGS] + [
    "surprise, mean of 3 h", "surprise, mean of a day", "yesterday at the target hour", "neighbours now", "neighbours, mean of 3 h",
    "usual load now", "usual load at the target hour", "hours ahead", "hour, sine", "hour, cosine", "weekend",
    "size", "fast share", "centre", "power", "area",
]  # fmt: skip

GROUPS = {  # which features belong together, for taking them out one group at a time
    "the last hours": [i for i, n in enumerate(NAMES) if n.startswith("surprise")],
    "yesterday": [NAMES.index("yesterday at the target hour")],
    "neighbours": [i for i, n in enumerate(NAMES) if n.startswith("neighbours")],
    "what is usual": [i for i, n in enumerate(NAMES) if n.startswith("usual")],
    "the clock": [i for i, n in enumerate(NAMES) if n in ("hour, sine", "hour, cosine", "weekend")],
    "the zone": [i for i, n in enumerate(NAMES) if n in ("size", "fast share", "centre", "power", "area")],
}


def table(x: Series, hours: np.ndarray, ahead: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One row for each zone and hour of departure. The target is the surprise some hours later. Everything was known at departure."""
    e, n = x.surprise, x.load.shape[1]
    near = e @ x.roads.T
    then = (hours + ahead) % 24
    wide = lambda v: np.repeat(np.asarray(v, dtype=float)[:, None], n, 1)
    columns = [e[hours - k] for k in LAGS]
    columns += [np.mean([e[hours - k] for k in range(3)], 0), np.mean([e[hours - k] for k in range(24)], 0), e[hours + ahead - 24]]
    columns += [near[hours], np.mean([near[hours - k] for k in range(3)], 0), x.usual[hours], x.usual[hours + ahead], wide(np.full(len(hours), ahead))]
    columns += [wide(np.sin(2 * np.pi * then / 24)), wide(np.cos(2 * np.pi * then / 24)), wide(weekend((hours + ahead) // 24))]
    columns += [np.repeat(f[None], len(hours), 0) for f in x.zones.T]
    return np.stack(columns, -1).reshape(-1, len(columns)), e[hours + ahead].ravel(), (x.ok[hours + ahead] & x.ok[hours]).ravel()


def departures(days, total: int) -> np.ndarray:
    """All hours from which the next six can be forecast, with a day of history behind them."""
    h = np.concatenate([np.arange(d * 24, (d + 1) * 24) for d in days])
    return h[(h >= BACK) & (h + AHEAD < total)]


def stacked(x: Series, days) -> tuple[np.ndarray, np.ndarray]:
    last = (max(days) + 1) * 24  # nothing after the last learning day may be looked at, not even as a target
    parts = [table(x, h[h + k < last], k) for k in range(1, AHEAD + 1) for h in [departures(days, len(x.load))]]
    return np.concatenate([a[ok] for a, _, ok in parts]), np.concatenate([b[ok] for _, b, ok in parts])


def ridge() -> object:
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11)))


def forest(**kw) -> RandomForestRegressor:
    return RandomForestRegressor(**({"n_estimators": 120, "min_samples_leaf": 20, "max_features": 0.4, "max_samples": 0.25, "n_jobs": 4, "random_state": s.SEED} | kw))


def boosting(**kw) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        **(
            {
                "n_estimators": 400,
                "learning_rate": 0.04,
                "num_leaves": 31,
                "min_child_samples": 100,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.7,
                "reg_lambda": 5.0,
                "n_jobs": 4,
                "random_state": s.SEED,
                "deterministic": True,
                "force_row_wise": True,
                "verbose": -1,
            }
            | kw
        )
    )


def forecast_table(model, x: Series, hours: np.ndarray, drop: list[int] | None = None) -> np.ndarray:
    """Hours x zones x six hours ahead, as a load."""
    out = []
    for k in range(1, AHEAD + 1):
        a, _, _ = table(x, hours, k)
        if drop:
            a[:, drop] = 0
        out.append(np.asarray(model.predict(a)).reshape(len(hours), -1) + x.usual[hours + k])
    return np.stack(out, -1)


# ---- the network on the graph


class Talk(nn.Module):
    """One round of talk: every zone mixes what it knows with the mean of what its neighbours know."""

    def __init__(self, width: int):
        super().__init__()
        self.own, self.near, self.norm = nn.Linear(width, width), nn.Linear(width, width), nn.LayerNorm(width)

    def forward(self, h: torch.Tensor, roads: torch.Tensor) -> torch.Tensor:
        return self.norm(h + torch.nn.functional.gelu(self.own(h) + self.near(roads @ h)))


class Network(nn.Module):
    """Time first (a gated recurrent unit in every zone), then space (rounds of talk), then six hours at once."""

    def __init__(self, facts: int, width: int = 32, rounds: int = 2, drop: float = 0.1, graph: bool = True):
        super().__init__()
        self.graph = graph
        self.time = nn.GRU(2, width, batch_first=True)
        self.place = nn.Linear(facts + 4, width)
        self.talks = nn.ModuleList(Talk(width) for _ in range(rounds))
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(width + 2 * AHEAD, AHEAD)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, past, clock, day, facts, usual, yesterday, roads):
        b, t, n, f = past.shape
        h = self.time(past.permute(0, 2, 1, 3).reshape(b * n, t, f))[1][0].reshape(b, n, -1)
        h = h + self.place(torch.cat([facts.expand(b, -1, -1), clock[:, None].expand(b, n, -1), day], -1))
        roads = roads if self.graph else torch.zeros_like(roads)  # without the graph everybody talks to nobody
        for talk in self.talks:
            h = talk(self.drop(h), roads)
        fade = torch.linspace(0.85, 0.35, AHEAD)  # today's surprise fades, and the network learns what to add to that
        return past[:, -1, :, :1] * fade + self.out(torch.cat([h, usual, yesterday], -1))


def pack(x: Series, hours: np.ndarray):
    f = lambda v: torch.tensor(v, dtype=torch.float32)
    e = x.surprise
    past = np.stack([np.stack([e[hours - k], x.usual[hours - k]], -1) for k in range(READ - 1, -1, -1)], 1)
    clock = np.c_[np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24), weekend(hours // 24)]
    usual = np.stack([x.usual[hours + k] for k in range(1, AHEAD + 1)], -1)
    yesterday = np.stack([e[hours + k - 24] for k in range(1, AHEAD + 1)], -1)
    target = np.stack([e[hours + k] for k in range(1, AHEAD + 1)], -1)
    ok = np.stack([x.ok[hours + k] & x.ok[hours] for k in range(1, AHEAD + 1)], -1)
    day = np.mean([e[hours - k] for k in range(BACK)], 0)[..., None]
    return f(past), f(clock), f(day), f(usual), f(yesterday), f(target), torch.tensor(ok)


@dataclass
class Trained:
    net: Network
    epochs: int
    curve: list[float]

    def forecast(self, x: Series, hours: np.ndarray) -> np.ndarray:
        past, clock, day, usual, yesterday, _, _ = pack(x, hours)
        self.net.eval()
        with torch.no_grad():
            out = self.net(past, clock, day, torch.tensor(x.zones, dtype=torch.float32), usual, yesterday, torch.tensor(x.roads, dtype=torch.float32))
        return (out + usual).numpy()


def train(
    x: Series,
    learn,
    stop=None,
    epochs: int = 30,
    width: int = 32,
    rounds: int = 2,
    drop: float = 0.1,
    graph: bool = True,
    rate: float = 3e-3,
    decay: float = 1e-2,
    patience: int = 6,
    seed: int = s.SEED,
) -> Trained:
    """Learn on some days, and stop when other, later days don't get any better."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hours = departures(learn, len(x.load))
    hours = hours[hours + AHEAD < (max(learn) + 1) * 24]
    data = pack(x, hours)
    check = pack(x, departures(stop, len(x.load))) if stop is not None else None
    z, roads = torch.tensor(x.zones, dtype=torch.float32), torch.tensor(x.roads, dtype=torch.float32)
    net = Network(z.shape[1], width, rounds, drop, graph)
    tune = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=decay)
    cool = torch.optim.lr_scheduler.CosineAnnealingLR(tune, epochs)
    loss = lambda out, y, ok: torch.nn.functional.smooth_l1_loss(out[ok], y[ok], beta=0.05)
    best, kept, curve, waited = np.inf, None, [], 0
    for epoch in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(len(hours)), max(len(hours) // 24, 1)):
            past, clock, day, usual, yesterday, y, ok = (d[b] for d in data)
            tune.zero_grad()
            loss(net(past, clock, day, z, usual, yesterday, roads), y, ok).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            tune.step()
        cool.step()
        if check is not None:
            net.eval()
            with torch.no_grad():
                now = float(loss(net(*check[:3], z, check[3], check[4], roads), check[5], check[6]))
            curve.append(now)
            if now < best - 1e-6:
                best, kept, waited = now, ({k: v.clone() for k, v in net.state_dict().items()}, epoch + 1), 0
            else:
                waited += 1
                if waited >= patience:
                    break
    if kept is not None:
        net.load_state_dict(kept[0])
    return Trained(net, kept[1] if kept else epochs, curve)


# ---- the rules to beat, and the marks


def same_as_now(x: Series, hours: np.ndarray) -> np.ndarray:
    return np.repeat(x.load[hours][..., None], AHEAD, -1)


def same_as_yesterday(x: Series, hours: np.ndarray) -> np.ndarray:
    return np.stack([x.load[hours + k - 24] for k in range(1, AHEAD + 1)], -1)


def same_as_usual(x: Series, hours: np.ndarray) -> np.ndarray:
    return np.stack([x.usual[hours + k] for k in range(1, AHEAD + 1)], -1)


def truth(x: Series, hours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.stack([x.load[hours + k] for k in range(1, AHEAD + 1)], -1), np.stack([x.ok[hours + k] & x.ok[hours] for k in range(1, AHEAD + 1)], -1)


def marks(name: str, forecast: np.ndarray, x: Series, hours: np.ndarray) -> list[dict]:
    y, ok = truth(x, hours)
    rows = []
    for k in [*range(AHEAD), slice(None)]:
        a, b, m = y[..., k], forecast[..., k], ok[..., k]
        e = (b - a)[m]
        spread = ((a - x.load.mean(0)[None, :, None] if a.ndim == 3 else a - x.load.mean(0))[m] ** 2).mean()  # around the zone's own mean
        rows.append(
            {"model": name, "ahead": k + 1 if isinstance(k, int) else "all", "mae": np.abs(e).mean(), "rmse": np.sqrt((e**2).mean()), "explained": 1 - (e**2).mean() / spread}
        )
    return rows


def race_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
