"""The long trainings, one job each. Every job leaves its results in artifacts/jobs and isn't done twice.

python -m ev_pricing job "agent graph 1"        one of them
EV_WORKERS=4 python -m ev_pricing train          several side by side"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import torch

from . import agent, demand, timetable
from . import school as sc
from . import settings as s

JOBS: dict[str, Callable[[], None]] = {}


def folder():
    path = s.ARTIFACTS / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job(name: str):
    def register(function):
        JOBS[name] = function
        return function

    return register


def do(name: str) -> None:
    torch.set_num_threads(s.THREADS)
    JOBS[name]()
    (folder() / f"{name}.done").write_text("yes")


def run(names: list[str]) -> None:
    left = [n for n in names if not (folder() / f"{n}.done").exists()]
    if s.WORKERS <= 1:
        for n in left:
            do(n)
        return
    start = lambda n: subprocess.run([sys.executable, "-W", "ignore", "-m", "ev_pricing", "job", n], check=True, env=os.environ | {"EV_WORKERS": "1"})
    with ThreadPoolExecutor(s.WORKERS) as pool:
        list(pool.map(start, left))


def load(name: str):
    with open(folder() / name, "rb") as f:
        return pickle.load(f)


def twin():
    with open(s.ARTIFACTS / "twin.pkl", "rb") as f:
        return pickle.load(f)


# ---- the demand agent

FOLDS = [(range(0, 7), range(7, 10)), (range(0, 10), range(10, 13)), (range(0, 13), range(13, 16))]  # the past learns, the next days judge
BY_HAND = {"width": 32, "rounds": 2, "drop": 0.1, "rate": 3e-3}
TABLE_MODELS = {"ridge": demand.ridge, "random forest": demand.forest, "gradient boosting": demand.boosting}
NETWORKS = {"network without graph": False, "graph network": True}
TRIES = [
    {},
    {"num_leaves": 7},
    {"num_leaves": 15},
    {"num_leaves": 63},
    {"learning_rate": 0.02, "n_estimators": 800},
    {"learning_rate": 0.02, "n_estimators": 400},
    {"min_child_samples": 400},
    {"min_child_samples": 1500},
    {"num_leaves": 15, "min_child_samples": 1500, "learning_rate": 0.02, "n_estimators": 600},
    {"reg_lambda": 50.0},
    {"colsample_bytree": 0.4},
    {"num_leaves": 7, "min_child_samples": 1500},
]
NETWORK_TRIES = [{}, {"width": 16}, {"width": 64}, {"rounds": 1}, {"rounds": 3}, {"drop": 0.3}, {"rate": 1e-3}, {"rate": 8e-3}]


def series(learn) -> demand.Series:
    t = twin()
    return demand.Series.of(t.city, t.needs.numpy(), list(learn))


def fitted(model: str, x: demand.Series, learn, **kw):
    """A forecaster that has learnt, as a function of the hours at which one asks."""
    if model in TABLE_MODELS:
        m = TABLE_MODELS[model](**kw).fit(*demand.stacked(x, learn))
        return m, lambda h: demand.forecast_table(m, x, h)
    rule = {"same as now": demand.same_as_now, "same as yesterday": demand.same_as_yesterday, "as usual": demand.same_as_usual}[model]
    return None, lambda h: rule(x, h)


def last(name: str, model: str, rows: list[dict], **more) -> None:
    pd.DataFrame(rows).assign(**more).to_csv(folder() / f"{name}.csv", index=False)


RULES = ["same as now", "same as yesterday", "as usual"]
for f, model in product(range(3), [*RULES, *TABLE_MODELS, *NETWORKS]):

    @job(f"demand fold {f} {model}")
    def _(f=f, model=model):
        learn, judge = FOLDS[f]
        x = series(learn)
        if model in NETWORKS:  # a network may not see the judging days when it decides to stop, so it stops on the last two learning days
            net = demand.train(x, learn[:-2], learn[-2:], graph=NETWORKS[model], **BY_HAND)
            say = lambda h: net.forecast(x, h)
        else:
            _, say = fitted(model, x, learn)
        h = demand.departures(judge, len(x.load))
        last(f"demand fold {f} {model}", model, demand.marks(model, say(h), x, h), fold=f)


def tuning(name: str, model: str, number: int, kw: dict) -> None:
    rows = []
    for f, (learn, judge) in enumerate(FOLDS if model not in NETWORKS else FOLDS[-1:]):
        x = series(learn)
        h = demand.departures(judge, len(x.load))
        if model in NETWORKS:
            net = demand.train(x, learn[:-2], learn[-2:], graph=NETWORKS[model], **(BY_HAND | kw))
            say = net.forecast(x, h)
        else:
            say = fitted(model, x, learn, **kw)[1](h)
        rows.append({**demand.marks(model, say, x, h)[-1], "fold": f})
    t = pd.DataFrame(rows)
    pd.DataFrame(
        [
            {
                "model": model,
                "try": number,
                "settings": ", ".join(f"{k} {v:g}" for k, v in kw.items()) or "by hand",
                "folds": len(t),
                "mae": t["mae"].mean(),
                "rmse": t["rmse"].mean(),
                "explained": t["explained"].mean(),
            }
        ]
    ).to_csv(folder() / f"{name}.csv", index=False)


for i, kw in enumerate(TRIES):
    JOBS[f"demand tune boosting {i:02d}"] = lambda i=i, kw=kw: tuning(f"demand tune boosting {i:02d}", "gradient boosting", i, kw)
for i, kw in enumerate(NETWORK_TRIES):
    JOBS[f"demand tune network {i:02d}"] = lambda i=i, kw=kw: tuning(f"demand tune network {i:02d}", "graph network", i, kw)


def best_try(model: str, tries: list[dict]) -> dict:
    """The settings with the smallest error in the tuning, if the tuning has been done."""
    tables = [pd.read_csv(p) for p in folder().glob("demand tune*.csv")]
    t = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["model"])
    t = t[t["model"] == model]
    return tries[int(t.loc[t["rmse"].idxmin(), "try"])] if len(t) else {}


for model in [*RULES, *TABLE_MODELS, *NETWORKS]:

    @job(f"demand exam {model}")
    def _(model=model):
        learn = [*s.LEARN, *sc.CHECK]
        x = series(learn)
        h = demand.departures(s.EXAM, len(x.load))
        if model in NETWORKS:
            say = load("school final.pkl").demand_says(model, x, h)
        else:
            kw = best_try(model, TRIES) if model == "gradient boosting" else {}
            say = fitted(model, x, learn, **kw)[1](h)
        last(f"demand exam {model}", model, demand.marks(model, say, x, h))


@job("demand groups")
def _():
    """What is each group of features worth? Take it out, learn again, and look at the next days."""
    learn, judge = FOLDS[-1]
    x = series(learn)
    h, rows = demand.departures(judge, len(x.load)), []
    a, y = demand.stacked(x, learn)
    for name, columns in {"nothing": [], **demand.GROUPS}.items():
        b = a.copy()
        b[:, columns] = 0
        m = demand.boosting().fit(b, y)
        rows.append({"left out": name, **demand.marks("gradient boosting", demand.forecast_table(m, x, h, columns), x, h)[-1]})
    pd.DataFrame(rows).to_csv(folder() / "demand groups.csv", index=False)


@job("demand ranges")
def _():
    """Model calibration: a range that promises 80% has to hold in 80 of 100 cases. Its width is learnt on days 20 to 22."""
    room = load("school check.pkl")
    x = series(s.LEARN)
    set_, exam_ = demand.departures(s.SET, len(x.load)), demand.departures(s.EXAM, len(x.load))
    say = lambda h: room.demand_says("graph network", x, h)
    spread = lambda f: np.sqrt(np.clip(f, 0.01, 0.99) * (1 - np.clip(f, 0.01, 0.99)) / np.sqrt(np.maximum(x.piles, 4))[None, :, None])
    (a, ok), fa = demand.truth(x, set_), say(set_)
    (b, okb), fb = demand.truth(x, exam_), say(exam_)
    rows = []
    for promise in (0.5, 0.8, 0.9, 0.95):
        for k in range(demand.AHEAD):
            wide = np.quantile((np.abs(a - fa) / spread(fa))[..., k][ok[..., k]], promise)
            plain = np.quantile(np.abs(a - fa)[..., k][ok[..., k]], promise)
            inside, simple = np.abs(b - fb)[..., k] <= wide * spread(fb)[..., k], np.abs(b - fb)[..., k] <= plain
            m, busy = okb[..., k], fb[..., k] > 0.5
            rows.append(
                {
                    "promised": promise,
                    "ahead": k + 1,
                    "holds": inside[m].mean(),
                    "holds when busy": inside[m & busy].mean(),
                    "same width for all": simple[m].mean(),
                    "same width, when busy": simple[m & busy].mean(),
                    "half width": (wide * spread(fb)[..., k])[m].mean(),
                }
            )
    pd.DataFrame(rows).to_csv(folder() / "demand ranges.csv", index=False)


# ---- the timetables and the school rooms


@job("school check")
def _():
    room = sc.enrol(twin(), final=False, **(BY_HAND | best_try("graph network", NETWORK_TRIES)))
    with open(folder() / "school check.pkl", "wb") as f:
        pickle.dump(room, f)


@job("school final")
def _():
    room = sc.enrol(twin(), final=True, **(BY_HAND | best_try("graph network", NETWORK_TRIES)))
    with open(folder() / "school final.pkl", "wb") as f:
        pickle.dump(room, f)


for growth in sc.GROWTH:
    for final in (False, True):

        @job(f"timetable {'final' if final else 'check'} {growth}")
        def _(growth=growth, final=final):
            learn = [*s.LEARN, *sc.CHECK] if final else list(s.LEARN)
            found = timetable.best(twin(), learn, growth, steps=40)
            torch.save(found.prices, folder() / f"timetable {'final' if final else 'check'} {growth}.pt")
            np.save(folder() / f"promise {'final' if final else 'check'} {growth}.npy", found.promise)

    @job(f"timetable foresight {growth}")
    def _(growth=growth):
        t = twin()
        start = timetable.best(t, list(s.EXAM), growth, steps=12).prices
        torch.save(timetable.best(t, list(s.EXAM), growth, start=start, steps=25, every_day=True).prices, folder() / f"timetable foresight {growth}.pt")


def room(final: bool, start: bool = True) -> sc.Class:
    """The school room with the best timetable on the wall. The timetable was made for today's demand, whatever comes."""
    r = load(f"school {'final' if final else 'check'}.pkl")
    plan = torch.load(folder() / f"timetable {'final' if final else 'check'} 1.0.pt")
    r.world = agent.World(r.world.twin, plan if start else None)
    return r


# ---- the pricing agent

AGENT = {"width": 48, "rounds": 2, "rate": 0.008, "batch": 8}  # by hand
TURNS = {"tune": 200, "agent": 300, "ppo": 300}  # ppo sees half a batch twice, so both have lived through the same number of days
AGENT_TRIES = [{}, {"width": 24}, {"width": 96}, {"rounds": 1}, {"rounds": 3}, {"rate": 0.003}, {"rate": 0.02}, {"batch": 16}, {"start": False}]


def marks(r: sc.Class, net, growths=sc.GROWTH) -> dict[str, float]:
    t = r.world.twin
    return {f"gain {g}": sc.worth(r.mark(net, g)) - sc.worth(t.live(t.today(r.marked), r.marked, g)) for g in growths}


def share(r: sc.Class, gains: dict[str, float], kind: str = "check") -> float:
    """The mark: the gain over today, as a share of what the best timetable gains that was told the growth. The mean of three levels of demand."""
    t = r.world.twin
    out = []
    for g in sc.GROWTH:
        best = torch.load(folder() / f"timetable {kind} {g}.pt")
        out.append(gains[f"gain {g}"] / (sc.worth(t.live(best, r.marked, g)) - sc.worth(t.live(t.today(r.marked), r.marked, g))))
    return float(np.mean(out))


for i, kw in enumerate(AGENT_TRIES):

    @job(f"tune {i:02d}")
    def _(i=i, kw=kw):
        kw = dict(kw)
        r = room(False, kw.pop("start", True))
        net, _ = agent.learn_through_the_model(r.world, r.practice, turns=TURNS["tune"], **(AGENT | kw))
        gains = marks(r, net)
        name = ", ".join(f"{k} {v:g}" for k, v in AGENT_TRIES[i].items() if k != "start") or ("without the timetable to start from" if i else "by hand")
        pd.DataFrame([{"try": i, "settings": name, "numbers": sum(p.numel() for p in net.parameters()), **gains, "mark": share(r, gains)}]).to_csv(
            folder() / f"tune {i:02d}.csv", index=False
        )


def chosen() -> dict:
    """The settings that won the tuning."""
    tables = [pd.read_csv(p) for p in folder().glob("tune *.csv")]
    if not tables:
        return dict(AGENT)
    t = pd.concat(tables, ignore_index=True)
    return {k: v for k, v in (AGENT | AGENT_TRIES[int(t.loc[t["mark"].idxmax(), "try"])]).items() if k != "start"}


def save(net: agent.Pricer, name: str) -> None:
    torch.save({"width": net.read.out_features, "rounds": len(net.talks), "graph": net.graph, "weights": net.state_dict()}, folder() / f"{name}.pt")


def net(name: str) -> agent.Pricer:
    d = torch.load(folder() / f"{name}.pt")
    out = agent.Pricer(d["width"], d["rounds"], d["graph"])
    out.load_state_dict(d["weights"])
    return out.eval()


for graph, seed in product((True, False), (1, 2, 3)):

    @job(f"agent {'graph' if graph else 'alone'} {seed}")
    def _(graph=graph, seed=seed):
        r, name = room(True), f"agent {'graph' if graph else 'alone'} {seed}"
        look = r if seed == 1 else None
        found, notes = agent.learn_through_the_model(
            r.world, r.practice, graph=graph, seed=seed, turns=TURNS["agent"], watch=(lambda n: marks(look, n)) if look else (lambda n: {}), **chosen()
        )
        save(found, name)
        pd.DataFrame(notes).assign(agent=name).to_csv(folder() / f"{name} notes.csv", index=False)


@job("agent ppo 1")
def _():
    r = room(True)
    kw = {k: v for k, v in chosen().items() if k in ("width", "rounds")}
    found, notes = agent.learn_by_trying(r.world, r.practice, seed=1, turns=TURNS["ppo"], batch=4, rate=1e-3, watch=lambda n: marks(r, n), **kw)
    save(found, "agent ppo 1")
    pd.DataFrame(notes).assign(agent="agent ppo 1").to_csv(folder() / "agent ppo 1 notes.csv", index=False)


for next_door, graph in product((0.3, 0.6), (True, False)):

    @job(f"stress {next_door} {'graph' if graph else 'alone'}")
    def _(next_door=next_door, graph=graph):
        """The same city, but more of the drivers who are put off go to the zone next door."""
        r = room(True)
        t = r.world.twin
        t.drivers = replace(t.drivers, next_door=next_door, wait=min(t.drivers.wait, 0.95 - next_door))
        r.world, r.practice.twin = agent.World(t, r.world.timetable), t
        found, _ = agent.learn_through_the_model(r.world, r.practice, graph=graph, seed=1, turns=TURNS["agent"], **chosen())
        gains = marks(r, found)
        pd.DataFrame([{"test": "next door", "share": next_door, "graph": graph, **gains}]).to_csv(folder() / f"stress {next_door} {'graph' if graph else 'alone'}.csv", index=False)


def hidden(n: int) -> np.ndarray:
    """Every fifth zone is a place where nobody has ever tried a price."""
    out = np.zeros(n, bool)
    out[np.random.default_rng(s.SEED).permutation(n)[: n // 5]] = True
    return out


for graph in (True, False):

    @job(f"new zones {'graph' if graph else 'alone'}")
    def _(graph=graph):
        r = room(True)
        t, new = r.world.twin, hidden(r.world.twin.n)
        found, _ = agent.learn_through_the_model(r.world, r.practice, graph=graph, seed=1, turns=TURNS["agent"], blind=torch.tensor(new), **chosen())
        seen = net("agent graph 1") if (folder() / "agent graph 1.pt").exists() else found
        rows = []
        here = lambda run: float((run["earned"] - run["queueing"])[:, :, new].sum() / len(run["earned"]))
        for g in sc.GROWTH:
            now = here(t.live(t.today(r.marked), r.marked, g))
            rows.append(
                {
                    "test": "new zones",
                    "share": t.drivers.next_door,
                    "graph": graph,
                    "growth": g,
                    "gain there": here(r.mark(found, g)) - now,
                    "gain there of an agent that knows them": here(r.mark(seen, g)) - now,
                    "zones": int(new.sum()),
                }
            )
        pd.DataFrame(rows).to_csv(folder() / f"new zones {'graph' if graph else 'alone'}.csv", index=False)
