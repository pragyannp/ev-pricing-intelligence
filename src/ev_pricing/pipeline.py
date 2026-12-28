"""From the raw files to the evals, in named steps. Each step leaves its results in reports/ and what the next one needs in artifacts/.

    python -m ev_pricing all              everything, in this order
    python -m ev_pricing read measure     only these two

The long trainings are jobs (see jobs.py). They run side by side when EV_WORKERS is larger than 1."""

from __future__ import annotations

import json
import logging
import pickle
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from . import ab_test as ab
from . import data, dea, demand, economics, graph, jobs, learn, monitor, response, street, timetable, twin
from . import school as sc
from . import settings as s
from .agent import Orders

log = logging.getLogger(__name__)
STEPS: dict[str, Callable[[], None]] = {}


def step(function: Callable[[], None]) -> Callable[[], None]:
    STEPS[function.__name__] = function
    return function


def run(name: str) -> None:
    log.info("%s: %s", name, (STEPS[name].__doc__ or "").split("\n")[0])
    s.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    s.REPORTS.mkdir(parents=True, exist_ok=True)
    STEPS[name]()


def put(table: pd.DataFrame, name: str, digits: int = 5) -> pd.DataFrame:
    table.round(digits).to_csv(s.REPORTS / f"{name}.csv", index=False)
    return table


def note(name: str, **values) -> None:
    """Single numbers of a step, all in one file."""
    path = s.REPORTS / "numbers.json"
    book = json.loads(path.read_text()) if path.exists() else {}
    clean = lambda v: (
        {k: clean(x) for k, x in v.items()}
        if isinstance(v, dict)
        else [clean(x) for x in v]
        if isinstance(v, (list, tuple, np.ndarray))
        else round(float(v), 5)
        if isinstance(v, (float, np.floating))
        else int(v)
        if isinstance(v, np.integer)
        else v
    )
    book[name] = clean(values)
    path.write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n", encoding="utf8")


def keep(thing, name: str) -> None:
    with open(s.ARTIFACTS / name, "wb") as f:
        pickle.dump(thing, f)


def get(name: str):
    with open(s.ARTIFACTS / name, "rb") as f:
        return pickle.load(f)


@step
def read() -> None:
    """Read and clean the files, and write down every rule"""
    db = data.open_city()
    put(data.first_look(db), "first_look")
    put(data.clean(db), "cleaning_log")
    city = data.load(db)
    keep(city, "city.pkl")
    np.savez_compressed(s.ARTIFACTS / "five.npz", **{k: v.astype("float32") for k, v in response.five_minutes(db).items()})
    note(
        "city",
        zones=len(city.zones),
        piles=int(city.piles.sum()),
        days=city.days,
        timetables=int(city.zones["timetable"].sum()),
        borders=int(np.triu(city.links + city.links.T, 1).astype(bool).sum()),
        load=float((city.busy.sum() / city.piles.sum()) / len(city.busy)),
    )


@step
def measure() -> None:
    """How do drivers react to a price? The switches of the timetables answer, and the practice city learns it"""
    city, five = get("city.pkl"), dict(np.load(s.ARTIFACTS / "five.npz"))
    w = response.Switches(five, city)
    put(w.path(range(-60, 181, 5)), "response_path")
    has, z = (w.step != 0).any(0), city.zones
    fast = (z["fast"] / z["piles"]).to_numpy()
    late = np.abs(w.step[288 * 5 + 23 * 12]) > 0
    kinds = {
        "all zones": has,
        "mostly fast piles": fast > 0.5,
        "some fast piles": (fast > 0) & (fast <= 0.5),
        "no fast piles": fast == 0,
        "centre": z["centre"].to_numpy() == 1,
        "outside the centre": z["centre"].to_numpy() == 0,
        "cheap from 23h": late,
        "cheap from midnight": has & ~late,
    }
    rows = [{"kind": "zones", "name": k, "zones": int((v & has).sum()), **w.path([55], zones=v).iloc[0, 1:]} for k, v in kinds.items() if (v & has).sum() > 1]
    rows += [{"kind": "hours", "name": f"{h}h", "zones": 0, **w.path([55], hours=[h]).iloc[0, 1:]} for h in range(24) if ((w.at % 288) // 12 == h).sum() >= 10]
    exam = response.Switches(five, city, range(s.EXAM[0], s.EXAM[-1] + 1)).path([55]).iloc[0]
    rows += [{"kind": "check", "name": "the week that wasn't used", "zones": int(has.sum()), "estimate": exam["estimate"], "error": exam["error"]}]
    rows += [{"kind": "check", "name": "all busy piles, not only those charging", "zones": int(has.sum()), **w.path([55], "busy").iloc[0, 1:]}]
    put(pd.DataFrame(rows), "response_groups")
    fake = w.placebo()
    put(pd.DataFrame({"placebo": fake}), "placebo")
    door = w.next_door()

    target, error = twin.fingerprint(city)
    drivers = twin.calibrate(city, target, error, twin.Drivers(next_door=float(np.clip(door.estimate, 0, 1))))
    model = twin.Imitation(city).fingerprint(drivers)
    put(pd.DataFrame({"hours after the switch": range(-1, 4), "real city": target, "error": error, "practice city": model}), "fingerprint")
    keep(drivers, "drivers.pkl")
    keep(twin.other_drivers(city, drivers, error, next_door_error=door.error), "other_drivers.pkl")
    t = twin.Twin(city, drivers)
    keep(t, "twin.pkl")
    days = list(range(1, city.days))
    gap = (t.live(t.today(days), days)["charging"] - t.charging0[days]).abs()
    note(
        "response",
        drivers=twin.table(drivers),
        switches=len(w.at),
        after_an_hour=float(w.path([55])["estimate"].iloc[0]),
        its_error=float(w.path([55])["error"].iloc[0]),
        placebo_mean=float(fake.mean()),
        placebo_spread=float(fake.std()),
        next_door=door.estimate,
        next_door_low=door.low,
        next_door_high=door.high,
        exam_week=float(exam["estimate"]),
        exam_week_error=float(exam["error"]),
        city_reproduced_gap=float(gap.mean()),
        usual_price=float(np.average(city.price.mean(0), weights=city.charging.mean(0) * city.kw)),
    )


@step
def network() -> None:
    """The city as a graph: who is in the middle, and do neighbours have anything in common?"""
    city, t = get("city.pkl"), get("twin.pkl")
    x = sc.Series.of(city, t.needs.numpy())
    quarters = graph.quarters(city)
    load = x.load[: (s.SET[-1] + 1) * 24]
    day = x.usual[24:48]
    shape = day / day.mean(0)
    night = shape[[23, 0, 1, 2, 3, 4, 5, 6]].mean(0) - shape[9:19].mean(0)  # above 0: this zone is full at night
    table = graph.centralities(city).assign(
        piles=city.zones["piles"], load=load.mean(0), crowded=(load > s.CROWDED).mean(0), night=night, quarter=quarters, key=graph.key_zones(city, t.drivers.next_door)
    )
    put(table, "centralities")
    learnt = x.surprise[24 : (s.LEARN[-1] + 1) * 24]
    what = {
        "surprises, hour by hour": learnt,
        "the mean load": load.mean(0)[None],
        "full at night or by day": night[None],
        "number of piles": np.log(city.piles)[None],
        "price": city.zones["today"].to_numpy()[None],
    }
    rows = []
    for name, v in what.items():
        v = v - v.mean() if len(v) == 1 else v
        m = graph.moran(np.vstack([v, -v]) if len(v) == 1 else v, x.roads)
        rows.append({"what": name, **m})
    put(pd.DataFrame(rows), "moran")
    note(
        "graph",
        largest_quarters=np.bincount(quarters)[:5],
        quarters=int((np.bincount(quarters) > 1).sum()),
        degree=float(table["degree"].mean()),
        key_highest=float(table["key"].max()),
        crowded_and_central=float(table[["crowded", "betweenness"]].corr(method="spearman").iloc[0, 1]),
    )


@step
def forecast() -> None:
    """The demand agent: eight ways of guessing the next six hours, on the same folds, tuned, and examined"""
    jobs.run([n for n in jobs.JOBS if n.startswith(("demand fold", "demand tune", "demand groups"))])
    jobs.run([n for n in jobs.JOBS if n.startswith("school")])  # the networks learn there, with the best settings
    jobs.run([n for n in jobs.JOBS if n.startswith(("demand exam", "demand ranges"))])
    collect = lambda start: pd.concat([pd.read_csv(p) for p in sorted((s.ARTIFACTS / "jobs").glob(f"{start}*.csv"))], ignore_index=True)
    put(collect("demand fold"), "forecast_folds")
    put(collect("demand tune").sort_values("rmse"), "forecast_tuning")
    put(collect("demand exam"), "forecast_exam")
    put(collect("demand ranges"), "forecast_ranges")
    put(collect("demand groups"), "forecast_features")


@step
def rivals() -> None:
    """The rivals: one price, the clock of the grid, the rule of the brief, and the best timetable (linear programming)"""
    jobs.run([n for n in jobs.JOBS if n.startswith("timetable")])


@step
def tune() -> None:
    """Hyperparameter tuning of the pricing agent, on the week before the exam week"""
    jobs.run([n for n in jobs.JOBS if n.startswith("tune")])
    table = pd.concat([pd.read_csv(p) for p in sorted((s.ARTIFACTS / "jobs").glob("tune*.csv"))], ignore_index=True)
    put(table.sort_values("mark", ascending=False), "agent_tuning")


@step
def train() -> None:
    """The agent goes to school: three times with the graph, three times without, and once by trying alone"""
    jobs.run([n for n in jobs.JOBS if n.startswith(("agent", "stress", "new zones"))])
    put(pd.concat([pd.read_csv(p) for p in sorted((s.ARTIFACTS / "jobs").glob("agent*notes.csv"))], ignore_index=True), "learning_curves")


def everybody(room: sc.Class, growth: float, seeds: tuple[int, ...] = (1, 2, 3)) -> dict[str, dict]:
    """All ways of pricing on the marked days."""
    t, days = room.world.twin, room.marked
    load = lambda name: torch.load(s.ARTIFACTS / "jobs" / f"{name}.pt")
    now, then = load("timetable final 1.0"), load(f"timetable final {growth}")
    runs = {
        "today": t.today(days), "one flat price": timetable.flat(t), "tariff + fixed fee": timetable.follow_the_grid(t),
        "the brief's surge rule": timetable.surge_rule(t, room.learn), "best timetable (LP)": now,
    }  # fmt: skip
    if growth != 1:
        runs["best timetable, told the growth"] = then
    out = {k: t.live(p, days, growth) for k, p in runs.items()}
    for i in seeds:
        out["agent" if i == seeds[0] else f"agent, school {i}"] = room.mark(jobs.net(f"agent graph {i}"), growth)
    for i in seeds:
        out["agent without graph" if i == seeds[0] else f"agent without graph, school {i}"] = room.mark(jobs.net(f"agent alone {i}"), growth)
    out["agent (PPO)"] = room.mark(jobs.net("agent ppo 1"), growth)
    out["perfect foresight"] = t.live(load(f"timetable foresight {growth}"), days, growth)
    return out


def other_eyes(room: sc.Class, net) -> pd.DataFrame:
    """What would a better forecast be worth? The same agent is given what others say, and at last the truth itself."""
    x = jobs.series(room.learn)
    trees = jobs.fitted("gradient boosting", x, room.learn, **jobs.best_try("gradient boosting", jobs.TRIES))[1]
    says = {"the usual day": lambda h: demand.same_as_usual(x, h), "gradient boosting": trees, "the truth": lambda h: demand.truth(x, h)[0]}
    rooms = {"graph network": room} | {
        k: replace(room, forecasts=torch.tensor(sc.forecasts(SimpleNamespace(forecast=lambda _, h, f=f: f(h)), x), dtype=torch.float32)) for k, f in says.items()
    }
    t, rows = room.world.twin, []
    for growth in sc.GROWTH:
        today = sc.worth(t.live(t.today(room.marked), room.marked, growth))
        rows += [{"growth": growth, "the agent listens to": k, "gain": sc.worth(r.mark(net, growth)) - today} for k, r in rooms.items()]
    return pd.DataFrame(rows)


@step
def exam() -> None:
    """The exam week: every way of pricing, three levels of demand, and drivers who may be different from what I measured"""
    room = jobs.room(final=True)
    t = room.world.twin
    tables, days = [], []
    for growth in sc.GROWTH:
        runs = everybody(room, growth)
        tables.append(sc.report(room, runs, growth))
        days += [{"growth": growth, "prices": k, "day": d, "worth": v} for k, r in runs.items() for d, v in enumerate(sc.by_day(r))]
        if growth == 1:
            keep(
                {k: {a: b.numpy() for a, b in r.items() if a in ("prices", "charging", "load", "earned", "queueing")} for k, r in runs.items() if "school" not in k},
                "exam_runs.pkl",
            )
            put(economics.who_gains(t, runs["agent"], runs["today"]), "who_gains")
            asked = runs["agent"]["prices"]
            note(
                "promise",
                **{
                    "dearest bill": float(((t.ordinary * asked).sum(1) / t.bill)[:, t.bill > 0].max()),
                    "above the law": int((asked > t.highest()[None, :, None] + 1e-4).sum()),
                    "largest jump": float(asked.flatten(0, 1).diff(dim=0).abs().quantile(0.99)),
                },
            )
            hours = [economics.by_hour(t, runs[k]).assign(prices=k).reset_index() for k in ("today", "best timetable (LP)", "agent")]
            put(pd.concat(hours), "price_parts")
            put(
                pd.DataFrame([{"prices": k, **economics.passed_on(t, runs[k])} for k in ("today", "one flat price", "tariff + fixed fee", "best timetable (LP)", "agent")]),
                "price_discrimination",
            )
    put(pd.concat(tables), "exam", 4)
    put(pd.DataFrame(days), "exam_days", 1)

    net, rows = jobs.net("agent graph 1"), []
    put(other_eyes(room, net), "forecast_worth", 1)
    best = torch.load(s.ARTIFACTS / "jobs" / "timetable final 1.0.pt")
    for growth in (1.0, 1.5):
        for i, d in enumerate(get("other_drivers.pkl")):
            now = t.live(t.today(room.marked), room.marked, growth, truth=d)
            for name, r in {"agent": room.mark(net, growth, truth=d), "best timetable (LP)": t.live(best, room.marked, growth, truth=d)}.items():
                rows.append(
                    {
                        "growth": growth,
                        "draw": i,
                        **twin.table(d),
                        "prices": name,
                        "gain": sc.worth(r) - sc.worth(now),
                        "margin": twin.summary(t, r, now)["margin gain"],
                        "drivers": twin.summary(t, r, now)["drivers gain"],
                        "crowded": twin.summary(t, r)["crowded hours"] - twin.summary(t, now)["crowded hours"],
                    }
                )
    put(pd.DataFrame(rows), "other_drivers", 4)

    rows = []
    for share in (0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 9.0):
        for patience in (0.0, 0.5, 1.0, 1.5, 2.0):
            if share == 1.0 or patience == 1.0:
                r = room.mark(net, 1.0, orders=Orders(promise=share, patience=patience))
                r = r | {"queueing": r["queueing"] / patience if patience else t.queueing(r["charging"], r["load"])}
                rows.append({"promise": share, "an hour of waiting": s.HOUR_OF_WAITING * patience, **twin.summary(t, r, t.live(t.today(room.marked), room.marked))})
    put(pd.DataFrame(rows), "orders")
    put(economics.alone_in_town(t, room.marked), "alone_in_town")
    put(economics.full_enough([1, 2, 3, 5, 8, 11, 15, 20, 30, 45, 60], 0.23), "crowding_line")


@step
def stress() -> None:
    """When would the graph be worth its place? More drivers who go next door, and zones that nobody has ever seen"""
    rows = []
    for name in [n for n in jobs.JOBS if n.startswith(("stress", "new zones"))]:
        rows.append(pd.read_csv(s.ARTIFACTS / "jobs" / f"{name}.csv"))
    put(pd.concat(rows), "graph_worth")


@step
def neighbours() -> None:
    """The street: two stations, two learning agents, and what the legal limit does to them"""
    numbers = json.loads((s.REPORTS / "numbers.json").read_text())["response"]
    t = get("twin.pkl")
    price = numbers["usual_price"]
    cost = float((t.ordinary * t.tariff[:, None]).sum() / t.ordinary.sum())
    st = street.measured(-numbers["after_an_hour"], price, cost)
    note(
        "street",
        slope=-numbers["after_an_hour"],
        price=price,
        react=st.react,
        between=st.between,
        cost=cost,
        competition=st.compete(),
        cartel=st.together(),
        inside=st.share(price, price) * 2,
    )
    if street.build() is not None:
        plays = {
            "no limit": {},
            "the legal limit": {"cap": cost + s.MOST_FEE},
            "a lower limit": {"cap": cost + 0.5},
            "a limit at today's fee": {"cap": price},
            "agents that live for the day": {"patience": 0.0},
        }
        put(pd.concat([street.play(st, sessions=100, workers=s.WORKERS, **kw).assign(world=k) for k, kw in plays.items()]), "street")
        put(street.revenge(st, workers=s.WORKERS), "street_revenge")
    prices = np.linspace(round(cost + 0.03, 2), 1.40, 16)
    level = st.share(price, price)
    ask = lambda p: st.share(p, price) / level
    rows = []
    for way in ("spanner", "thompson", "curious", "greedy"):
        missed = np.stack([learn.sell(way, ask, prices, cost, 60, 0.15, np.random.default_rng(k)) for k in range(400)])
        rows += [
            {"way": way, "day": d + 1, "missed": m, "low": a, "high": b}
            for d, (m, a, b) in enumerate(zip(missed.cumsum(1).mean(0), *np.quantile(missed.cumsum(1), [0.1, 0.9], axis=0)))
        ]
    put(pd.DataFrame(rows), "newcomer")


@step
def watch() -> None:
    """The alarm: drivers change overnight. Who notices, and what is it worth to be told?"""
    room, net = jobs.room(final=True), jobs.net("agent graph 1")
    calm = monitor.normal(net, room, list(range(1, 13)))
    days, rows = list(range(13, 30)), []
    for times in (1.0, 0.5, 1.5, 2.0):
        for listen in (False, True):
            rows.append(monitor.watch(net, room, days, 4, times, listen, calm).assign(times=times, listens=listen))
    put(pd.concat(rows), "alarm")
    starts = (3, 7, 12, 17, 21)
    rings = lambda level, drivers=None, change=None, times=1.0: [
        monitor.watch(net, room, list(range(a, a + 9)), change, times, False, level, drivers=drivers)["rang"] for a in starts
    ]
    quiet = [r.any() for r in rings(calm)]
    others = [r.any() for d in get("other_drivers.pkl")[:8] for r in rings(monitor.normal(net, room, list(range(1, 13)), drivers=d), d)]
    heard = {f"{times:g}": [int(r.iloc[3:].to_numpy().argmax()) + 1 if r.iloc[3:].any() else None for r in rings(calm, None, 3, times)] for times in (0.5, 0.7, 1.3, 1.5, 2.0)}
    note(
        "alarm",
        level=calm.level,
        noise=calm.noise,
        slack=calm.bell().slack,
        line=calm.bell().line,
        false_alarms=int(sum(quiet)),
        quiet_weeks=len(quiet),
        false_alarms_other_drivers=int(sum(others)),
        quiet_weeks_other_drivers=len(others),
        evenings_until_heard=heard,
    )


@step
def plan() -> None:
    """The plan of an A/B test, rehearsed in the practice city"""
    room, net = jobs.room(final=True), jobs.net("agent graph 1")
    t, days = room.world.twin, room.marked[:6]
    rows = []
    for growth in (1.0, 1.5):
        r = ab.rehearse(t, t.today(days), room.mark(net, growth)["prices"][:6], days, growth)
        rows.append({"growth": growth, "days": len(days), **r, "days needed": ab.days_needed(r["truth"], r["error"], len(days))})
    put(pd.DataFrame(rows), "ab_test", 2)


@step
def extras() -> None:
    """Two small looks: which zones get the most out of their piles (DEA), and single visits from a campus"""
    city, t = get("city.pkl"), get("twin.pkl")
    put(dea.zones(city, (t.ordinary.sum(0)).numpy()), "efficiency")
    v = data.visits()
    put(v[["stay", "charge", "kwh"]].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).reset_index().rename(columns={"index": "of the visits"}), "visits", 3)
    note("visits", visits=len(v), idle_share=float(1 - v["charge"].sum() / v["stay"].sum()), stay=float(v["stay"].median()), kwh=float(v["kwh"].median()))


@step
def evals() -> None:
    """The list that has to be green before these prices may leave the practice city"""
    from . import evals as e

    table = e.check()
    put(table, "evals")
    print(table.to_string(index=False))
    if not table["passed"].all():
        raise SystemExit(1)
