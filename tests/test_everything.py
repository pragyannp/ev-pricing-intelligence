"""Every step of the program on the invented town, with very short trainings. The numbers mean nothing here, but every part has to fit the next one."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from ev_pricing import agent, api, evals, jobs, pipeline, service, street, timetable, twin
from ev_pricing import settings as s


@pytest.fixture(scope="module")
def whole(raw, tmp_path_factory):
    patch = pytest.MonkeyPatch()
    home = tmp_path_factory.mktemp("whole")
    patch.setattr(s, "ARTIFACTS", home / "artifacts"), patch.setattr(s, "REPORTS", home / "reports"), patch.setattr(s, "WORKERS", 1)
    patch.setattr(jobs, "BY_HAND", {"width": 8, "rounds": 1, "epochs": 2}), patch.setattr(jobs, "TRIES", [{"n_estimators": 20}, {"n_estimators": 10}])
    patch.setattr(jobs, "TURNS", {"tune": 3, "agent": 4, "ppo": 2}), patch.setattr(jobs, "AGENT", {"width": 8, "rounds": 1, "rate": 0.01, "batch": 2})
    few = re.compile(r"(demand tune (boosting|network)|tune) (?!0[01])\d\d|demand fold [12]|stress 0.6")
    patch.setattr(jobs, "JOBS", {k: v for k, v in jobs.JOBS.items() if not few.match(k)})
    play = street.play
    patch.setattr(street, "play", lambda st, **kw: play(st, **(kw | {"sessions": 2, "workers": 1})))
    revenge = street.revenge
    patch.setattr(street, "revenge", lambda st, **kw: revenge(st, sessions=2, workers=1))
    others, best = twin.other_drivers, timetable.best  # four other kinds of drivers instead of forty, and a third of the steps up the hill
    patch.setattr(twin, "other_drivers", lambda *given, **kw: others(*given, **kw)[:4])
    patch.setattr(timetable, "best", lambda *given, steps=40, **kw: best(*given, steps=max(4, steps // 3), **kw))
    for name in pipeline.STEPS:
        if name != "evals" and not (name == "extras" and not s.SESSIONS.exists()):
            pipeline.run(name)
    world = jobs.room(final=True).world
    path = service.pack(world, jobs.net("agent graph 1"), twin.station_size(world.twin.city), home / "agent.npz")
    yield {"home": home, "desk": service.Desk(path), "world": world, "net": jobs.net("agent graph 1")}
    patch.undo()


def test_every_report_is_there(whole):
    there = {p.stem for p in s.REPORTS.glob("*.csv")}
    assert {
        "exam",
        "exam_days",
        "forecast_folds",
        "forecast_exam",
        "agent_tuning",
        "learning_curves",
        "graph_worth",
        "alarm",
        "ab_test",
        "orders",
        "price_parts",
        "who_gains",
        "other_drivers",
        "forecast_worth",
        "street_revenge",
    } <= there
    exam = pd.read_csv(s.REPORTS / "exam.csv")
    assert {"today", "agent", "agent without graph", "agent (PPO)", "best timetable (LP)", "perfect foresight"} <= set(exam["prices"])
    assert not exam.drop(columns="prices").isna().all(axis=0).any()


def test_perfect_foresight_is_a_ceiling_for_the_timetable(whole):
    exam = pd.read_csv(s.REPORTS / "exam.csv").set_index(["growth", "prices"])["more than today"]
    for g in (1.0, 1.5, 2.0):
        assert exam[g, "perfect foresight"] >= exam[g, "best timetable (LP)"] - 1


def test_the_list_of_evals_can_be_read(whole):
    table = evals.check()
    assert len(table) == 16 and table["value"].notna().all()
    law = table[table["topic"] == "The law and the promise"]
    assert law["passed"].iloc[:2].all()  # even an agent that has hardly learnt anything can't break these


def test_the_packed_agent_is_the_same_agent(whole):
    desk, world, net = whole["desk"], whole["world"], whole["net"]
    t = world.twin
    needs, idle = desk.need[None], torch.minimum(desk.idle[None], t.piles)
    ahead = torch.stack([desk.ordinary_forecast(h) for h in range(24)])[None]
    with torch.no_grad():
        a, b = agent.drive(net, world, needs, idle, ahead), agent.drive(desk.net, desk.world, needs, idle, ahead)
    assert torch.allclose(a["prices"], b["prices"], atol=1e-4) and torch.allclose(a["queueing"], b["queueing"], atol=1e-2)


@pytest.fixture
def client(whole, monkeypatch):
    monkeypatch.setattr(api, "desk", lambda: whole["desk"])
    return TestClient(api.app)


def test_the_web_service_stays_within_the_law(client, whole):
    assert client.get("/health").json()["status"] == "ok"
    for hour in (0, 8, 23):
        answer = client.post("/prices", json={"hour": hour}).json()
        assert len(answer) == whole["world"].twin.n
        assert all(s.LEAST_PRICE - 1e-4 <= a["price"] <= min(a["electricity"] + s.MOST_FEE, s.MOST_PRICE) + 1e-4 for a in answer)


def test_the_web_service_refuses_what_it_should(client):
    ask = lambda **kw: client.post("/prices", json={"hour": 14, **kw}).status_code
    zone = client.get("/zones").json()[0]["zone"]
    assert ask(zones=[{"zone": zone}]) == 200
    assert ask(promise=1.2) == 422  # nobody loosens the promise over the web
    assert ask(zones=[{"zone": zone, "phone": "new"}]) == 422  # and nobody asks about a person
    assert ask(zones=[{"zone": 1}]) == 404 and ask(hour=24) == 422
    assert ask(zones=[{"zone": zone, "expected": [9, 0, 0, 0, 0, 0]}]) == 422


def test_the_same_price_for_everybody(client):
    a, b = (client.post("/prices", json={"hour": 18}).json() for _ in range(2))
    assert a == b


def test_who_has_spent_the_promise_gets_cheap_prices(client):
    zone = client.get("/zones").json()[0]
    spent = client.post("/prices", json={"hour": 12, "zones": [{"zone": zone["zone"], "spent": zone["bill_of_an_ordinary_day"]}]}).json()[0]
    assert spent["price"] == pytest.approx(s.LEAST_PRICE)


def test_learnt_sellers_take_revenge(whole):
    if street.build() is None:
        pytest.skip("no C++ compiler")
    table = pd.read_csv(s.REPORTS / "street_revenge.csv")
    assert table["session"].nunique() == 2 and set(table["then"]) == {"back to the old price", "both as they have learnt"}
    numbers = json.loads((s.REPORTS / "numbers.json").read_text(encoding="utf8"))["street"]
    x = street.strategy(street.measured(numbers["slope"], numbers["price"], numbers["cost"]), 0)
    assert len(x["answers"]) == len(x["partner"]) == 15**2 and np.isin(x["answers"], range(15)).all()
