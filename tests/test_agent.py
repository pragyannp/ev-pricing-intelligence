import numpy as np
import torch

from ev_pricing import ab_test, agent, monitor, school
from ev_pricing import settings as s


def test_the_agent_learns_something(pupil):
    assert pupil.notes[-1]["worth"] > pupil.notes[0]["worth"]


def test_nobody_gets_past_the_law_and_the_promise(pupil):
    """Not even an agent that wants the highest price at every hour, or the lowest."""
    room, t = pupil.room, pupil.room.world.twin
    for wish in (9.0, -9.0):
        greedy = lambda seen, roads, wish=wish: (torch.full(seen.shape[:-1], wish), torch.zeros(seen.shape[:-1]))
        for share in (0.9, 1.0):
            run = school.live_run(greedy, room.world, room.marked, room.forecasts, orders=agent.Orders(promise=share))
            bill = (t.ordinary * run["prices"]).sum(1)
            assert torch.all(bill <= torch.maximum(share * t.bill, (t.ordinary * s.LEAST_PRICE).sum(0)) * 1.001 + 1e-2)
            assert torch.all(run["prices"] <= t.highest()[None, :, None] + 1e-6) and torch.all(run["prices"] >= s.LEAST_PRICE - 1e-6)


def test_trying_works_as_well(pupil):
    net, notes = agent.learn_by_trying(pupil.room.world, pupil.room.practice, turns=2, batch=2, width=8, watch=lambda n: {})
    assert np.isfinite(notes[-1]["reward"]) and all(torch.isfinite(p).all() for p in net.parameters())


def test_without_the_graph_a_zone_only_looks_at_itself(pupil):
    room = pupil.room
    net = agent.Pricer(16, 2, graph=False)
    seen = torch.randn(1, room.world.twin.n, len(agent.SEES))
    other = seen.clone()
    other[0, 7] += 1
    same = lambda g: torch.nonzero((net(seen, g)[0] - net(other, g)[0]).abs()[0] > 1e-6).ravel().tolist()
    assert same(room.world.roads) == [7]
    net.graph = True
    with torch.no_grad():
        net.act.weight.normal_()
    assert set(same(room.world.roads)) > {7}


def test_the_alarm_rings_after_a_change(pupil):
    room = pupil.room
    calm = monitor.normal(pupil.net, room, list(range(1, 9)))
    days = list(range(9, 22))
    quiet = monitor.watch(pupil.net, room, days, None, 1.0, True, calm)
    change = monitor.watch(pupil.net, room, days, 4, 2.5, True, calm)
    assert change["rang"].iloc[4:].any() and change["rang"].sum() > quiet["rang"].sum()
    assert change["told"].iloc[-1] > 1.3


def test_the_coin_is_fair_and_the_reading_right():
    rng = np.random.default_rng(0)
    toss = ab_test.coin(20, 50, rng)
    assert (toss.sum(0) == 10).all()
    value = 3.0 * toss + rng.normal(size=50) * 5 + rng.normal(size=(20, 50))
    effect, error = ab_test.read_out(value, toss)
    assert abs(effect - 3) < 3 * error < 1
