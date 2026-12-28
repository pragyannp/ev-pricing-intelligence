import numpy as np
import pandas as pd
import pytest
import torch

from ev_pricing import dea, demand, graph, learn, street, timetable
from ev_pricing import settings as s


def test_every_rival_keeps_the_promise(town):
    t = town.twin
    for prices in (timetable.flat(t), timetable.follow_the_grid(t), timetable.best(t, [20, 21], steps=4).prices):
        assert torch.all((t.ordinary * prices).sum(0) <= t.bill * 1.0001 + 1e-3)
        assert torch.all(prices >= s.LEAST_PRICE - 1e-6) and torch.all(prices <= t.highest()[:, None] + 1e-6)


def test_linear_programming_only_gets_better(town):
    found = timetable.best(town.twin, [20, 21], steps=6)
    start = float(timetable.value(town.twin, timetable.flat(town.twin), [20, 21]))
    assert found.history == sorted(found.history) and found.value > start
    assert (found.promise >= -1e-6).all()  # a looser promise can't hurt the operator


def test_a_spanner_mixes_every_other_point():
    x = np.vander(np.linspace(-1, 1, 21), 3, increasing=True)
    chosen = learn.spanner(x)
    weights = np.linalg.solve(x[chosen].T, x.T)
    assert np.abs(weights).max() <= 1.06


def test_thompson_learns_the_right_price():
    prices = np.linspace(0.6, 1.4, 15)
    ask = lambda p: 1.6 - p
    missed = np.mean([learn.sell("thompson", ask, prices, 0.5, 80, 0.05, np.random.default_rng(k)) for k in range(20)], 0)
    assert missed[-20:].mean() < 0.02 < missed[:5].mean()


def test_the_alarm_forgives_noise_and_hears_a_change():
    rng = np.random.default_rng(1)
    calm, loud = learn.Alarm(), learn.Alarm()
    assert not any(calm.ring(v) for v in rng.normal(size=40))
    assert any(loud.ring(v) for v in rng.normal(2.0, 1, size=8))


def test_efficiency_of_a_case_done_by_hand():
    x, y = np.array([[2.0], [4.0], [8.0]]), np.array([[2.0], [2.0], [8.0]])
    assert dea.efficiency(x, y) == pytest.approx([1, 0.5, 1])


def test_the_forecast_table_does_not_see_the_future(town):
    x = demand.Series.of(town.city, town.twin.needs.numpy())
    a, _, _ = demand.table(x, np.array([300]), 3)
    x.load[301:] = 99
    b, _, _ = demand.table(x, np.array([300]), 3)
    assert np.allclose(a, b)


def test_the_networks_do_not_see_the_future(town):
    x = demand.Series.of(town.city, town.twin.needs.numpy())
    a = demand.pack(x, np.array([300]))
    x.load[301:] = 99
    b = demand.pack(x, np.array([300]))
    assert all(torch.equal(v, w) for v, w in zip(a[:5], b[:5]))


def test_the_middle_of_a_chessboard_is_in_the_middle(town):
    c = graph.centralities(town.city)
    assert c["degree"].max() == 4 and c.loc[c["closeness"].idxmax(), "degree"] == 4
    assert len(graph.quarters(town.city)) == 36


def test_neighbours_that_copy_each_other_are_noticed(town):
    x = demand.Series.of(town.city, town.twin.needs.numpy())
    rng = np.random.default_rng(0)
    e = rng.normal(size=(200, 36))
    assert abs(graph.moran(e, x.roads, draws=20)["moran"]) < 0.1
    assert graph.moran(e + 2 * e @ x.roads.T, x.roads, draws=20)["moran"] > 0.2


def test_the_street():
    st = street.measured(0.9, 0.86, 0.62)
    assert st.compete() == pytest.approx(0.86, abs=1e-3) and st.together() > 1.0
    if street.build() is None:
        pytest.skip("no C++ compiler")
    played = street.play(st, sessions=4, workers=2)
    assert isinstance(played, pd.DataFrame) and played["collusion"].between(0, 1.05).all()
