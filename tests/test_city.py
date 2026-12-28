"""The practice city has to keep its promises before anybody learns in it."""

import numpy as np
import pytest
import torch

from ev_pricing import economics, twin
from ev_pricing import settings as s


def test_the_planted_reaction_is_found_again(town):
    assert town.drivers.react == pytest.approx(town.planted["react"], abs=0.25)


def test_with_todays_prices_the_city_does_what_it_really_did(town):
    t = town.twin
    days = list(range(2, 30))
    run = t.live(t.today(days), days)
    gap = (run["charging"] - t.charging0[days]).abs()
    assert float(gap.mean()) < 0.05 and float(gap.quantile(0.99) if gap.numel() < 1e7 else 0) < 1.5


def test_a_dearer_hour_loses_drivers_and_some_come_back_later(town):
    t = town.twin
    days = [20]
    base = t.today(days)
    dear = base.clone()
    dear[0, 10] += 0.3
    change = (t.live(dear, days)["charging"] - t.live(base, days)["charging"])[0].sum(1)
    assert change[10] < 0 and change[12:14].sum() > 0 and change[:10].abs().max() < 1e-4
    assert change.sum() < 0  # not everybody comes back


def test_waiting_follows_erlang():
    one = twin.erlang_wait(np.array([1.0]), np.array([0.5]), gives_up=1e9)[0]
    assert one == pytest.approx(1.0)  # a single server at half load: rho / (1 - rho)
    assert twin.erlang_wait(np.array([1.0]), np.array([0.998]))[0] < 1  # and nobody waits longer than a visit
    small, large = twin.erlang_wait(np.array([2, 40]), np.array([0.8, 0.8]))
    assert small > 10 * large  # small places are full much sooner


def test_nobody_charges_on_a_pile_that_does_not_exist(town):
    t = town.twin
    run = t.live(torch.full((24, t.n), 0.3), [20, 21], growth=3.0)
    assert float((run["charging"] / t.piles).max()) <= 1 + 1e-5


def test_the_parts_of_a_price_add_up_to_the_price(town):
    t = town.twin
    run = t.live(t.today([20, 21]), [20, 21])
    p = economics.parts(t, run)
    assert torch.allclose(sum(p.values()), run["prices"], atol=1e-5)
    assert float(p["crowding"].min()) >= 0


def test_cost_plus_passes_everything_on_and_a_flat_price_nothing(town):
    t = town.twin
    plus = t.live((t.tariff[:, None] + 0.2).expand(24, t.n), [20, 21])
    flat = t.live(torch.full((24, t.n), 0.9), [20, 21])
    cost_plus, one_price = economics.passed_on(t, plus), economics.passed_on(t, flat)
    assert cost_plus["passed on"] > 0.8 and cost_plus["spread of the margin"] < 0.1
    assert abs(one_price["passed on"]) < 0.01 and one_price["spread of the margin"] > cost_plus["spread of the margin"]


def test_the_law(town):
    high = town.twin.highest()
    assert float(high.max()) <= s.MOST_PRICE + 1e-6 and torch.all(high <= town.twin.tariff + s.MOST_FEE + 1e-6)
