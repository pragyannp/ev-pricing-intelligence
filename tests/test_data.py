import numpy as np

import small_data
from ev_pricing import data


def test_every_planted_mistake_is_in_the_log(town):
    rows = town.log.set_index("what was wrong")["rows"]
    assert rows.filter(like="24 hours").iloc[0] == 2 * 288  # the stuck counter
    assert rows.filter(like="none of them").iloc[0] == 288  # the silent one
    assert rows.filter(like="kW").iloc[0] == 30 * 288  # the zone that is too strong


def test_unsure_hours_are_marked_and_not_deleted(town):
    c = town.city
    assert c.charging.shape == (720, 36)
    assert c.unsure[5 * 24 : 7 * 24, small_data.STUCK].all() and c.unsure[9 * 24 : 10 * 24, small_data.SILENT].all()
    assert c.unsure.mean() < 0.01 and not np.isnan(c.charging).any()


def test_a_timetable_is_read_from_the_prices(town):
    assert (town.city.zones["timetable"].to_numpy(bool) == small_data.TIMETABLE).all()


def test_nothing_impossible_is_left(town):
    c = town.city
    assert (c.busy <= c.piles + 1e-9).all() and (c.charging <= c.busy + 1e-9).all() and c.kw.max() <= 60
    assert (c.links == c.links.T).all() and np.diag(c.links).sum() == 0


def test_visits(town):
    v = data.visits()
    assert len(v) > 60 and (v["charge"] <= v["stay"] + 1e-9).all()
