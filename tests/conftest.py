from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import small_data
from ev_pricing import agent, data, school, settings, twin

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    """The files of the invented town, and everything that is built from them goes to a folder of its own."""
    folder = tmp_path_factory.mktemp("town")
    settings.RAW, settings.ARTIFACTS, settings.REPORTS = folder / "raw", folder / "artifacts", folder / "reports"
    settings.SESSIONS = settings.RAW / "acndata_sessions.json.xlsx"
    return small_data.write(settings.RAW)


@pytest.fixture(scope="session")
def town(raw):
    """Read, clean and measure."""
    db = data.open_city()
    log = data.clean(db)
    city = data.load(db)
    target, error = twin.fingerprint(city)
    drivers = twin.calibrate(city, target, error, copies=2)
    return SimpleNamespace(db=db, log=log, city=city, target=target, error=error, drivers=drivers, twin=twin.Twin(city, drivers), planted=raw)


@pytest.fixture(scope="session")
def pupil(town):
    """An agent after a short time at school."""
    room = school.enrol(town.twin, epochs=3, width=8)
    net, notes = agent.learn_through_the_model(room.world, room.practice, turns=60, batch=4, width=16, watch=lambda n: {"worth": school.worth(room.mark(n))})
    return SimpleNamespace(room=room, net=net, notes=notes)
