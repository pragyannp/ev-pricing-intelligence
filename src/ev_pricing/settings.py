"""All settings that are used in more than one place, with where they come from."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

HOME = Path(os.environ.get("EV_HOME", Path(__file__).resolve().parents[2]))
RAW = Path(os.environ.get("EV_DATA", HOME / "data" / "raw"))  # the folder with occupancy.csv, price.csv and so on
SESSIONS = Path(os.environ.get("EV_SESSIONS", RAW / "acndata_sessions.json.xlsx"))  # single visits, from a campus in California
REPORTS = Path(os.environ.get("EV_REPORTS", HOME / "reports"))
ARTIFACTS = Path(os.environ.get("EV_ARTIFACTS", HOME / "artifacts"))
SQL = Path(__file__).resolve().parents[2] / "sql"
SEED = 7
WORKERS = int(os.environ.get("EV_WORKERS", 1))  # how many long trainings run side by side
THREADS = int(os.environ.get("EV_THREADS", 2))  # and how many cores each of them takes

# The thirty days, 19 June (a Sunday) to 18 July 2022, are cut once and in the order of time.
LEARN = range(0, 16)  # the models learn
STOP = range(16, 20)  # they are told when to stop
SET = range(20, 23)  # settings and limits are chosen
EXAM = range(23, 30)  # one whole week that nobody has seen

# Cleaning
FROZEN_HOURS, SILENT_HOURS = 24, 6
MOST_KW = 60.0  # an ordinary car of 2022 doesn't take more than this on average over a visit (my assumption)

# What electricity cost a charging station in Shenzhen in July 2022, yuan per kWh, by the clock of the grid.
# The hours are from the city's notice of January 2022, the four prices from the press of July 2022. The cheapest
# stations in the data charge almost exactly these prices, which is how I know that they are about right.
VALLEY, FLAT, PEAK, SHARP = 0.2629, 0.7201, 1.0831, 1.3470
TARIFF = np.full(24, FLAT)
TARIFF[:8], TARIFF[[10, 14, 17, 18]], TARIFF[[11, 15, 16]] = VALLEY, PEAK, SHARP
MOST_FEE = 0.80  # the legal limit of the service fee on top of the tariff, in force since July 2018
LEAST_PRICE, MOST_PRICE = 0.25, 1.47  # the agent never asks for a price that Shenzhen hasn't seen

# What waiting costs (my assumption, and the visitor of the page can change it)
HOUR_OF_WAITING = 40.0  # yuan
CROWDED = 0.80  # the line of the brief
