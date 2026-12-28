"""From four wide tables to one clean table of hours, with a log of every rule on the way."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from . import settings as s


@dataclass
class City:
    """The city hour by hour. Every table is hours x zones, and the zones are always in the same order."""

    zones: pd.DataFrame  # one row for each zone: piles, fast, area, lon, lat, centre, kw, timetable, today
    charging: np.ndarray  # piles that were charging, on average over the hour
    busy: np.ndarray  # piles that were taken, also by cars that were already full
    price: np.ndarray  # yuan per kWh
    unsure: np.ndarray  # True where a counter was stuck or silent
    links: np.ndarray  # 1 where two zones share a border
    km: np.ndarray  # distance between neighbours

    @property
    def piles(self) -> np.ndarray:
        return self.zones["piles"].to_numpy(float)

    @property
    def kw(self) -> np.ndarray:
        return self.zones["kw"].to_numpy(float)

    @property
    def days(self) -> int:
        return len(self.charging) // 24


def query(name: str) -> str:
    text = (s.SQL / name).read_text(encoding="utf8")
    return (
        text.replace("{raw}", s.RAW.as_posix()).replace("{frozen_hours}", str(s.FROZEN_HOURS)).replace("{silent_hours}", str(s.SILENT_HOURS)).replace("{most_kw}", str(s.MOST_KW))
    )


def open_city() -> duckdb.DuckDBPyConnection:
    db = duckdb.connect()
    db.execute("SET threads TO 4; SET preserve_insertion_order = true; SET enable_progress_bar = false")
    db.execute(query("00_open.sql"))
    return db


def first_look(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return db.execute(query("01_first_look.sql")).df()


def clean(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Clean the five-minute table inside the database and give back the log: one line for each rule."""
    db.execute(query("02_clean.sql"))
    n, many, above, stuck, silent = db.execute("SELECT count(*), sum(too_many::INT), sum(charging_above_busy::INT), sum(stuck::INT), sum(silent::INT) FROM marked").fetchone()
    strong, stuck_zones, silent_zones = db.execute(
        f"""SELECT (SELECT count(*) FROM power WHERE rated_kw > {s.MOST_KW}),
                   (SELECT count(DISTINCT zone) FROM marked WHERE stuck), (SELECT count(DISTINCT zone) FROM marked WHERE silent)"""
    ).fetchone()
    moving, said, both = db.execute(
        """SELECT count(*) FILTER (timetable), count(*) FILTER (said_timetable = 1), count(*) FILTER (timetable AND said_timetable = 1)
           FROM timetables JOIN zones USING (zone)"""
    ).fetchone()
    raw_kwh, kwh = db.execute("SELECT (SELECT sum(kwh) FROM panel), (SELECT sum(charging / 12 * kw) FROM clean)").fetchone()
    log = [
        ("More busy piles than the zone has", many, "Set to the number of piles", "A pile can't serve two cars", "Hardly anything"),
        (
            "More piles charging than busy",
            above,
            "Busy raised to the number that charge",
            "The two counters come from different sources, and a pile that charges is busy",
            "Crowding, slightly upwards",
        ),
        (
            f"The counter shows one number for {s.FROZEN_HOURS} hours",
            stuck,
            f"Marked as unsure, not used for learning ({stuck_zones} zones)",
            "Cars come and go, so the counter is stuck",
            "Forecasts would look too good",
        ),
        (
            f"Cars, but none of them charges for {s.SILENT_HOURS} hours",
            silent,
            f"Marked as unsure, not used for learning ({silent_zones} zones)",
            "The second counter is silent",
            "The response to prices",
        ),
        (
            f"More than {s.MOST_KW:.0f} kW for every car, all day",
            strong * db.execute("SELECT count(DISTINCT step) FROM panel").fetchone()[0],
            f"Capped at {s.MOST_KW:.0f} kW ({strong} zones)",
            "The kWh column isn't a meter. It is charging time times the rated power, up to 240 kW, and no car takes that for an hour",
            f"The energy falls by {1 - kwh / raw_kwh:.0%}, and the money with it",
        ),
        (
            "The label “time-based pricing” doesn't fit the prices",
            0,
            f"Read from the prices themselves: {moving} zones follow a timetable, {said} carry the label ({both} both)",
            "The label misses zones in which only some stations have a timetable",
            "Who counts as untouched",
        ),
        ("A true extreme: full zones, sudden jumps", 0, "Kept", "Crowding is what this project is about", "Nothing"),
    ]
    out = pd.DataFrame(log, columns=["what was wrong", "rows", "what was done", "why", "which result it could bend"])
    out.insert(2, "share", out["rows"] / n)
    return out


def load(db: duckdb.DuckDBPyConnection | None = None) -> City:
    """The clean city, hour by hour."""
    if db is None:
        db = open_city()
        clean(db)
    hours = db.execute("FROM hours ORDER BY hour, zone").df()
    zones = db.execute(
        """SELECT z.*, h.kw, t.timetable FROM zones z JOIN (SELECT zone, any_value(kw) AS kw FROM hours GROUP BY zone) h USING (zone)
           JOIN timetables t USING (zone) ORDER BY zone"""
    ).df()
    wide = lambda name: hours[name].to_numpy(float).reshape(-1, len(zones))
    price = wide("price")
    zones["today"] = price.mean(axis=0)
    links, km = graph_tables(zones["zone"].to_numpy())
    return City(zones, wide("charging"), wide("busy"), price, wide("unsure") > 0.5, links, km)


def graph_tables(order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Who borders on whom, and how far their centres are apart."""
    names = pd.read_csv(s.RAW / "adj.csv", index_col=0)
    links = names.to_numpy(float)
    km = pd.read_csv(s.RAW / "distance.csv", index_col=0).to_numpy(float)
    np.fill_diagonal(links, 0)
    place = {int(z): i for i, z in enumerate(names.columns)}
    pick = [place[int(z)] for z in order]
    return links[np.ix_(pick, pick)], km[np.ix_(pick, pick)]


def visits() -> pd.DataFrame:
    """Single visits from a campus in California: when the car came, when it was full, when it left."""
    raw = pd.read_excel(s.SESSIONS)
    when = {c: pd.to_datetime(raw[c], format="%a, %d %b %Y %H:%M:%S GMT", errors="coerce") for c in ("connectionTime", "disconnectTime", "doneChargingTime")}
    out = pd.DataFrame(when).rename(columns={"connectionTime": "came", "disconnectTime": "left", "doneChargingTime": "full"})
    out["kwh"] = pd.to_numeric(raw["kWhDelivered"], errors="coerce")
    out["stay"] = (out["left"] - out["came"]).dt.total_seconds() / 3600
    out["charge"] = (out["full"].clip(upper=out["left"]) - out["came"]).dt.total_seconds() / 3600
    return out[(out["kwh"] > 0.5) & (out["stay"].between(0.05, 72)) & out["charge"].between(0, 72)].reset_index(drop=True)
