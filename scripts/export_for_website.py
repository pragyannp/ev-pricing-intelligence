"""Writes the small copy of the agent that plays on my website: python scripts/export_for_website.py <folder for the scripts> [<file for the comparison>]

The browser gets the weights of the network and what an average day looks like in every zone. No row of the original data goes with it.
With a second path it also writes what this program says in a few dozen cases, so that the copy can be compared with the original."""

from __future__ import annotations

import base64
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ev_pricing import settings as s
from ev_pricing import street
from ev_pricing.agent import Orders, drive
from ev_pricing.service import HOME, Desk


def short(x) -> list:
    """(hours, zones) as 16 bit integers, with a scale of its own for every zone, so that a small one keeps its details."""
    x = np.asarray(x, dtype=float)
    top = np.maximum(np.abs(x).max(0), 1e-9)
    return [long(top / 32000), base64.b64encode(np.round(x / top * 32000).astype("<i2").tobytes()).decode()]


def long(x) -> str:
    return base64.b64encode(np.asarray(x, dtype="<f4").tobytes()).decode()


def pairs(roads: torch.Tensor) -> dict:
    to, of = np.nonzero(roads.numpy())
    return {"to": to.tolist(), "of": of.tolist(), "w": np.round(roads.numpy()[to, of], 5).tolist()}


def packed(desk: Desk) -> dict:
    t, w, box = desk.twin, desk.world, np.load(HOME)
    x, y = np.cos(np.radians(22.6)) * desk.lon, desk.lat
    size = max(np.ptp(x), np.ptp(y))
    return {
        "n": t.n, "zone": desk.zones, "x": np.round((x - x.min()) / size, 4).tolist(), "y": np.round((y.max() - y) / size, 4).tolist(), "wide": round(float(np.ptp(x) / size), 4), "high": round(float(np.ptp(y) / size), 4),
        "piles": t.piles.int().tolist(), "station": np.round(box["station"]).astype(int).tolist(), "centre": np.asarray(desk.centre).tolist(), "tariff": list(s.TARIFF),
        "kw": long(t.kw), "usual": long(t.usual_price), "bill": long(t.bill), "facts": long(w.facts),
        "need": short(desk.need), "idle": short(desk.idle), "today": short(desk.today), "ordinary": short(t.ordinary), "plan": short(w.plan),
        "roads": pairs(w.roads), "flows": pairs(t.flows), "drivers": [t.drivers.react, t.drivers.late, t.drivers.wait, t.drivers.back, t.drivers.next_door],
        "shape": [desk.net.read.out_features, len(desk.net.talks)], "net": {k: long(v) for k, v in desk.net.state_dict().items() if not k.startswith(("judge", "spread"))},
        "law": {"fee": s.MOST_FEE, "least": s.LEAST_PRICE, "most": s.MOST_PRICE, "hour": s.HOUR_OF_WAITING, "crowded": s.CROWDED},
    }  # fmt: skip


def seller() -> dict:
    """The robot next door: the first of the hundred learnt sellers that asks a steady price, takes revenge when somebody undercuts it, and forgives."""
    n, table = json.loads((s.REPORTS / "numbers.json").read_text())["street"], pd.read_csv(s.REPORTS / "street_revenge.csv")
    st = street.measured(n["slope"], n["price"], n["cost"])
    table = table[table["then"].str.startswith("back")]
    one = int(table[table["steady"] & table["punishes"] & table["forgives"]]["session"].iloc[0])
    x = street.strategy(st, one)
    return {k: x[k] for k in ("now", "answers")} | {
        "prices": np.round(x["prices"], 4).tolist(),
        "react": st.react,
        "between": st.between,
        "outside": float(st.outside),
        "cost": st.cost,
        "competition": x["competition"],
        "cartel": x["cartel"],
        "number": one + 1,
    }


def cases(desk: Desk, many: int = 24) -> list[dict]:
    """Two average days in a row under the agent, for other orders, other drivers and more cars."""
    t, rng, out = desk.twin, np.random.default_rng(7), []
    ahead = torch.stack([desk.ordinary_forecast(h % 24) for h in range(48)])
    for i in range(many):
        growth, promise, patience, temper = (
            (1.0, 1.0, 1.0, 1.0) if i == 0 else (round(rng.uniform(0.9, 2), 2), round(rng.uniform(0.9, 1.1), 2), round(rng.uniform(0, 2), 2), round(rng.uniform(0.5, 2), 2))
        )
        needs, idle = desk.need.repeat(2, 1)[None] * growth, torch.minimum(desk.idle.repeat(2, 1)[None] * growth, t.piles)
        with torch.no_grad():
            r = drive(desk.net, desk.world, needs, idle, ahead[None] * growth, drivers=replace(t.drivers, react=t.drivers.react * temper), orders=Orders(promise, patience, temper))
        out.append(
            {
                "growth": growth,
                "promise": promise,
                "patience": patience,
                "temper": temper,
                **{k: np.round(r[k][0, 24:].numpy(), 5).tolist() for k in ("prices", "charging", "load")},
                "earned": float(r["earned"][0, 24:].sum()),
                "queueing": float(r["queueing"][0, 24:].sum()),
            }
        )
    return out


if __name__ == "__main__":
    folder, desk = Path(sys.argv[1]), Desk()
    text = (
        "/* tariffs-data.js: the trained pricing agent and an average day of 247 zones, written by scripts/export_for_website.py of the project */\nwindow.PNP_EV_DATA = "
        + json.dumps(packed(desk) | {"street": seller()}, separators=(",", ":"))
        + ";\n"
    )
    (folder / "tariffs-data.js").write_text(text, encoding="utf8", newline="\n")
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(cases(desk)), encoding="utf8")
    print(f"{len(text) / 1024:.0f} KB")
