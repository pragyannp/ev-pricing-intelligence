"""python scripts/stages_for_website.py <engine/minis.js> : puts the project's numbers into the line `const EV = ...` of the website's small drawings."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ev_pricing import settings as s
from ev_pricing.ab_test import coin


def main() -> None:
    read = lambda name: pd.read_csv(s.REPORTS / f"{name}.csv")
    parts, others = read("price_parts"), read("other_drivers")
    today = parts[parts["prices"] == "today"].sort_values("hour")["price"]
    d = json.loads((s.REPORTS / "numbers.json").read_text(encoding="utf8"))["response"]["drivers"]
    stay = float(np.exp(-0.5 * d["react"]))
    ways = [round(100 * stay), round(100 * (1 - stay) * d["wait"]), round(100 * (1 - stay) * d["next_door"])]
    rows = []
    for growth in (1.0, 1.5):
        for name in ("best timetable (LP)", "agent"):
            g = others[(others["growth"] == growth) & (others["prices"] == name)]["gain"] / 1e3
            rows.append([growth, "timetable" if "LP" in name else "agent", *(round(float(v), 1) for v in (g.median(), g.quantile(0.05), g.quantile(0.95)))])
    toss = coin(6, 9, np.random.default_rng(s.SEED))
    ev = {
        "grid": [round(float(v), 3) for v in s.TARIFF],
        "today": [round(float(v), 3) for v in today],
        "ways": [*ways, 100 - sum(ways)],
        "others": rows,
        "coin": toss.astype(int).tolist(),
    }
    path = Path(sys.argv[1])
    new, n = re.subn(r"^const EV = .*;$", lambda _: f"const EV = {json.dumps(ev)};", path.read_text(encoding="utf-8"), flags=re.M)
    assert n == 1, "the line `const EV = ...` isn't there"
    path.write_text(new, encoding="utf-8", newline="")
    print("numbers written:", len(json.dumps(ev)))


if __name__ == "__main__":
    main()
