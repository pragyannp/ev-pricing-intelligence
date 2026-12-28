"""python scripts/slides_for_website.py <folder engine/figures> [names] : draws the moving pictures of the project's page from reports/, so that no number is typed by hand."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
B, R, G, K, PALE, SOFT, SUN, GREY = "#6474e5", "#e06a50", "#2b9b88", "#24244a", "#c9cbe0", "#56567a", "#ffd57e", "#cfd3e6"
END, MID, BOLD = 'text-anchor="end"', 'text-anchor="middle"', 'class="strong"'
PICTURES = {}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / f"{name}.csv")


def numbers(name: str) -> dict:
    return json.loads((ROOT / "reports" / "numbers.json").read_text(encoding="utf8"))[name]


def t(x, y, s, more="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" {more}>{s}</text>'


def shown(i, body) -> str:
    return f'<g class="light" style="--i:{i:g}">{body}</g>'


def bar(x, y, w, h, fill, i, cls="rise-up", more="") -> str:
    return f'<rect class="{cls}" style="--i:{i:g}" x="{x:.1f}" y="{y:.1f}" width="{max(w, 0.5):.1f}" height="{max(h, 0.5):.1f}" fill="{fill}" {more}/>'


def dot(x, y, r, fill, more="") -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:g}" fill="{fill}" {more}/>'


def line(x0, y0, x1, y1, color=K, w=1.6, more="") -> str:
    return f'<path d="M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}" stroke="{color}" stroke-width="{w}" fill="none" {more}/>'


def way(points) -> str:
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)


def drawn(points, color, w, i=0.0, more="") -> str:
    """A curve that is drawn from its beginning to its end."""
    return f'<path class="fl-draw" pathLength="1" style="--i:{i:g}" d="{way(points)}" stroke="{color}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" fill="none" {more}/>'


def area(up, low, color, i, alpha=0.17) -> str:
    return f'<path class="light" style="--i:{i:g}" d="{way(up + low[::-1])}Z" fill="{color}" fill-opacity="{alpha}"/>'


def picture(function):
    PICTURES[function.__name__] = function
    return function


def save(folder: Path, name: str, title: str, label: str, body: str, height: int = 400) -> None:
    (folder / f"slide-{name}.html").write_text(f'<h3>{title}</h3>\n<svg viewBox="0 0 560 {height}" role="img" aria-label="{label}">{body}</svg>\n', encoding="utf-8", newline="\n")


def stairs(X, Y, values) -> list:
    return [p for h, v in enumerate(values) for p in ((X(h), Y(v)), (X(h + 1), Y(v)))]


def clock(X, y, hours=(0, 6, 12, 18, 24)) -> str:
    return "".join(t(X(h), y, f"{h}:00" if h < 24 else "24:00", END if h == 24 else MID if h else "") for h in hours)


# ---- the map: 247 zones, drawn as short strokes with round ends, so that a page stays small


def city() -> dict:
    box = np.load(ROOT / "model" / "agent.npz")
    x, y = np.cos(np.radians(22.6)) * box["lon"], box["lat"]
    size = np.ptp(x)
    link = box["world_roads"] > 0
    return {"box": box, "x": (x - x.min()) / size, "y": (y.max() - y) / size, "link": link | link.T, "zone": box["zone"]}


def place(c, left=10, top=10, wide=540):
    return left + c["x"] * wide, top + c["y"] * wide


def dots(px, py, r, pick, color, more="") -> str:
    """All chosen dots of about one size in one path."""
    out = ""
    for size in np.unique(np.round(r[pick])):
        d = "".join(f"M{px[k]:.0f} {py[k]:.0f}h0" for k in np.flatnonzero(pick & (np.round(r) == size)))
        out += f'<path d="{d}" stroke="{color}" stroke-width="{2 * size:g}" stroke-linecap="round" fill="none" {more}/>'
    return out


def lines(px, py, link, color, w, more="") -> str:
    a, b = np.nonzero(np.triu(link, 1))
    return f'<path d="{"".join(f"M{px[i]:.0f} {py[i]:.0f}L{px[j]:.0f} {py[j]:.0f}" for i, j in zip(a, b))}" stroke="{color}" stroke-width="{w}" fill="none" {more}/>'


@picture
def talking(folder: Path) -> None:
    from ev_pricing.service import Desk

    c, hour = city(), 11
    d = Desk(ROOT / "model" / "agent.npz")
    change = (d.prices(hour)["price"] - d.today[hour]).numpy()
    px, py = place(c, 12, 6, 536)
    piles = c["box"]["piles"]
    r = 2.2 + np.sqrt(piles) / 4.2
    centre = np.flatnonzero(c["box"]["centre"] == 1)
    start = centre[np.argmax(c["link"][centre].sum(1))]
    near = c["link"][start].copy()
    near[start] = False
    second = (c["link"][near].any(0)) & ~near
    second[start] = False
    s = lines(px, py, c["link"], K, 0.8, 'stroke-opacity=".22"') + dots(px, py, r + 1, np.ones(len(px), bool), "#9b9cb8") + dots(px, py, r, np.ones(len(px), bool), "#eceaf3")
    only = np.zeros_like(c["link"])
    only[start], only[:, start] = c["link"][start], c["link"][:, start]
    two = np.zeros_like(c["link"])
    two[near] = c["link"][near]
    two |= two.T
    s += shown(0, dots(px, py, r + 5, np.arange(len(px)) == start, SUN) + dots(px, py, r + 1.5, np.arange(len(px)) == start, K))
    s += shown(2, lines(px, py, only, K, 2.4) + dots(px, py, r + 2, near, R)) + shown(4, lines(px, py, two & ~only, K, 1.3) + dots(px, py, r + 1.5, second, "#f0a996"))
    colours = [
        (change < -0.15, "#1f7a6b"),
        ((change >= -0.15) & (change < -0.03), "#7cc4b8"),
        ((change >= -0.03) & (change <= 0.03), "#dcdbe4"),
        ((change > 0.03) & (change <= 0.15), "#f0a996"),
        (change > 0.15, "#c9472b"),
    ]
    s += shown(
        6.5,
        "".join(dots(px, py, r + 0.6, m, color) for m, color in colours if m.any())
        + dots(px, py, r + 4, np.arange(len(px)) == start, K)
        + dots(px, py, r + 1.5, np.arange(len(px)) == start, SUN),
    )
    y = 6 + 536 * c["y"].max() + 34
    s += (
        shown(0.5, dot(18, y - 5, 6, SUN, f'stroke="{K}" stroke-width="2"') + t(30, y, "one zone"))
        + shown(2.5, dot(126, y - 5, 6, R) + t(138, y, "hears its neighbours"))
        + shown(4.5, dot(306, y - 5, 6, "#f0a996") + t(318, y, "and theirs"))
    )
    s += shown(7, dot(18, y + 21, 6, "#2b9b88") + t(30, y + 26, f"cheaper than today at {hour}:00") + dot(306, y + 21, 6, "#c9472b") + t(318, y + 26, "dearer"))
    save(
        folder,
        "talking",
        "Two rounds of talk, then every zone names its price",
        "A map of 247 zones of Shenzhen, joined to their neighbours. One zone listens to its neighbours, then to the neighbours of its neighbours. "
        f"At the end every zone has a colour: at {hour}:00 the agent is cheaper than today in {int((change < -0.03).sum())} zones and dearer in {int((change > 0.03).sum())}.",
        s,
        int(y + 40),
    )


@picture
def middle(folder: Path) -> None:
    c, table, moran = city(), read("centralities").set_index("zone"), read("moran").set_index("what")
    key = table.loc[c["zone"], "betweenness"].to_numpy()
    crowd = table.loc[c["zone"], "crowded"].to_numpy()
    px, py = place(c, 10, 2, 392)
    r = 1.8 + 9 * np.sqrt(key / key.max())
    full = crowd > np.quantile(crowd, 0.94)
    s = (
        lines(px, py, c["link"], K, 0.8, 'stroke-opacity=".25"')
        + dots(px, py, r, np.ones(len(px), bool), "#8d97e8", 'class="light" style="--i:0.5"')
        + shown(2.5, dots(px, py, np.full(len(px), 4.0), full, R))
    )
    s += t(424, 24, "large: many", BOLD) + t(424, 42, "shortest ways") + t(424, 58, "lead through it") + shown(2.5, dot(430, 82, 5, R) + t(442, 87, "often full", BOLD))
    top = 2 + 392 * c["y"].max() + 34
    s += t(8, top, "Do neighbours have anything in common? (Moran’s I)", BOLD)
    rows = [
        ("surprises, hour by hour", "surprises of the hour"),
        ("number of piles", "number of piles"),
        ("the mean load", "how full on average"),
        ("price", "price"),
        ("full at night or by day", "full at night or by day"),
    ]
    X = lambda v: 230 + (v + 0.13) * 830
    for k, (name, label) in enumerate(rows):
        y, m = top + 27 + 25 * k, moran.loc[name]
        out = m["moran"] > m["shuffled high"]
        s += (
            t(8, y + 5, label)
            + bar(X(m["shuffled low"]), y - 6, X(m["shuffled high"]) - X(m["shuffled low"]), 12, GREY, 3 + k * 0.6, "stretch")
            + shown(3 + 0.5 * k, dot(X(m["moran"]), y, 6, R if out else K) + t(X(m["moran"]) + 11, y + 5, f"{m['moran']:.2f}".replace("-", "−"), BOLD))
        )
    y = top + 27 + 25 * 5
    s += bar(230, y - 5, 26, 10, GREY, 5, "light") + t(262, y + 4, "what chance alone would give")
    save(
        folder,
        "middle",
        "Who is in the middle, and who is full?",
        "A map in which the size of a zone shows how many shortest ways lead through it. The fullest zones are marked, and most of them aren’t in the middle. Below, Moran’s I: "
        + ", ".join(f"{label} {moran.loc[n, 'moran']:.2f}" for n, label in rows)
        + ".",
        s,
        int(y + 18),
    )


@picture
def reaction(folder: Path) -> None:
    p, n = read("response_path"), numbers("response")
    X, Y = lambda m: 58 + (m + 60) / 240 * 488, lambda v: 40 - v * 240
    pts, up, low = (
        [(X(a), Y(b)) for a, b in zip(p["minutes"], p["estimate"])],
        [(X(a), Y(b + 1.96 * e)) for a, b, e in zip(p["minutes"], p["estimate"], p["error"])],
        [(X(a), Y(b - 1.96 * e)) for a, b, e in zip(p["minutes"], p["estimate"], p["error"])],
    )
    s = "".join(line(58, Y(v), 546, Y(v), K, 1, 'stroke-opacity=".15"') + t(50, Y(v) + 5, f"{10 * v:.0f}%".replace("-", "−"), END) for v in (0, -0.5, -1.0))
    s += line(X(0), 22, X(0), 330, R, 2, 'stroke-dasharray="5 6"') + t(X(0) + 8, 24, "the price goes up", BOLD + f' fill="{"#a8432e"}"')
    s += area(up, low, B, 3) + drawn(pts, B, 4, 0) + "".join(t(X(m), 352, lab, MID) for m, lab in ((-60, "one hour"), (0, "0"), (60, "1 h"), (120, "2 h"), (180, "3 h")))
    k = int(np.argmin(np.abs(p["minutes"] - 55)))
    s += shown(4, dot(*pts[k], 7, B, 'stroke="#fff" stroke-width="2.5"') + t(pts[k][0] + 6, pts[k][1] + 28, f"{10 * p['estimate'].iloc[k]:.0f}%".replace("-", "−"), 'class="big"'))
    s += shown(5, line(58, Y(n["placebo_mean"]) - 9, X(0) - 6, Y(n["placebo_mean"]) - 9, G, 3) + t(62, Y(0) - 17, "placebo: 0%", f'fill="{"#1f7a6b"}"'))
    save(
        folder,
        "reaction",
        "Cars that are charging, for every 10 fen more",
        "Minutes before and after a jump in the price on the horizontal axis. A few leave shortly before it. "
        f"An hour after it, {-10 * p['estimate'].iloc[k]:.0f} percent fewer cars charge for every 10 fen, and part of them come back later. "
        f"A placebo test at invented times shows {abs(10 * n['placebo_mean']):.1f} percent.",
        s,
        384,
    )


@picture
def schools(folder: Path) -> None:
    c, exam, g = read("learning_curves"), read("exam"), 1.5
    best = exam[(exam["growth"] == g) & (exam["prices"] == "best timetable (LP)")]["more than today"].iloc[0] / 1e3
    told = exam[(exam["growth"] == g) & (exam["prices"] == "best timetable, told the growth")]["more than today"].iloc[0] / 1e3
    a, b = (c[c["agent"] == n].sort_values("turn") for n in ("agent graph 1", "agent ppo 1"))
    col = f"gain {g}"
    top = max(a[col].max(), b[col].max(), told * 1e3) / 1e3 * 1.12
    low = min(best * 1.12, 0)
    X, Y = lambda v, d: 74 + v / d["turn"].max() * 368, lambda v: 340 - 322 * (v - low) / (top - low)
    step = 50 if top < 260 else 100
    s = "".join(
        line(74, Y(v), 442, Y(v), K, 1, 'stroke-opacity=".15"') + t(66, Y(v) + 5, f"{'−' if v < 0 else '+'}¥{abs(v)}k" if v else "today", END)
        for v in range(-step * int(-low // step), int(top) + 1, step)
    )
    s += line(74, Y(best), 442, Y(best), K, 2, 'stroke-dasharray="2 6" stroke-linecap="round"') + line(74, Y(told), 442, Y(told), G, 2, 'stroke-dasharray="7 6"')
    labels = [
        [Y(a[col].iloc[-1] / 1e3), "through the model", B],
        [Y(b[col].iloc[-1] / 1e3), "by trying (PPO)", R],
        [Y(best), "best timetable", K],
        [Y(told), "the same, warned", "#1f7a6b"],
    ]
    labels.sort()
    for k in range(1, 4):
        labels[k][0] = max(labels[k][0], labels[k - 1][0] + 19)
    s += "".join(t(449, y + 5, name, f'fill="{color}" font-weight="700" font-size="12.5"') for y, name, color in labels)
    s += drawn([(X(v, b), Y(w / 1e3)) for v, w in zip(b["turn"], b[col])], R, 4, 1.5) + drawn([(X(v, a), Y(w / 1e3)) for v, w in zip(a["turn"], a[col])], B, 4.5, 0)
    s += t(74, 364, "first lessons") + t(442, 364, "last lessons", END)
    save(
        folder,
        "schools",
        "Better than today, with half as many cars again",
        "Gain over today's prices in thousand yuan a day while the agent learns. "
        f"Learning through the model ends at {a[col].iloc[-1] / 1e3:.0f}, trying ends at {b[col].iloc[-1] / 1e3:.0f}. "
        f"The best timetable made for today's demand reaches {best:.0f}, and one that was told about the growth {told:.0f}.",
        s,
        376,
    )


@picture
def purse(folder: Path) -> None:
    p = read("price_parts")
    a, b = (p[p["prices"] == n].sort_values("hour")["price"].to_numpy() for n in ("agent", "today"))
    X, Y = lambda h: 52 + h * 20.6, lambda v: 316 - 200 * (v - 0.2)
    s = "".join(line(52, Y(v), 546, Y(v), K, 1, 'stroke-opacity=".15"') + t(44, Y(v) + 5, f"¥{v:.2f}", END) for v in (0.4, 0.8, 1.2))
    for h in range(24):
        up = a[h] > b[h]
        s += bar(X(h) + 1.5, Y(max(a[h], b[h])), 17.6, 200 * abs(a[h] - b[h]), R if up else G, 0.35 * h, "light")
    s += f'<path d="{way(stairs(X, Y, b))}" stroke="{K}" stroke-width="2" stroke-dasharray="5 5" fill="none"/>' + drawn(stairs(X, Y, a), B, 4.5, 1) + clock(X, 340)
    s += (
        dot(58, 366, 6, R)
        + t(70, 371, "takes")
        + dot(140, 366, 6, G)
        + t(152, 371, "gives back")
        + line(248, 366, 274, 366, B, 4.5)
        + t(281, 371, "my agent")
        + line(366, 366, 392, 366, K, 2, 'stroke-dasharray="5 5"')
        + t(399, 371, "today")
    )
    save(
        folder,
        "purse",
        "What one hour takes, another one has to give back",
        "The mean price of the agent by hour against today's price. " + ", ".join(f"{h} o'clock {a[h]:.2f} instead of {b[h]:.2f}" for h in (3, 8, 11, 13, 16, 21)) + " yuan.",
        s,
        384,
    )


@picture
def priceparts(folder: Path) -> None:
    p = read("price_parts")
    a = p[p["prices"] == "agent"].sort_values("hour")
    X, Y = lambda h: 52 + h * 20.6, lambda v: 322 - 205 * v
    s = "".join(line(52, Y(v), 546, Y(v), K, 1, 'stroke-opacity=".15"') + t(44, Y(v) + 5, f"¥{v:.1f}" if v else "¥0", END) for v in (0, 0.5, 1.0, 1.5))
    for h, r in enumerate(a.itertuples()):
        cost, crowd, price = r.electricity, r.crowding, r.price
        shown_cost = min(cost, price)
        s += bar(X(h) + 1.5, Y(shown_cost), 17.6, 205 * shown_cost, GREY, 0.08 * h)
        if crowd > 0.004:
            s += shown(2.4, f'<rect x="{X(h) + 1.5:.1f}" y="{Y(cost + crowd):.1f}" width="17.6" height="{205 * crowd:.1f}" fill="{R}"/>')
        rest = price - cost - crowd
        if rest > 0.004:
            s += shown(3.8, f'<rect x="{X(h) + 1.5:.1f}" y="{Y(price):.1f}" width="17.6" height="{205 * rest:.1f}" fill="{B}"/>')
        if price < cost:
            s += shown(
                5,
                f'<rect x="{X(h) + 1.5:.1f}" y="{Y(cost):.1f}" width="17.6" height="{205 * (cost - price):.1f}" fill="none" stroke="{SOFT}" stroke-width="1.4" stroke-dasharray="3 3"/>',
            )
    s += (
        clock(X, 344)
        + dot(58, 370, 6, GREY)
        + t(70, 375, "electricity")
        + dot(160, 370, 6, R)
        + t(172, 375, "crowding")
        + dot(252, 370, 6, B)
        + t(264, 375, "the rest")
        + f'<rect x="338" y="364" width="13" height="12" fill="none" stroke="{SOFT}" stroke-width="1.4" stroke-dasharray="3 3"/>'
        + t(357, 375, "sold below its cost")
    )
    save(
        folder,
        "priceparts",
        "The agent’s price, taken apart hour by hour",
        "The mean price of every hour, split into electricity, crowding and the rest. At 3 o'clock electricity costs "
        + f"{a['electricity'].iloc[3]:.2f}, crowding {a['crowding'].iloc[3]:.2f} and the rest is {a['the rest'].iloc[3]:.2f} yuan. "
        f"At 15 o'clock electricity alone costs {a['electricity'].iloc[15]:.2f}, and the price is {a['price'].iloc[15]:.2f}.",
        s,
        388,
    )


@picture
def revenge(folder: Path) -> None:
    d, st = read("street_revenge"), numbers("street")
    d = d[d["steady"]]
    path = lambda then: np.array([[float(v) for v in p.split()] for p in d[d["then"].str.startswith(then)]["path"]])[:, :13]
    both = path("both")
    before = both[:, 0].mean()
    lo, hi = st["competition"] - 0.07, st["cartel"] + 0.05
    X, Y = lambda k: 58 + (k + 1) * 34.5, lambda v: 330 - 306 * (v - lo) / (hi - lo)
    s = line(58, Y(st["cartel"]), 546, Y(st["cartel"]), R, 2, 'stroke-dasharray="7 6"') + t(
        546, Y(st["cartel"]) - 9, f"a cartel, ¥{st['cartel']:.2f}", END + ' fill="#a8432e" font-weight="700"'
    )
    s += line(58, Y(st["competition"]), 546, Y(st["competition"]), G, 2, 'stroke-dasharray="7 6"') + t(
        546, Y(st["competition"]) + 20, f"honest competition, ¥{st['competition']:.2f}", END + ' fill="#1f7a6b" font-weight="700"'
    )
    for k in range(0, len(both), max(1, len(both) // 14)):
        s += shown(
            3.5, f'<path d="{way([(X(-1), Y(both[k, 0]))] + [(X(i), Y(v)) for i, v in enumerate(both[k])])}" stroke="{B}" stroke-width="1.3" stroke-opacity=".28" fill="none"/>'
        )
    mean = both.mean(0)
    s += drawn([(X(-1), Y(before))] + [(X(i), Y(v)) for i, v in enumerate(mean)], B, 5, 0.3)
    cut = d["undercut"].mean()
    s += shown(
        1.6,
        line(X(1), 20, X(1), 326, SOFT, 1.4, 'stroke-dasharray="3 5"')
        + dot(X(1), Y(cut), 7, SUN, f'stroke="{K}" stroke-width="2"')
        + t(X(1) - 13, Y(cut) + 5, "undercut!", BOLD + " " + END),
    )
    s += (
        t(X(0), 352, "peace", MID)
        + "".join(t(X(k), 352, f"{k - 1}", MID) for k in (3, 6, 9, 12))
        + t(X(4.5), 352, "weeks later", MID)
        + shown(4, t(X(9.6), Y(mean[-1]) - 9, "and peace again", BOLD + " " + MID))
    )
    save(
        folder,
        "revenge",
        "What a learnt seller does after a price cut",
        f"The mean price of learnt sellers. In peace they ask {before:.2f} yuan, between competition at {st['competition']:.2f} and a cartel at {st['cartel']:.2f}. "
        f"After somebody undercuts them they fall to {mean[2:7].min():.2f} on average, and later they come back to {mean[-3:].mean():.2f}.",
        s,
        364,
    )


@picture
def newprice(folder: Path) -> None:
    d = read("newcomer")
    names = {
        "greedy": ("trust the first days", "#9b9cb8"),
        "curious": ("sometimes try at random", SUN),
        "spanner": ("spanner first, then trust", G),
        "thompson": ("Thompson sampling", B),
    }
    top = d["missed"].max() * 1.06
    X, Y = lambda v: 46 + v / 60 * 330, lambda v: 330 - 312 * v / top
    s = "".join(line(46, Y(v), 376, Y(v), K, 1, 'stroke-opacity=".15"') + t(38, Y(v) + 5, f"{v}", END) for v in range(0, int(top) + 1, 5 if top > 12 else 2))
    ends = []
    for k, (way_, (name, color)) in enumerate(names.items()):
        p = d[d["way"] == way_].sort_values("day")
        pts = [(X(0), Y(0))] + [(X(a), Y(b)) for a, b in zip(p["day"], p["missed"])]
        if way_ == "thompson":
            s += area([(X(a), Y(b)) for a, b in zip(p["day"], p["high"].clip(upper=top))], [(X(a), Y(b)) for a, b in zip(p["day"], p["low"])], color, 3.5, 0.13)
        s += drawn(pts, color, 4.5 if way_ == "thompson" else 3.5, 0.6 * k)
        ends.append([pts[-1][1], f"{p['missed'].iloc[-1]:.1f}", name, color])
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 42)
    s += "".join(shown(2 + 0.4 * k, t(388, y + 2, v, 'class="big"') + t(388, y + 18, name, 'font-size="13"')) for k, (y, v, name, _) in enumerate(ends))
    s += t(46, 352, "day 1") + t(376, 352, "day 60", END)
    save(
        folder,
        "newprice",
        "Days of margin lost while looking for the price",
        "Days of margin that a new station loses in sixty days while it looks for its price: " + ", ".join(f"{name} {v}" for _, v, name, _ in ends) + ".",
        s,
        364,
    )


@picture
def bell(folder: Path) -> None:
    d, n = read("alarm"), numbers("alarm")
    d = d[(d["times"] == 2.0) & d["listens"]].sort_values("day")
    X, Y = lambda v: 52 + (v + 0.5) * 494 / len(d), lambda v: 322 - 300 * v / 2.9
    s = "".join(line(52, Y(v), 546, Y(v), K, 1, 'stroke-opacity=".15"') + t(44, Y(v) + 5, f"× {v}" if v else "0", END) for v in (0, 1, 2))
    seen = [(X(a), Y(min(b / n["level"], 2.85))) for a, b in zip(d["day"], d["seen"])]
    rang = d[d["rang"]]["day"].min()
    s += f'<rect x="{X(3.5):.1f}" y="16" width="{546 - X(3.5):.1f}" height="306" fill="{R}" fill-opacity=".08"/>' + t(
        X(3.5) + 8, 314, "from here on, drivers react twice as strongly", f'fill="{"#a8432e"}" font-weight="700"'
    )
    s += drawn(seen, "#d99a1e", 2.6, 0) + "".join(shown(0.4 * k, dot(x, y, 4.5, "#d99a1e")) for k, (x, y) in enumerate(seen))
    s += drawn([p for a, b in list(zip(d["day"], d["told"]))[:-1] for p in ((X(a + 0.5), Y(b)), (X(min(a + 1.5, len(d) - 0.5)), Y(b)))], B, 4.5, 1)
    k = int(rang)
    s += shown(
        4,
        f'<circle cx="{seen[k][0]:.1f}" cy="{seen[k][1]:.1f}" r="13" fill="none" stroke="{K}" stroke-width="2.5"/>'
        + t(seen[k][0] - 18, seen[k][1] - 16, "the alarm", BOLD + " " + END),
    )
    s += (
        t(X(0), 344, "day 1", MID)
        + t(X(len(d) - 1), 344, f"day {len(d)}", END)
        + dot(58, 368, 5, "#d99a1e")
        + t(69, 373, "measured every evening")
        + line(262, 368, 288, 368, B, 4.5)
        + t(296, 373, "what the agent is told")
    )
    save(
        folder,
        "bell",
        "The evening routine of the third agent",
        "Every evening the reaction of the drivers is measured. After four quiet days they react twice as strongly. "
        f"The alarm rings on evening {k + 1 - 4} after the change, and the agent is told a new value, which ends at {d['told'].iloc[-1]:.1f} times the old one.",
        s,
        384,
    )


if __name__ == "__main__":
    for name in sys.argv[2:] or PICTURES:
        PICTURES[name](Path(sys.argv[1]))
        print(name, (Path(sys.argv[1]) / f"slide-{name}.html").stat().st_size)
