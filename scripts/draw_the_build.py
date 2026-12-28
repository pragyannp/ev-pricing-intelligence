"""python scripts/draw_the_build.py : the two drawings of the README, how the three agents work together and how everything is built."""

from __future__ import annotations

from itertools import pairwise

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from ev_pricing import plots
from ev_pricing import settings as s
from ev_pricing.plots import BLUE, GOLD, GREEN, INK, RED, SOFT

GREY = "#b4b4c6"
LIGHT = {BLUE: "#e6e9fc", GOLD: "#fdf0cf", GREEN: "#dcf0eb", RED: "#fbe5df", GREY: "#f3f3f7"}


def box(ax, x, y, w, h, name, does, color, size=13.5) -> None:
    ax.add_patch(FancyBboxPatch((x - w / 2 + 0.08, y - h / 2 + 0.08), w - 0.16, h - 0.16, "round,pad=0.08,rounding_size=0.1", fc=LIGHT[color], ec=color, lw=1.5))
    ax.text(x, y + (0.13 * does.count("\n") + 0.19 if does else 0), name, ha="center", va="center", weight="semibold", size=size, color=INK)
    if does:
        ax.text(x, y - 0.2, does, ha="center", va="center", size=10.8, color=INK, linespacing=1.3)


def arrow(ax, a, b, words="", at=(0, 0), bend=0.0) -> None:
    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": SOFT, "lw": 1.5, "mutation_scale": 15, "connectionstyle": f"arc3,rad={bend}"})
    if words:
        ax.text((a[0] + b[0]) / 2 + at[0], (a[1] + b[1]) / 2 + at[1], words, ha="center", va="center", size=10.4, color=SOFT, linespacing=1.25)


def page(size, x, y):
    fig, ax = plt.subplots(figsize=size)
    ax.set(xlim=x, ylim=y)
    ax.axis("off")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    return fig, ax


def three_agents() -> None:
    fig, ax = page((10.4, 4.5), (0, 13), (0, 5.6))
    box(ax, 2.0, 4.35, 3.6, 1.75, "Demand agent", "forecasts the next six hours\nin all 247 zones", GOLD)
    box(ax, 6.5, 4.35, 3.8, 1.95, "Pricing agent", "a graph neural network,\none price for every zone\nand every hour", BLUE, 15)
    box(ax, 11.0, 4.35, 3.6, 1.75, "Law and promise", "no ordinary bill\nabove today's", RED)
    box(ax, 11.0, 1.15, 3.6, 1.55, "The city", "drivers stay, wait,\ngo next door or leave", GREY)
    box(ax, 4.2, 1.15, 4.2, 1.55, "Monitoring and learning agent", "measures every evening\nhow drivers react", GREEN)
    arrow(ax, (3.85, 4.35), (4.55, 4.35))
    arrow(ax, (8.45, 4.35), (9.15, 4.35), "a wish", (0, 0.26))
    arrow(ax, (11.0, 3.4), (11.0, 2.0), "a price", (0.62, 0))
    arrow(ax, (9.15, 1.15), (6.4, 1.15), "what came", (0, 0.28))
    arrow(ax, (4.9, 2.0), (6.0, 3.3), "how strongly\nthey react", (0.95, -0.1))
    arrow(ax, (3.3, 2.0), (2.2, 3.4), "the load", (-0.65, 0))
    plots.keep(fig, "0_three_agents")


def how_it_is_built() -> None:
    wide, high, step = 2.7, 1.15, 3.2
    rules, evals = (len(pd.read_csv(s.REPORTS / f"{name}.csv")) for name in ("cleaning_log", "evals"))
    boxes = [
        (0, 1, "The city's files", "247 zones, 30 days,\nevery five minutes", GREY),
        (1, 1, "SQL (DuckDB)", f"cleans and counts,\n{rules} rules in a log", GREY),
        (2, 1, "The practice city", "drivers calibrated on\n339 price switches", GOLD),
        (3, 1, "PyTorch", "forecasts, and trains\nthe pricing agent", BLUE),
        (3, 0, "The rivals", "linear programming,\nPPO, the brief's rule", GOLD),
        (2, 0, "Economics", "costs or market power,\na street in C++", GREEN),
        (1, 0, "Evals", f"{evals} before any price\nmay leave", RED),
        (0, 0, "Web service", "prices for the next hour,\nand an alarm", BLUE),
    ]  # fmt: skip
    fig, ax = page((10.4, 3.75), (-0.05, 3 * step + wide + 0.05), (-0.08, 3.03))
    middle = [(c * step + wide / 2, r * 1.8 + high / 2) for c, r, *_ in boxes]
    for (x, y), (_, _, name, does, color) in zip(middle, boxes, strict=True):
        box(ax, x, y, wide, high, name, does, color)
    for (x0, y0), (x1, y1) in pairwise(middle):
        side = (x1 > x0) - (x1 < x0)
        arrow(ax, (x0 + side * wide / 2, y0 - (not side) * high / 2), (x1 - side * wide / 2, y1 + (not side) * high / 2))
    plots.keep(fig, "0_how_it_is_built")


if __name__ == "__main__":
    plots.use()
    three_agents()
    how_it_is_built()
