"""One plain look for every chart: white ground, one typeface, thin lines, and colour only where it means something."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.isotonic import IsotonicRegression

from . import settings

INK, SOFT, FAINT, GRID = "#24244a", "#56567a", "#a3a3b9", "#e9e9f0"
BLUE, RED, GREEN, GOLD = "#6474e5", "#e06a50", "#2b9b88", "#b98a1f"  # checked for colour-blind readers, in this order
PALE = {BLUE: "#d5ddff", RED: "#ffd9c7", GREEN: "#d8efe4", GOLD: "#fff0c8", FAINT: "#ececf2"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#d5ddff", "#9aa6f0", "#6474e5", "#3a45a0", "#24244a"])
FIGURES = settings.REPORTS / "figures"


def use() -> None:
    for font in (Path(__file__).parent / "assets").glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    mpl.rcParams.update(
        {
            "font.family": "Archivo",
            "font.size": 11,
            "mathtext.fontset": "cm",
            "text.color": INK,
            "axes.labelcolor": SOFT,
            "axes.edgecolor": FAINT,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "axes.titlesize": 11.5,
            "axes.titleweight": 600,
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": 10.5,
            "legend.labelcolor": INK,
            "axes.prop_cycle": mpl.cycler(color=[BLUE, RED, GREEN, GOLD]),
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
            "figure.constrained_layout.use": False,
        }
    )


def figure(
    title: str,
    subtitle: str = "",
    size: tuple[float, float] = (9.5, 5.2),
    rows: int = 1,
    cols: int = 1,
    panel_titles: bool = False,
    **options,
):
    """A figure whose title says what it shows. Returns the figure and its axes."""
    fig, axes = plt.subplots(rows, cols, figsize=size, **options)
    lines = 1 + title.count("\n")
    height = size[1]
    top = height - 0.12
    fig.text(0.0, top / height, title, fontsize=16, fontweight=600, va="top", ha="left", linespacing=1.15)
    used = 0.12 + 0.29 * lines
    if subtitle:
        fig.text(
            0.0,
            (height - used - 0.06) / height,
            subtitle,
            fontsize=11,
            color=SOFT,
            va="top",
            ha="left",
            linespacing=1.35,
        )
        used += 0.06 + 0.23 * (1 + subtitle.count("\n"))
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=(height - used - (0.52 if panel_titles else 0.28)) / height,
        bottom=0.62 / height,
        wspace=0.28,
        hspace=0.45,
    )
    return fig, axes


def keep(fig, name: str) -> None:
    """Save the chart for the README and the website."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.18)


def bare(ax, x: bool = False, y: bool = False) -> None:
    """Take away the axis lines and grids that aren't needed."""
    ax.grid(False)
    ax.grid(True, axis="x" if x else "y") if x != y else None
    ax.spines[["left", "bottom"]].set_visible(False)


def bars(ax, names, values, colours=BLUE, labels=None, height: float = 0.56) -> None:
    """Horizontal bars with the number at the tip."""
    place = np.arange(len(names))[::-1]
    ax.barh(place, values, height=height, color=colours)
    ax.set_yticks(place, names)
    for p, v, text in zip(place, values, labels or [f"{v:,.0f}" for v in values], strict=True):
        ax.annotate(text, (v, p), xytext=(6, 0), textcoords="offset points", va="center", fontsize=11, fontweight=600)
    bare(ax)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)


def forest(ax, effects, colours=None, show=None) -> None:
    """Estimates as dots with their 95% ranges, one line each. An effect has a name, an estimate, a low and a high."""
    show = show or (lambda e: f"{e.estimate:+.2f}")
    for i, e in enumerate(effects):
        p, c = len(effects) - 1 - i, colours[i] if colours else BLUE
        ax.plot([e.low, e.high], [p, p], color=c, lw=2)
        ax.plot(e.estimate, p, "o", ms=9, color=c, mec="white", mew=1.6)
        ax.annotate(
            show(e),
            (e.high, p),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=11,
            fontweight=600,
            bbox={"fc": "white", "ec": "none", "pad": 1.5},
        )
    ax.axvline(0, color=FAINT, lw=1)
    ax.set_yticks(range(len(effects))[::-1], [e.name for e in effects])
    ax.set_ylim(-0.6, len(effects) - 0.4)
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)
    bare(ax, x=True)


def heat(
    ax,
    table,
    show: str = "{:.0f}",
    low: float | None = None,
    high: float | None = None,
    colours=BLUES,
    size: float = 10,
) -> None:
    """A table whose cells are darker where the number is larger."""
    v = np.asarray(table, float)
    low, high = np.nanmin(v) if low is None else low, np.nanmax(v) if high is None else high
    colours = mpl.colormaps[colours] if isinstance(colours, str) else colours
    ax.imshow(v, cmap=colours, vmin=low, vmax=high, aspect="auto")
    dark = lambda x: np.dot(colours((x - low) / (high - low + 1e-12))[:3], (0.3, 0.59, 0.11)) < 0.55
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if show and not np.isnan(v[i, j]):
                ax.text(
                    j,
                    i,
                    show.format(v[i, j]),
                    ha="center",
                    va="center",
                    fontsize=size,
                    color="white" if dark(v[i, j]) else INK,
                )
    ax.set_xticks(range(v.shape[1]), table.columns)
    ax.set_yticks(range(v.shape[0]), table.index)
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)


# A price as a day: blue is cheaper than usual, cream is the usual price, red is dearer
DUSK = LinearSegmentedColormap.from_list("dusk", ["#2b3482", "#5a6adf", "#aab4f4", "#fff6dc", "#f7bd86", "#e06a50", "#8a2c3b"])
WAYS = {
    "today": FAINT,
    "one flat price": "#c9b48a",
    "tariff + fixed fee": GOLD,
    "the brief's surge rule": "#c98fb0",
    "best timetable (LP)": GREEN,
    "agent without graph": "#9aa6f0",
    "agent": BLUE,
    "agent (PPO)": RED,
    "perfect foresight": INK,
}


def dusk(usual: float, low: float, high: float) -> TwoSlopeNorm:
    return TwoSlopeNorm(usual, min(low, usual * 0.99), max(high, usual * 1.01))


def city_map(ax, city, values, cmap=BLUES, norm=None, size=None, borders: bool = True, edge: str = "white") -> object:
    """Every zone as a dot at its place, as large as its number of piles, with a thin line to each neighbour."""
    x, y = city.zones["lon"].to_numpy(), city.zones["lat"].to_numpy()
    if borders:
        i, j = np.nonzero(np.triu(city.links + city.links.T, 1))
        ax.add_collection(LineCollection(np.stack([np.c_[x[i], y[i]], np.c_[x[j], y[j]]], 1), colors=GRID, lw=0.9, zorder=1))
    size = 8 + 1.1 * city.zones["piles"].to_numpy() if size is None else size
    dots = ax.scatter(x, y, s=size, c=values, cmap=cmap, norm=norm, edgecolors=edge, linewidths=0.8, zorder=2)
    ax.set_aspect(1 / np.cos(np.radians(22.6)))
    ax.autoscale_view()
    ax.axis("off")
    return dots


def hours(ax, every: int = 3) -> None:
    """The clock on the x axis."""
    ax.set_xticks(range(0, 25, every), [f"{h}h" for h in range(0, 25, every)])
    ax.set_xlim(0, 24)
    bare(ax, y=True)


def staircase(ax, values, colour=BLUE, fill: bool = False, base=None, **options) -> None:
    """One value for each hour, drawn as steps."""
    values = np.asarray(values, float)
    if fill:
        ax.stairs(values, np.arange(25), baseline=0 if base is None else np.asarray(base, float), color=colour, fill=True, lw=0, **options)
    else:
        ax.stairs(values, np.arange(25), color=colour, baseline=None, **({"lw": 2} | options))


def beside(values, gap: float) -> np.ndarray:
    """Places for labels beside the ends of lines: as near to each line as possible, in the same order, and never closer than the gap."""
    order = np.argsort(values)
    steps = gap * np.arange(len(order))
    out = np.empty(len(order))
    out[order] = IsotonicRegression().fit_transform(steps, np.asarray(values, float)[order] - steps) + steps
    return out


def cars(growth: float) -> str:
    return {1.0: "Today's cars", 2.0: "Twice as many cars"}.get(float(growth), f"{growth:g} times as many cars")
