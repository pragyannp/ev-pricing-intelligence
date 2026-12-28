"""What if the station across the street has a pricing agent as well?

Two sellers, one street, and the oldest question of industrial organisation: do they compete, or do they learn to leave each other alone?
The demand is a nested logit. Its first number comes from my own measurement (how many drivers a dearer hour loses), and its second one from
the market: it is chosen so that the ordinary competition of two sellers leads to the fee that Shenzhen's stations really charge.
The learning itself runs in C++ (cpp/street.cpp), because two agents need some millions of rounds to get to know each other."""

from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from . import settings as s

SOURCE = Path(__file__).resolve().parents[2] / "cpp" / "street.cpp"
PATIENCE, ALPHA, BETA, PRICES = 0.95, 0.15, 4e-6, 15  # the usual settings of Calvano and co-authors (2020)


@dataclass(frozen=True)
class Street:
    react: float  # the price weight
    between: float  # near 0: the two stations are the same to a driver, 1: they have nothing in common
    outside: float  # how much a driver wants to charge here at all
    cost: float

    def share(self, mine: float, other: float) -> float:
        a, b = np.exp((self.outside - self.react * np.array([mine, other])) / self.between)
        nest = (a + b) ** self.between
        return float(a / (a + b) * nest / (1 + nest))

    def gain(self, mine: float, other: float) -> float:
        return (mine - self.cost) * self.share(mine, other)

    def answer(self, other: float) -> float:
        """My best price if the other one asks this."""
        return float(minimize_scalar(lambda p: -self.gain(p, other), bounds=(self.cost, self.cost + 6), method="bounded", options={"xatol": 1e-7}).x)

    def compete(self) -> float:
        """The price at which nobody wants to move any more (Bertrand and Nash)."""
        price = self.cost + 0.5
        for _ in range(400):
            new = 0.5 * price + 0.5 * self.answer(price)
            if abs(new - price) < 1e-8:
                break
            price = new
        return price

    def together(self) -> float:
        """The price of a monopolist who owns both."""
        return float(minimize_scalar(lambda p: -self.gain(p, p), bounds=(self.cost, self.cost + 8), method="bounded", options={"xatol": 1e-7}).x)


def measured(slope: float, price: float, cost: float, inside: float = 0.7) -> Street:
    """slope: the share of drivers that a yuan more loses if both raise the price. inside: the share that charges here today (assumed)."""
    react = slope / (1 - inside)
    make = lambda between: Street(react, between, react * price + np.log(inside / (1 - inside)) - between * np.log(2), cost)
    between = brentq(lambda b: make(b).compete() - price, 0.02, 1.0)
    return make(between)


def build() -> Path | None:
    """Compile the C++ once. Without a compiler the rest of the project works, and only this part is left out."""
    program = s.ARTIFACTS / ("street.exe" if os.name == "nt" else "street")
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("g++", path="C:/MinGW/bin")
    if program.exists() and program.stat().st_mtime > SOURCE.stat().st_mtime:
        return program
    if compiler is None:
        return None
    s.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    paths = os.environ | {"PATH": str(Path(compiler).parent) + os.pathsep + os.environ.get("PATH", "")}
    subprocess.run([compiler, "-O2", "-std=c++14", "-static", "-o", str(program), str(SOURCE)], check=True, env=paths)
    return program


def play(street: Street, cap: float = 99.0, sessions: int = 40, patience: float = PATIENCE, most: float = 20, workers: int = 4) -> pd.DataFrame:
    """Many pairs of agents learn from nothing. The gain is 0 for honest competition and 1 for a perfect cartel."""
    program = build()
    if program is None:
        raise RuntimeError("no C++ compiler found")
    nash, both = street.compete(), street.together()
    room = 0.1 * (both - nash)

    def one(seed: int) -> list[float]:
        numbers = [street.react, street.between, street.cost, cap, street.outside, patience, ALPHA, BETA, PRICES, nash - room, both + room, most, seed + 1]
        return [float(v) for v in subprocess.run([str(program), *map(str, numbers)], capture_output=True, text=True, check=True).stdout.split()]

    with ThreadPoolExecutor(workers) as pool:
        table = pd.DataFrame(list(pool.map(one, range(sessions))), columns=["periods", "price a", "price b", "gain a", "gain b"])
    table["settled"] = table["periods"] > 0
    table["price"] = (table["price a"] + table["price b"]) / 2
    low, high = street.gain(nash, nash), street.gain(both, both)
    table["collusion"] = ((table["gain a"] + table["gain b"]) / 2 - low) / (high - low)
    return table.assign(competition=nash, cartel=both, cap=cap)


def strategy(street: Street, seed: int, most: float = 20) -> dict:
    """What two agents have learnt: the answer of each to every pair of last prices (its own, the other's). With this, anybody can play against one."""
    nash, both = street.compete(), street.together()
    room = 0.1 * (both - nash)
    numbers = [street.react, street.between, street.cost, 99.0, street.outside, PATIENCE, ALPHA, BETA, PRICES, nash - room, both + room, most, seed + 1, "show"]
    lines = subprocess.run([str(build()), *map(str, numbers)], capture_output=True, text=True, check=True).stdout.splitlines()
    whole = [[int(v) for v in line.split()] for line in lines[2:5]]
    return {"prices": [float(v) for v in lines[1].split()], "now": whole[0], "answers": whole[1], "partner": whole[2], "competition": nash, "cartel": both}


def revenge(street: Street, sessions: int = 100, weeks: int = 20, workers: int = 4) -> pd.DataFrame:
    """Undercut a learnt agent for one period, as cleverly as possible. What does it do, if one goes back to the old price at once,
    and what if from then on both do what they have learnt?"""
    build()
    with ThreadPoolExecutor(workers) as pool:
        learnt = list(pool.map(lambda seed: strategy(street, seed), range(sessions)))
    rows = []
    for seed, x in enumerate(learnt):
        prices, m, (mine, other), answers, partner = x["prices"], len(x["prices"]), x["now"], x["answers"], x["partner"]
        at_peace = answers[mine * m + other]
        steady = at_peace == mine and partner[other * m + mine] == other
        cut = max(range(m), key=lambda k: street.gain(prices[k], prices[at_peace]))
        for then in ("back to the old price", "both as they have learnt"):
            path, me, you = [mine], mine, other
            for week in range(weeks):
                reply = cut if week == 0 else other if then.startswith("back") else partner[you * m + me]
                me, you = answers[me * m + you], reply
                path.append(me)
            before, lowest, after = prices[mine], min(prices[k] for k in path[2:7]), float(np.mean([prices[k] for k in path[-5:]]))
            rows.append(
                {
                    "session": seed,
                    "then": then,
                    "steady": steady,
                    "before": before,
                    "undercut": prices[cut],
                    "lowest": lowest,
                    "after": after,
                    "punishes": lowest < before - 1e-9,
                    "below competition": lowest < street.compete(),
                    "forgives": after > before - 0.5 * (prices[1] - prices[0]),
                    "path": " ".join(f"{prices[k]:.3f}" for k in path),
                }
            )
    return pd.DataFrame(rows)


def with_cost(street: Street, cost: float) -> Street:
    return replace(street, cost=cost)
