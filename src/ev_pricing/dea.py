"""A small look at efficiency: which zones get the most out of their piles?

Data envelopment analysis (Charnes, Cooper and Rhodes, 1978) compares every zone with the best mixture of the others. It needs no prices
and no formula for production, only one small linear programme for each zone."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .data import City


def efficiency(inputs: np.ndarray, outputs: np.ndarray, variable: bool = False) -> np.ndarray:
    """With which share of its inputs could each unit do what it does? 1 means: nobody does it better (input-oriented)."""
    n, out = len(inputs), np.zeros(len(inputs))
    x, y = inputs / np.maximum(inputs.mean(0), 1e-9), outputs / np.maximum(outputs.mean(0), 1e-9)
    for k in range(n):
        cost = np.r_[1.0, np.zeros(n)]
        less = np.c_[-x[k][:, None], x.T]  # the mixture uses no more than theta times my inputs
        more = np.c_[np.zeros((y.shape[1], 1)), -y.T]  # and gives at least what I give
        ones = {"A_eq": np.r_[0.0, np.ones(n)][None], "b_eq": [1.0]} if variable else {}
        answer = linprog(cost, A_ub=np.r_[less, more], b_ub=np.r_[np.zeros(x.shape[1]), -y[k]], bounds=[(0, None)] * (n + 1), method="highs", **ones)
        out[k] = answer.x[0]
    return out


def zones(city: City, energy: np.ndarray) -> pd.DataFrame:
    """Inputs: slow and fast piles. Output: energy per day. Zones with less than ten piles are too small to be compared."""
    z = city.zones
    pick = (z["piles"] >= 10).to_numpy() & (energy > 0)
    x, y = z.loc[pick, ["slow", "fast"]].to_numpy(float), energy[pick, None]
    table = z.loc[pick, ["zone", "piles", "fast", "centre", "timetable"]].reset_index(drop=True)
    table["energy"] = energy[pick]
    table["constant"] = efficiency(x, y)
    table["variable"] = efficiency(x, y, variable=True)
    table["scale"] = table["constant"] / table["variable"]
    return table
