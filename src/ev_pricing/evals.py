"""Evals: what has to be true before these prices leave the practice city. GitHub reads this list after every change.

Limits marked "before" were set before the exam was opened, and those marked "after" once the results were known."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import settings as s


def check() -> pd.DataFrame:
    read = lambda name: pd.read_csv(s.REPORTS / f"{name}.csv")
    numbers = json.loads((s.REPORTS / "numbers.json").read_text(encoding="utf8"))
    exam, others, orders = read("exam").set_index(["growth", "prices"]), read("other_drivers"), read("orders")
    folds, ranges, alarm = read("forecast_exam"), read("forecast_ranges"), read("alarm")
    agent = lambda column, growth=1.0: float(exam.loc[(growth, "agent"), column])
    drawn = others[(others["prices"] == "agent") & (others["growth"] == 1.0)]
    whole = folds[folds["ahead"].astype(str) == "all"].set_index("model")["mae"]
    r = numbers["response"]
    told = alarm[(alarm["times"] == 2.0) & alarm["listens"]]
    late = told.loc[told["rang"], "day"].min() - 4 if told["rang"].any() else np.inf
    eighty = ranges[ranges["promised"] == 0.8]
    strictest = orders[orders["promise"] <= 1.0]
    rows = [
        # what may never happen
        ("The law and the promise", "The dearest ordinary bill of any zone on any day, as a share of today's", numbers["promise"]["dearest bill"], "<=", 1.001, "before"),
        ("The law and the promise", "Prices above the legal limit", numbers["promise"]["above the law"], "<=", 0, "before"),
        ("The law and the promise", "A stricter promise is kept as well (the bill at 90%)", float(strictest.loc[strictest["promise"] == 0.9, "ordinary bill"].max()), "<=", 0.901, "before"),
        # is it worth it?
        ("The exam week", "Gain over today, yuan a day", agent("more than today"), ">=", 0, "before"),
        ("The exam week", "The same with 1.5 times the cars", agent("more than today", 1.5), ">=", 0, "before"),
        ("The exam week", "The same with twice the cars", agent("more than today", 2.0), ">=", 0, "before"),
        ("The exam week", "What the drivers gain by the prices, yuan a day", agent("drivers gain"), ">=", 0, "before"),
        ("The exam week", "Crowded hours, compared with today", agent("crowded hours") - float(exam.loc[(1.0, "today"), "crowded hours"]), "<=", 0, "before"),
        ("The exam week", "Share of other, equally likely drivers with whom it still gains", float((drawn["gain"] > 0).mean()), ">=", 0.9, "before"),
        # can the practice city be believed?
        ("The practice city", "Average distance from what really happened, in piles", r["city_reproduced_gap"], "<=", 0.05, "before"),
        ("The practice city", "Placebo reaction, in standard errors", abs(r["placebo_mean"]) / r["placebo_spread"], "<=", 2, "before"),
        ("The practice city", "Reaction in the week that wasn't used, distance in standard errors", abs(r["exam_week"] - r["after_an_hour"]) / np.hypot(r["exam_week_error"], r["its_error"]), "<=", 2, "before"),
        # the demand agent
        ("The forecast", "Mean error against the best simple rule", float(whole["graph network"] / whole[["same as now", "same as yesterday", "as usual"]].min()), "<=", 0.9, "before"),
        ("The forecast", "How often the 80% range holds", float(eighty["holds"].mean()), ">=", 0.75, "before"),
        # the alarm
        ("The alarm", "False alarms in five quiet weeks", numbers["alarm"]["false_alarms"], "<=", 1, "before"),
        ("The alarm", "Evenings until it hears that drivers react twice as strongly", float(late) + 1, "<=", 4, "before"),
    ]  # fmt: skip
    table = pd.DataFrame(rows, columns=["topic", "what", "value", "sign", "limit", "limit set"])
    table["passed"] = [v <= m if w == "<=" else v >= m for v, w, m in zip(table["value"], table["sign"], table["limit"])]
    return table
