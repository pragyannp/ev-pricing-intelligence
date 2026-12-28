"""python scripts/check_the_texts.py [projects.json of the website] : works out the numbers of the README, the model card, the memo and the web page
from reports/, and looks whether they really stand there. After a new run it says which sentences have to change."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent.parent
AGENT, LP, TOLD, PPO, ALONE, BEST = "agent", "best timetable (LP)", "best timetable, told the growth", "agent (PPO)", "agent without graph", "perfect foresight"
GROWTH = (1.0, 1.5, 2.0)


def read(name: str, key=None) -> pd.DataFrame:
    return pd.read_csv(HOME / "reports" / f"{name}.csv", index_col=key)


def yuan(v: float, plus: bool = True) -> str:
    """To the nearest hundred, as in the texts: +15,700 or −114,400."""
    return format(round(v, -2), "+,.0f" if plus else ",.0f").replace("-", "−")


def facts() -> list[tuple[str, str]]:
    """Which texts (r README, c model card, m memo, w web page), and what has to stand in them."""
    told = json.loads((HOME / "reports" / "numbers.json").read_text(encoding="utf-8"))
    exam, days = read("exam", ["growth", "prices"]), read("exam_days")
    gain, margin, waiting = exam["more than today"], exam["margin"], exam["waiting"]
    out = []

    # the exam week
    for who in (LP, PPO, ALONE, AGENT, BEST, "one flat price", "tariff + fixed fee", "the brief's surge rule"):
        out += [("r", yuan(gain[g, who])) for g in GROWTH]
    out += [("c", yuan(gain[g, AGENT])) for g in GROWTH] + [("c", yuan(gain[g, LP])) for g in GROWTH] + [("r", yuan(gain[g, TOLD])) for g in GROWTH[1:]]
    out += [("m", f"¥{yuan(gain[1.0, LP], False)}"), ("mw", f"¥{yuan(gain[1.0, AGENT], False)}"), ("m", f"¥{yuan(gain[1.5, AGENT], False)}")]
    ahead = days[days["growth"] == 1.0].pivot(index="day", columns="prices", values="worth").eval(f"`{AGENT}` - `{LP}`")
    out += [
        ("r", f"({yuan(ahead.mean(), False)} yuan a day more"),
        ("r", f"on {(ahead > 0).sum()} of {len(ahead)} days"),
        ("rw", f"{gain[1.0, AGENT] / gain[1.0, LP] - 1:.0%} more than the best timetable"),
    ]
    out += [("r", ", ".join(f"{gain[g, AGENT] / gain[g, BEST]:.0%}" for g in GROWTH[:2])), ("r", f"brings {gain[1.0, LP] / gain[1.0, AGENT]:.0%} of what my agent brings")]
    more = {(g, who): margin[g, who] / margin[g, "today"] - 1 for g in GROWTH for who in (AGENT, LP)}
    longer = {(g, who): waiting[g, who] / waiting[g, "today"] - 1 for g in GROWTH for who in (AGENT, LP, "tariff + fixed fee")}
    out += [
        ("rmw", f"{more[1.0, AGENT]:.1%}"),
        ("rcm", f"{-more[1.5, AGENT]:.1%}"),
        ("rm", f"{more[1.5, LP]:.1%}"),
        ("rcmw", f"{-longer[1.5, AGENT]:.0%}"),
        ("rmw", f"{longer[1.5, LP]:.0%}"),
    ]
    out += [("c", f"| −{-longer[g, AGENT]:.0%} |") for g in GROWTH] + [
        ("r", f"rise by {longer[1.0, 'tariff + fixed fee']:.0%}"),
        ("r", f"{1 + longer[1.0, 'tariff + fixed fee']:.1f} times as long"),
    ]
    even = [(margin[1.5, who] - margin[1.5, AGENT]) / ((waiting[1.5, who] - waiting[1.5, AGENT]) / 40) for who in ("today", LP)]
    out += [("c", f"about {even[0]:.0f} yuan (compared with today's prices) or {even[1]:.0f} yuan"), ("r", f"about {even[1]:.0f} yuan"), ("m", f"about ¥{even[1]:.0f}")]
    out += [("c", f"{exam.loc[(g, 'today'), 'crowded hours']:.0f} → {exam.loc[(g, AGENT), 'crowded hours']:.0f}") for g in GROWTH] + [
        ("c", f"{yuan(exam.loc[(g, AGENT), 'drivers gain'])} yuan") for g in GROWTH
    ]

    # with the graph and without it, and by trying alone: means of three trainings
    school = {(name, g): np.mean([v for k, v in gain[g].items() if k == name or k.startswith(name + ", school")]) for name in (AGENT, ALONE) for g in GROWTH}
    out += [("r", yuan(school[name, g], False)) for name in (AGENT, ALONE) for g in GROWTH] + [("r", f"{gain[g, PPO] / school[AGENT, g]:.0%}") for g in GROWTH]
    out += [("w", f"{gain[g, PPO] / school[AGENT, g]:.0%}") for g in (1.0, 2.0)]
    talk = read("graph_worth").query("test == 'next door'").set_index(["share", "graph"])
    adds = {0.0: [school[AGENT, g] / school[ALONE, g] - 1 for g in GROWTH]} | {
        s: [talk.loc[(s, True), f"gain {g}"] / talk.loc[(s, False), f"gain {g}"] - 1 for g in GROWTH] for s in (0.3, 0.6)
    }
    out += [("r", "| " + " | ".join(f"{v:+.0%}" for v in line) + " |") for line in adds.values()] + [("rw", f"{adds[0.0][0]:+.0%}"), ("rw", f"{adds[0.6][0]:+.0%}")]
    eyes = read("forecast_worth").query("growth == 1")["gain"]
    out += [("r", yuan(v, False)) for v in eyes]

    # what a price does, and the city as a graph
    r, c, graph = told["response"], told["city"], told["graph"]
    out += [
        ("rcmw", str(r["switches"])),
        ("rw", f"{-r['after_an_hour'] / 10:.0%}"),
        ("rc", f"{-r['after_an_hour']:.0%}"),
        ("rc", f"error {100 * r['its_error']:.0f}"),
        ("r", f"{-r['exam_week'] / 10:.0%}"),
    ]
    out += [
        ("r", f"mean −{-r['placebo_mean']:.1%}"),
        ("r", f"{100 * r['drivers']['next_door']:.0f} of 100"),
        ("c", f"{r['drivers']['wait']:.0%} wait"),
        ("c", f"{r['drivers']['next_door']:.0%} go next door"),
    ]
    out += [
        ("w", f"{100 * np.exp(-0.5 * r['drivers']['react']):.0f} stay"),
        ("cw", f"{c['piles']:,}"),
        ("rcw", str(c["zones"])),
        ("rw", str(c["borders"])),
        ("rw", f"{graph['quarters']} quarters"),
        ("rw", f"{c['timetables']} zones"),
    ]
    out += [("r", f"{graph['crowded_and_central']:.2f}".replace("-", "−")), ("r", f"{graph['key_highest']:.2f} times"), ("m", f"{c['load']:.0%} full")]

    # price discrimination
    parts, passed = read("price_parts").query("prices == 'today'").set_index("hour"), read("price_discrimination", "prices")
    night, noon = parts.loc[4], parts.loc[11]
    fen = {who: f"{100 * passed.loc[who, 'passed on']:.0f}" for who in ("today", AGENT, "tariff + fixed fee")}
    out += [
        ("r", f"costs {night['price']:.2f} yuan"),
        ("rw", f"{1 - night['electricity'] / night['price']:.0%}"),
        ("r", f"{noon['electricity'] - noon['price']:.2f} below its cost"),
    ]
    out += [
        ("rw", f"{fen['today']} fen"),
        ("r", f"**{fen[AGENT]}**"),
        ("w", f"the agent’s {fen[AGENT]}"),
        ("r", f"{fen['tariff + fixed fee']} fen"),
        ("r", f"by {1 - passed.loc[AGENT, 'spread of the margin'] / passed.loc['today', 'spread of the margin']:.0%} less"),
    ]
    legal = read("alone_in_town").query("allowed")["margin"]
    out += [("rmw", f"{legal.iloc[-1] / margin[1.0, 'today'] - 1:.0%}")]
    # what the looser promise adds, against what the agent adds
    loose = read("orders").query("promise == 1.05 and `an hour of waiting` == 40")["margin"].iloc[0]
    out += [("r", f"{(loose - margin[1.0, AGENT]) / (margin[1.0, AGENT] - margin[1.0, 'today']):.1f} times the margin")]

    # two sellers in one street, a newcomer, and who gains
    street, prices, revenge = told["street"], read("street").groupby("world")["price"], read("street_revenge").query("steady")
    lower = prices.get_group("a lower limit")
    out += [
        ("rw", f"{street['competition']:.2f}"),
        ("rw", f"{street['cartel']:.2f}"),
        ("rw", f"{prices.mean()['no limit']:.2f}"),
        ("r", f"({lower.mean():.2f}), because {(lower > street['cost'] + 0.49).mean():.0%}"),
    ]
    out += [("r", f"only {revenge[revenge['then'] == 'back to the old price']['forgives'].mean():.0%} forgive")]
    missed = read("newcomer").query("day == 60").set_index("way")["missed"]
    out += [("rw", f"{missed.max():.0f}"), ("r", f"misses {missed.nsmallest(2).iloc[0]:.0f} to {missed.nsmallest(2).iloc[1]:.0f} days")]
    zones = read("who_gains")
    both = zones["drivers, price"] + zones["drivers, queue"]
    out += [("rcw", f"{(both < 0).sum()} of "), ("c", f"{-both[both < 0].sum():,.0f} yuan"), ("c", f"{both[both > 0].sum():,.0f}")]

    # how far one can trust it
    others = read("other_drivers").query("prices == @AGENT").groupby("growth")["gain"].quantile([0.05, 0.95])
    out += [("rc", yuan(others[1.0, q])) for q in (0.05, 0.95)] + [("r", yuan(others[1.5, q])) for q in (0.05, 0.95)]
    evals = read("evals")
    return [
        *out,
        ("rw", f"{len(evals)} evals"),
        ("w", f"{evals['passed'].sum()} of {len(evals)}"),
        ("r", f"{told['alarm']['quiet_weeks'] + told['alarm']['quiet_weeks_other_drivers']} quiet stretches"),
    ]


def main() -> None:
    texts = {k: (HOME / f).read_text(encoding="utf-8") for k, f in (("r", "README.md"), ("c", "MODEL_CARD.md"), ("m", "reports/memo.md"))}
    if len(sys.argv) > 1:
        texts["w"] = json.dumps(next(p for p in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if p["slug"] == "ev-tariffs"), ensure_ascii=False)
    looked, wrong = 0, []
    for where, what in facts():
        for k in where:
            if k in texts:
                looked += 1
                if what not in texts[k]:
                    wrong.append(f"{ {'r': 'README', 'c': 'model card', 'm': 'memo', 'w': 'web page'}[k] }: {what}")
    print(f"{looked} numbers looked up, {len(wrong)} not found", *wrong, sep="\n   ")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
