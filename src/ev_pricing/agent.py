"""The pricing agent: one network that sets the price of every zone for the next hour, and learns it by trying (reinforcement learning).

Every hour it sees the clock, the tariff of the grid, the forecast of the demand agent, who is waiting, and how much of the promise is
left. The promise is a budget: an ordinary day may not cost a driver more than it does today. A high price at eleven has to be
paid for with a low one at another hour, and this is what turns pricing into a problem of planning."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch import nn

from . import settings as s
from .demand import AHEAD, Talk, road_map
from .twin import Drivers, State, Twin

SEES = [
    "hour, sine", "hour, cosine", "tariff now", "tariff in 1 h", "tariff in 2 h", "tariff in 3 h", "tariff in 6 h", "highest price allowed", "the plan now", "the plan in 1 h", "the plan in 2 h",
    "price the budget allows", "this hour's part of the ordinary day", "ordinary use later today", *[f"expected load in {k} h" for k in range(AHEAD)],
    "what waiting is worth", "how strongly drivers react", "taken by full cars", "coming back now", "coming back later", "last price", "last load",
    "usual load in 7 to 12 h", "usual load in 13 to 18 h", "usual load in 19 to 24 h", "its busiest hour",
    "size", "power", "piles at one place", "fast share", "centre", "usual load",
]  # fmt: skip


class Pricer(nn.Module):
    """The policy and its critic. Without the graph, the rounds of talk are rounds of silence, and nothing else changes."""

    def __init__(self, width: int = 64, rounds: int = 2, graph: bool = True):
        super().__init__()
        self.graph = graph
        self.read = nn.Linear(len(SEES), width)
        self.talks = nn.ModuleList(Talk(width) for _ in range(rounds))
        self.act = nn.Linear(width, 1)
        self.judge = nn.Linear(width, 1)
        self.spread = nn.Parameter(torch.tensor(-1.9))  # how boldly it tries: about 0.15 yuan
        nn.init.normal_(self.act.weight, std=0.01), nn.init.zeros_(self.act.bias)

    def forward(self, seen: torch.Tensor, roads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.nn.functional.gelu(self.read(seen))
        roads = roads if self.graph else torch.zeros_like(roads)
        for talk in self.talks:
            h = talk(h, roads)
        return self.act(h)[..., 0], self.judge(h)[..., 0]


@dataclass
class Orders:
    """What the agent is told from outside. One network serves them all, so nobody has to train a new one for a new wish."""

    promise: torch.Tensor | float = 1.0  # the bill of an ordinary day, as a share of today's
    patience: torch.Tensor | float = 1.0  # what an hour of waiting is worth, as a share of 40 yuan
    temper: torch.Tensor | float = 1.0  # how strongly drivers react, as a share of what I measured. The learning agent keeps this up to date


@dataclass
class World:
    """Everything the agent may look at, besides the forecasts. The same for the exam and for the practice."""

    twin: Twin
    timetable: torch.Tensor | None = None  # (24, zones): a plan to start from. Without one, the agent starts from one price for the whole day
    roads: torch.Tensor = field(init=False)
    facts: torch.Tensor = field(init=False)
    scale: torch.Tensor = field(init=False)

    def __post_init__(self):
        t, z = self.twin, self.twin.city.zones
        self.roads = torch.tensor(road_map(t.city), dtype=torch.float32)
        half = t.wait_table[int(0.8 * (t.LEVELS - 1))]  # how long one waits at 80%: small places are worse
        usual = (t.ordinary / t.kw).mean(0) / t.piles
        raw = torch.stack(
            [
                t.piles.log(),
                t.kw.log(),
                half,
                torch.tensor((z["fast"] / z["piles"]).to_numpy(), dtype=torch.float32),
                torch.tensor(z["centre"].to_numpy(), dtype=torch.float32),
                usual,
            ],
            -1,
        )
        self.facts = (raw - raw.mean(0)) / raw.std(0).clamp(min=1e-6)
        self.scale = t.ordinary.sum(0).clamp(min=1.0)
        self.left = torch.flip(torch.cumsum(torch.flip(t.ordinary, [0]), 0), [0])  # ordinary use from this hour to midnight
        self.high = t.highest()
        day = (t.ordinary / t.kw + t.idle[list(s.LEARN)].mean(0)) / t.piles  # the usual load, for looking further ahead than the forecast
        self.far = torch.stack(
            [torch.stack([day[[(h + k) % 24 for k in block]].mean(0) for block in (range(7, 13), range(13, 19), range(19, 25))] + [day.max(0).values], -1) for h in range(24)]
        )
        self.plan = torch.zeros(24, t.n)
        if self.timetable is not None:  # how far is the plan above or below the mean price of the rest of its day?
            rest = torch.flip(torch.cumsum(torch.flip(t.ordinary * self.timetable, [0]), 0), [0]) / self.left.clamp(min=1e-6)
            self.plan = self.timetable - rest

    def look(
        self, hour: int, budget: torch.Tensor, expected: torch.Tensor, idle: torch.Tensor, state: State, load: torch.Tensor, orders: Orders
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """What the agent sees (..., zones, facts), and the price that the budget allows for the rest of the day."""
        t = self.twin
        allowed = budget / self.left[hour].clamp(min=1e-6)
        shape = budget.shape
        wide = lambda v: torch.as_tensor(v, dtype=torch.float32).expand(shape)
        tariff = lambda k: wide(t.tariff[(hour + k) % 24])
        angle = 2 * np.pi * hour / 24
        later = self.left[hour] / self.left[0]
        seen = [wide(np.sin(angle)), wide(np.cos(angle)), *[tariff(k) - 0.7 for k in (0, 1, 2, 3, 6)], wide(self.high[hour]) - 1.4]
        seen += [4 * wide(self.plan[(hour + k) % 24]) for k in range(3)]
        seen += [2 * (allowed - 0.9), wide(t.ordinary[hour] / self.left[hour].clamp(min=1e-6)), wide(later)]
        seen += [2 * expected[..., k] for k in range(AHEAD)]
        seen += [wide(orders.patience) - 1, wide(orders.temper) - 1, 4 * idle, 10 * state.ready / t.piles, 10 * state.fresh / t.piles, 2 * (state.price - 0.9), 2 * load]
        seen += [2 * self.far[hour, :, k].expand(shape) for k in range(4)]
        return torch.cat([torch.stack(seen, -1), self.facts.expand(*shape, self.facts.shape[-1])], -1), allowed

    def lawful(self, wish: torch.Tensor, hour: int, budget: torch.Tensor) -> torch.Tensor:
        """The law, the prices that the city has seen, and the promise. No wish of the agent can get past this line."""
        t = self.twin
        rest = (self.left[hour] - t.ordinary[hour]) * s.LEAST_PRICE  # what has to be left for the hours after this one
        most = ((budget - rest) / t.ordinary[hour].clamp(min=1e-6)).clamp(min=s.LEAST_PRICE)
        return torch.minimum(wish.clamp(min=s.LEAST_PRICE), torch.minimum(most, self.high[hour]))


@dataclass
class Practice:
    """Invented days, made of real ones: the demand of a real day, stirred, and sometimes with more cars than today."""

    twin: Twin
    usual: torch.Tensor  # (48, zones): the usual load, for two days in a row
    explained: torch.Tensor  # how much of a surprise the demand agent sees coming, for one to six hours ahead
    days: list[int]
    growth: tuple[float, float] = (0.9, 2.0)
    stir: float = 0.12

    def draw(self, batch: int, rng: torch.Generator) -> dict:
        """Needs and idle cars (batch, 48, zones), forecasts (batch, 48, zones, 6) that are as wrong as the real ones, and on half of the
        days other orders and other drivers. The drivers are never exactly what the agent was told."""
        t = self.twin
        first = torch.tensor(self.days)[torch.randint(len(self.days) - 1, (batch,), generator=rng)]
        pair = torch.stack([first, first + 1], 1)
        needs, idle = t.needs[pair].flatten(1, 2), t.idle[pair].flatten(1, 2)
        lift = self.growth[0] + (self.growth[1] - self.growth[0]) * torch.rand(batch, 1, 1, generator=rng) ** 1.5
        level = torch.exp(self.stir * torch.randn(batch, 1, t.n, generator=rng))
        needs = needs * lift * level * torch.exp(0.5 * self.stir * torch.randn(needs.shape, generator=rng))
        idle = torch.minimum(idle * lift, t.piles)
        surprise = needs / t.piles - self.usual[None] * lift
        size = surprise.std(1, keepdim=True)
        ahead = torch.stack([torch.cat([surprise[:, k:], surprise[:, -1:].expand(-1, k, -1)], 1) for k in range(AHEAD)], -1)
        base = torch.stack([torch.roll(self.usual, -k, 0) for k in range(AHEAD)], -1)[None] * lift[..., None]
        r, own, shared = self.explained, torch.randn(ahead.shape, generator=rng), torch.randn(*ahead.shape[:-1], 1, generator=rng)
        noise = (r * (1 - r)).clamp(min=0).sqrt() * size[..., None] * (0.8 * shared + 0.6 * own)
        other = lambda low, high: torch.where(torch.rand(batch, 1, generator=rng) < 0.5, 1.0, low + (high - low) * torch.rand(batch, 1, generator=rng))
        orders = Orders(other(0.9, 1.1), other(0.0, 2.0), other(0.5, 2.0))
        real = replace(t.drivers, react=t.drivers.react * orders.temper * torch.exp(0.1 * torch.randn(batch, 1, generator=rng)))
        return {"needs": needs, "idle": idle, "expected": (base + r * ahead + noise).clamp(min=0), "orders": orders, "drivers": real}


def drive(
    net,
    world: World,
    needs: torch.Tensor,
    idle: torch.Tensor,
    expected: torch.Tensor,
    rng: torch.Generator | None = None,
    drivers: Drivers | None = None,
    orders: Orders | None = None,
    state: State | None = None,
) -> dict:
    """Let the agent run the city for some days. With a random generator it tries things, without one it does what it thinks best."""
    t = world.twin
    batch = needs.shape[0]
    orders = orders or Orders()
    state = state or t.start(batch)
    load = (needs[:, 0] + idle[:, 0]) / t.piles
    purse = (orders.promise * t.bill).expand(batch, t.n)
    budget = purse
    keep: dict[str, list] = {k: [] for k in ("prices", "charging", "load", "earned", "queueing", "seen", "wish", "mean", "value")}
    for h in range(needs.shape[1]):
        hour = h % 24
        if hour == 0:
            budget = purse
        seen, allowed = world.look(hour, budget, expected[:, h], idle[:, h] / t.piles, state, load, orders)
        mean, judged = net(seen, world.roads)
        wish = mean if rng is None else mean + net.spread.exp() * torch.randn(mean.shape, generator=rng)
        price = world.lawful(allowed + world.plan[hour] + wish, hour, budget)
        budget = budget - price * t.ordinary[hour]
        charging, load, state = t.step(needs[:, h], state, price, idle[:, h], drivers)
        now = (price, charging, load, t.earned(charging, price, hour), t.queueing(charging, load) * orders.patience, seen, wish, mean, judged)
        for k, v in zip(keep, now, strict=True):
            keep[k].append(v)
    return {k: torch.stack(v, 1) for k, v in keep.items()} | {"last": state}


def shaped(world: World, run: dict[str, torch.Tensor]) -> torch.Tensor:
    """The reward: what is earned minus what the queues cost the drivers, per unit of ordinary use."""
    return (run["earned"] - run["queueing"]) / world.scale


def learn_through_the_model(
    world: World,
    practice: Practice,
    graph: bool = True,
    rounds: int = 2,
    width: int = 64,
    turns: int = 400,
    batch: int = 8,
    rate: float = 8e-3,
    seed: int = s.SEED,
    watch=None,
    blind: torch.Tensor | None = None,
) -> tuple[Pricer, list[dict]]:
    """Model-based: the practice city is differentiable, so the agent can ask it directly how a price at ten changes the queue at one."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = Pricer(width, rounds, graph)
    tune = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(tune, rate, total_steps=turns, pct_start=0.15)
    weight = (world.scale / world.scale.mean()).sqrt()  # large zones count more, but not so much that small ones are forgotten
    weight = weight / weight.mean()
    if blind is not None:  # zones that the school keeps quiet about
        weight = weight * ~blind
    notes = []
    for turn in range(turns):
        run = drive(net, world, **practice.draw(batch, rng))
        size = (run["earned"].abs() + run["queueing"]).sum((1, 2)).detach()  # a day with twice the cars may not shout down an ordinary one
        gain = ((shaped(world, run).sum(1) * weight).mean(1) * world.scale.sum() / size).mean()
        tune.zero_grad()
        (-gain).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        tune.step(), plan.step()
        if watch is not None and (turn % 25 == 24 or turn == turns - 1):
            notes.append({"turn": turn + 1, "reward": float(gain), **watch(net)})
    return net, notes


def learn_by_trying(
    world: World,
    practice: Practice,
    net: Pricer | None = None,
    graph: bool = True,
    rounds: int = 2,
    width: int = 64,
    turns: int = 150,
    batch: int = 8,
    rate: float = 1e-3,
    clip: float = 0.2,
    trace: float = 1.0,
    looks: int = 4,
    pieces: int = 6,
    courage: float = 0.0,
    seed: int = s.SEED,
    watch=None,
) -> tuple[Pricer, list[dict]]:
    """Model-free: proximal policy optimisation (PPO). The agent only sees what came of its prices, and never the equations of the city."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = net or Pricer(width, rounds, graph)
    tune = torch.optim.Adam(net.parameters(), lr=rate)
    plan = torch.optim.lr_scheduler.LinearLR(tune, 1.0, 0.1, total_iters=turns)
    notes = []
    for turn in range(turns):
        with torch.no_grad():
            days = practice.draw(batch, rng)
            run, calm = drive(net, world, **days, rng=rng), drive(net, world, **days)
        # the yardstick: what the same days bring without trying anything. Crowded zones shout, so every zone is brought to one loudness
        reward, value = shaped(world, run) - shaped(world, calm), run["value"]
        loud = reward.std(1, keepdim=True).clamp(min=1e-4)
        heed = ((loud * world.scale).sqrt() / (loud * world.scale).sqrt().mean()).clamp(max=4).expand_as(reward)
        size = (calm["earned"].abs() + calm["queueing"]).sum((1, 2), keepdim=True)
        heed = heed * size.mean() / size
        reward = reward / loud
        after = torch.cat([value[:, 1:], torch.zeros_like(value[:, :1])], 1)
        surprise, gained, total = reward + after - value, torch.zeros_like(value), torch.zeros_like(value[:, 0])
        for h in range(value.shape[1] - 1, -1, -1):
            total = surprise[:, h] + trace * total
            gained[:, h] = total
        goal = gained + value
        gained = (gained - gained.mean()) / (gained.std() + 1e-8)
        said = lambda mean: -0.5 * ((run["wish"] - mean) / net.spread.exp()) ** 2 - net.spread
        old = said(run["mean"]).detach()
        flat = [x.flatten(0, 1) for x in (run["seen"], run["wish"], old, gained, goal, heed)]
        for _ in range(looks):
            for part in torch.randperm(len(flat[0]), generator=rng).chunk(pieces):
                seen, wish, before, edge, aim, weight = (x[part] for x in flat)
                mean, judged = net(seen, world.roads)
                ratio = (-0.5 * ((wish - mean) / net.spread.exp()) ** 2 - net.spread - before).exp()
                actor = -(torch.minimum(ratio * edge, ratio.clamp(1 - clip, 1 + clip) * edge) * weight).mean()
                loss = actor + 0.5 * ((judged - aim) ** 2 * weight).mean() - courage * net.spread
                tune.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                tune.step()
        plan.step()
        if watch is not None and (turn % 10 == 9 or turn == turns - 1):
            notes.append({"turn": turn + 1, "reward": float(shaped(world, calm).sum(1).mean() / 2), "spread": float(net.spread.exp()), **watch(net)})
    return net, notes


def live_run(
    net, world: World, days: list[int], expected: torch.Tensor, growth: float = 1.0, truth: Drivers | None = None, orders: Orders | None = None, changed: bool = False
) -> dict[str, torch.Tensor]:
    """Real days in a row. The forecasts come from the demand agent. truth: the drivers are others than the agent believes, either because
    I measured them wrongly (then they were like that all the time), or because they have changed since."""
    t = world.twin
    needs = (t.needs if truth is None or changed else t.take_prices_out(truth))[days].flatten(0, 1)[None] * growth
    idle = torch.minimum(t.idle[days].flatten(0, 1)[None] * growth, t.piles)
    with torch.no_grad():
        run = drive(net, world, needs, idle, expected[days].flatten(0, 1)[None] * growth, drivers=truth, orders=orders)
    return {k: v[0].reshape(len(days), 24, *v.shape[2:]) for k, v in run.items() if k != "last"}
