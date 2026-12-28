"""The agent packed for travelling: its weights and a few totals of every zone, in one small file (model/agent.npz).

The web service, and the small copy on my website, need nothing else. No original data is inside, only what an ordinary day looks like."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import settings as s
from .agent import Orders, Pricer, World
from .demand import AHEAD
from .twin import Drivers, State, Twin, erlang_wait

HOME = Path(__file__).resolve().parents[2] / "model" / "agent.npz"
WORLD = ("roads", "facts", "scale", "left", "far", "plan")
CITY = ("piles", "kw", "usual_price", "ordinary", "bill")


def pack(world: World, net: Pricer, station: np.ndarray, path: Path = HOME) -> Path:
    t, z = world.twin, world.twin.city.zones
    path.parent.mkdir(parents=True, exist_ok=True)
    days = list(s.LEARN)
    small = lambda x: np.asarray(x, dtype=np.float32)
    np.savez_compressed(
        path,
        zone=z["zone"].to_numpy(), lon=small(z["lon"]), lat=small(z["lat"]), centre=z["centre"].to_numpy(int), station=small(station), flows=small(t.flows),
        need=small(t.needs[days].mean(0)), idle=small(t.idle[days].mean(0)), today=small(t.price0[days].mean(0)),
        drivers=np.array([t.drivers.react, t.drivers.late, t.drivers.wait, t.drivers.back, t.drivers.next_door]),
        shape=np.array([net.read.out_features, len(net.talks), int(net.graph)]),
        **{k: small(getattr(t, k)) for k in CITY}, **{f"world_{k}": small(getattr(world, k)) for k in WORLD}, **{f"net_{k}": small(v) for k, v in net.state_dict().items()},
    )  # fmt: skip
    return path


class Desk:
    """Answers one question: what should a kilowatt hour cost in every zone during the next hour?"""

    def __init__(self, path: Path = HOME):
        box = np.load(path)
        t, w = Twin.__new__(Twin), World.__new__(World)
        f = lambda k: torch.tensor(box[k], dtype=torch.float32)
        for k in CITY:
            setattr(t, k, f(k))
        for k in WORLD:
            setattr(w, k, f(f"world_{k}"))
        t.n, t.tariff, t.flows, t.drivers = len(box["zone"]), torch.tensor(s.TARIFF, dtype=torch.float32), f("flows"), Drivers(*map(float, box["drivers"]))
        t.wait_table = torch.tensor(np.stack([erlang_wait(box["station"], np.full(t.n, u)) for u in np.linspace(0, 1, Twin.LEVELS)]), dtype=torch.float32)
        w.twin, w.high = t, t.highest()
        width, rounds, graph = map(int, box["shape"])
        self.net = Pricer(width, rounds, bool(graph)).eval()
        self.net.load_state_dict({k[4:]: f(k) for k in box.files if k.startswith("net_")})
        self.world, self.twin = w, t
        self.zones = [int(v) for v in box["zone"]]
        self.place = {z: i for i, z in enumerate(self.zones)}
        self.need, self.idle, self.today = f("need"), f("idle"), f("today")
        self.lon, self.lat, self.centre = box["lon"], box["lat"], box["centre"]

    def ordinary_forecast(self, hour: int) -> torch.Tensor:
        """What is expected on an ordinary day, as a share of the piles (zones, 6)."""
        load = self.need / self.twin.piles
        return torch.stack([load[(hour + k) % 24] for k in range(AHEAD)], -1)

    def ordinary_spent(self, hour: int, promise: float = 1.0) -> torch.Tensor:
        """How much of the promise is gone by this hour if the day went as planned: the plan of the best timetable."""
        t, budget = self.twin, promise * self.twin.bill
        start = budget.clone()
        for h in range(hour):
            budget = budget - self.world.lawful(budget / self.world.left[h].clamp(min=1e-6) + self.world.plan[h], h, budget) * t.ordinary[h]
        return start - budget

    def prices(
        self,
        hour: int,
        expected: torch.Tensor | None = None,
        spent: torch.Tensor | None = None,
        state: State | None = None,
        load: torch.Tensor | None = None,
        idle: torch.Tensor | None = None,
        orders: Orders | None = None,
    ) -> dict[str, torch.Tensor]:
        """The prices of the next hour, and how much of the promise is left afterwards. Whatever isn't given is taken from an ordinary day."""
        t, w, orders = self.twin, self.world, orders or Orders()
        expected = self.ordinary_forecast(hour) if expected is None else expected
        idle = self.idle[hour] if idle is None else idle
        load = expected[:, 0] + idle / t.piles if load is None else load
        state = state or State(torch.zeros(t.n), torch.zeros(t.n), t.usual_price)
        budget = orders.promise * t.bill - (self.ordinary_spent(hour, float(orders.promise)) if spent is None else spent)
        with torch.no_grad():
            seen, allowed = w.look(hour, budget, expected, idle / t.piles, state, load, orders)
            wish, _ = self.net(seen, w.roads)
        price = w.lawful(allowed + w.plan[hour] + wish, hour, budget)
        return {"price": price, "left": budget - price * t.ordinary[hour], "highest": w.high[hour].expand(t.n), "allowed": allowed}
