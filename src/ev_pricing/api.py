"""The web service. python -m ev_pricing serve, then http://127.0.0.1:8000/docs"""

from __future__ import annotations

from functools import lru_cache

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import settings as s
from .agent import Orders
from .service import Desk

app = FastAPI(
    title="A price for every charger and every hour", version="1.0.0", description="Prices for the next hour in 247 zones, within the law and within the promise to the drivers."
)


@lru_cache
def desk() -> Desk:
    return Desk()


class Zone(BaseModel):
    """What is known about one zone. Whatever is left out is taken from an ordinary day."""

    model_config = ConfigDict(extra="forbid")
    zone: int
    expected: list[float] | None = Field(None, min_length=6, max_length=6, description="the load expected in this hour and the next five, as shares of the piles")
    spent: float | None = Field(None, ge=0, description="how much of today's ordinary bill has been asked so far, in yuan")


class Question(BaseModel):
    """Nothing about a person can be asked here: a field that isn't on this list is refused."""

    model_config = ConfigDict(extra="forbid")
    hour: int = Field(ge=0, le=23)
    zones: list[Zone] = Field(default_factory=list, max_length=500)
    growth: float = Field(1.0, ge=0.5, le=3.0, description="how many cars come, compared with the summer of 2022")
    promise: float = Field(1.0, ge=0.9, le=1.0, description="the bill of an ordinary day, as a share of today's. It can be made stricter here, never looser")
    waiting: float = Field(40.0, ge=0, le=80, description="what an hour of waiting is worth, in yuan")


class Price(BaseModel):
    zone: int
    price: float
    electricity: float
    highest_allowed: float
    promise_left: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "zones": len(desk().zones), "numbers in the network": sum(p.numel() for p in desk().net.parameters())}


@app.get("/zones")
def zones() -> list[dict]:
    d = desk()
    return [
        {"zone": z, "piles": int(d.twin.piles[i]), "lon": round(float(d.lon[i]), 5), "lat": round(float(d.lat[i]), 5), "bill_of_an_ordinary_day": round(float(d.twin.bill[i]), 2)}
        for i, z in enumerate(d.zones)
    ]


@app.post("/prices")
def prices(question: Question) -> list[Price]:
    d = desk()
    expected = d.ordinary_forecast(question.hour) * question.growth
    spent = d.ordinary_spent(question.hour, question.promise)
    for z in question.zones:
        if z.zone not in d.place:
            raise HTTPException(404, f"zone {z.zone} isn't on the map")
        i = d.place[z.zone]
        if z.expected is not None:
            if not all(0 <= v <= 3 for v in z.expected):
                raise HTTPException(422, "a load is a share of the piles, between 0 and 3")
            expected[i] = torch.tensor(z.expected)
        if z.spent is not None:
            spent[i] = z.spent
    idle = torch.minimum(d.idle[question.hour] * question.growth, d.twin.piles)
    out = d.prices(question.hour, expected, spent, idle=idle, orders=Orders(question.promise, question.waiting / s.HOUR_OF_WAITING))
    wanted = [z.zone for z in question.zones] or d.zones
    cost = float(d.twin.tariff[question.hour])
    row = lambda i, z: Price(
        zone=z, price=round(float(out["price"][i]), 4), electricity=cost, highest_allowed=round(float(out["highest"][i]), 4), promise_left=round(float(out["left"][i]), 2)
    )
    return [row(d.place[z], z) for z in wanted]
