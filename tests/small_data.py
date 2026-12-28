"""An invented town in the shape of the original files, so that nothing has to be downloaded for the tests.

36 zones on a chessboard, 30 days, every five minutes. What is planted here has to be found again: how drivers react to a price, a counter
that is stuck, one that is silent, and one zone whose kilowatts are too good to be true."""

from pathlib import Path

import numpy as np
import pandas as pd

SIDE, DAYS, REACT, WAIT = 6, 30, 0.9, 0.3
STUCK, SILENT, STRONG = 4, 9, 14  # the zones with a planted mistake
TIMETABLE = np.arange(SIDE * SIDE) % 2 == 0


def write(folder: Path, seed: int = 3) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = SIDE * SIDE
    names = np.arange(100, 100 + n)
    row, col = np.divmod(np.arange(n), SIDE)
    piles = rng.integers(20, 120, n)
    fast = np.where(np.arange(n) % 3 == 0, piles // 2, 0)
    lon, lat = 114.0 + 0.02 * col, 22.5 + 0.02 * row

    hour = np.arange(DAYS * 24)
    clock = hour % 24
    night = 0.22 + 0.14 * np.cos(2 * np.pi * (clock - 1) / 24)
    day = 0.22 + 0.14 * np.cos(2 * np.pi * (clock - 14) / 24)
    level = np.where((col < 3)[None], night[:, None], day[:, None]) * rng.uniform(0.7, 1.3, n)
    noise = np.zeros_like(level)
    for h in range(1, len(noise)):
        noise[h] = 0.8 * noise[h - 1] + 0.02 * rng.normal(size=n)
    need = np.clip(level + noise, 0.02, 0.8) * piles

    steps = np.select([clock < 8, np.isin(clock, [10, 14, 17, 18]), np.isin(clock, [11, 15, 16])], [0.35, 1.10, 1.30], 0.78)
    price = np.where(TIMETABLE[None], steps[:, None] + rng.uniform(0, 0.1, n), rng.uniform(0.7, 1.0, n)[None])
    usual = price.mean(0)
    charging, fresh, ready = np.zeros_like(need), np.zeros(n), np.zeros(n)
    for h in range(len(need)):
        want = np.maximum(need[h] + ready, 0)
        stay = np.exp(-REACT * (price[h] - usual))
        charging[h] = np.minimum(want * stay, piles)
        ready, fresh = fresh, WAIT * want * (1 - stay)
    busy = np.minimum(np.ceil(charging + 0.05 * piles), piles)

    five = lambda x: np.repeat(x, 12, axis=0)
    charging5 = np.clip(five(charging) * (1 + 0.01 * rng.normal(size=(DAYS * 288, n))), 0, piles)
    busy5 = five(busy)
    busy5[288 * 5 : 288 * 7, STUCK] = 7
    charging5[288 * 9 : 288 * 10, SILENT] = 0
    kw = np.where(fast > 0, 45.0, 7.0)
    kw[STRONG] = 200.0

    step = np.arange(1, DAYS * 288 + 1)
    wide = lambda x: pd.DataFrame(np.round(x, 6), columns=names).assign(timestamp=step).set_index("timestamp")
    wide(busy5).to_csv(folder / "occupancy.csv")
    wide(charging5 / 12).to_csv(folder / "duration.csv")
    wide(charging5 / 12 * kw).to_csv(folder / "volume.csv")
    wide(five(price)).to_csv(folder / "price.csv")
    when = pd.date_range("2022-06-19", periods=DAYS * 288, freq="5min")
    pd.DataFrame({"month": when.month, "day": when.day, "year": when.year, "hour": when.hour, "minute": when.minute, "second": 0}).to_csv(folder / "time.csv", index=False)
    centre = ((row == 2) & (col > 1)).astype(int)
    pd.DataFrame(
        {
            "num": np.arange(1, n + 1),
            "grid": names,
            "count": piles,
            "fast_count": fast,
            "slow_count": piles - fast,
            "area": 1.0,
            "lon": lon,
            "la": lat,
            "CBD": centre,
            "dynamic_pricing": TIMETABLE.astype(int),
        }
    ).to_csv(folder / "information.csv", index=False)
    pd.DataFrame(
        {
            "station_id": np.arange(1, 2 * n + 1),
            "latitude": np.tile(lat, 2),
            "longitude": np.tile(lon, 2),
            "fast": np.tile(fast // 2, 2),
            "slow": np.tile((piles - fast) // 2, 2),
            "count": np.tile(piles // 2, 2),
        }
    ).to_csv(folder / "stations.csv", index=False)
    links = ((np.abs(row[:, None] - row) + np.abs(col[:, None] - col)) <= 1).astype(int)
    pd.DataFrame(links, index=pd.Index(names, name="node_id"), columns=names).to_csv(folder / "adj.csv")
    km = 2.1 * np.hypot(row[:, None] - row, col[:, None] - col) * links
    pd.DataFrame(km, columns=names).to_csv(folder / "distance.csv")
    visits(folder, rng)
    return {"piles": piles, "react": REACT, "names": names, "need": need, "price": price}


def visits(folder: Path, rng: np.random.Generator, n: int = 80) -> None:
    """Some single visits in the odd date format of the campus file."""
    came = pd.Timestamp("2018-05-02 08:00") + pd.to_timedelta(rng.uniform(0, 40 * 24, n), unit="h")
    full = came + pd.to_timedelta(rng.uniform(1, 4, n), unit="h")
    left = full + pd.to_timedelta(rng.uniform(0, 5, n), unit="h")
    text = lambda t: t.strftime("%a, %d %b %Y %H:%M:%S GMT")
    pd.DataFrame({"connectionTime": text(came), "disconnectTime": text(left), "doneChargingTime": text(full), "kWhDelivered": rng.uniform(3, 20, n)}).to_excel(
        folder / "acndata_sessions.json.xlsx", index=False
    )
