# Model card

**What it does.** Once an hour it names a price for a kilowatt hour in each of 247 zones of Shenzhen, valid for the next hour. It knows how full the zones are, what the demand agent expects for the next six hours, what the grid asks, and how much of today's purse is left.

**What it is.** A graph neural network with 41,475 numbers, shared by all zones, on top of a fixed timetable found by linear programming. Behind it stands a projection that no weight can get past. It was trained by reinforcement learning, through a practice city that can be differentiated, for 300 rounds. All settings are in `src/ev_pricing/settings.py` and `src/ev_pricing/jobs.py`, and how they were found stands in `reports/agent_tuning.csv`.

**What it learnt from.** 23 days of June and July 2022 (ST-EVCDP), 18,061 public piles. The drivers of the practice city are calibrated on 339 real changes of a price: one yuan more loses 93% of the cars after an hour (error 15). Of those who are put off, 35% wait for a better hour and 7% go next door.

**What it may never do**, whatever its weights say:

- ask more than the law allows (0.80 yuan on top of the electricity), or anything outside of 0.25 to 1.47 yuan.
- make an ordinary day dearer than today, in any zone, on any day. A stricter promise can be ordered, a looser one is refused.
- see a person. The service has no field for one, so everybody in a zone pays the same.

**How well it does**, in the exam week, simulated, against today's prices:

| Cars | Gain a day, margin and shorter queues | Best timetable (linear programming) | Drivers gain by the prices | Hours of waiting | Zone-hours above 80% |
|---|---|---|---|---|---|
| ×1 | **+15,700 yuan** | +12,500 yuan | +16,500 yuan | −2% | 54 → 50 |
| ×1.5 | **+274,200 yuan** | −114,400 yuan | +26,200 yuan | −37% | 646 → 586 |
| ×2 | **+673,200 yuan** | −380,800 yuan | +3,500 yuan | −23% | 1608 → 1496 |

With more cars the gain is time: at ×1.5 the margin is 3.2% *lower* than with today's prices, and the agent is worth it if an hour of waiting is worth more than about 3 yuan (compared with today's prices) or 4 yuan (compared with the timetable).

With forty other kinds of drivers that would fit the data as well, the gain lies between +12,600 and +19,700 yuan a day in nine of ten cases.

**What is assumed, since the data doesn't say it.** An hour of waiting is worth 40 yuan. A car takes at most 60 kW on average. How long people wait follows from how full it is (Erlang), and nobody waits longer than an hour. The price of electricity is the tariff of July 2022, and one operator runs all stations. All of it can be changed.

**Who loses.** In 63 of the 247 zones drivers are worse off than today, prices and queues together, by 7,742 yuan a day in total, against 24,761 that they gain elsewhere. Somebody who can only charge at a dear hour pays more than today, even if the ordinary day doesn't.

**Don't use it for**

- another city or another year without measuring the drivers again. One summer month says nothing about a winter.
- a price without the promise. Then it finds the oldest trick, which is to be expensive.
- single persons, for whom it was never made.
- saying how long people really wait. Queues aren't in the data.

**When to stop trusting it.** When the bell rings (the third agent, every evening), when an ordinary bill anywhere is above today's, or when the hours of waiting rise by more than a tenth in the first week. Then today's prices come back. The best timetable is a good second choice only while there aren't many more cars than in 2022.
