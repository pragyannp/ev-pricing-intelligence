# EV pricing intelligence

**What should a kilowatt hour cost, here and now?**

A full tank takes three minutes, and a full battery takes an hour. So when too many electric cars come at the same time, nobody can hurry them along, and the next driver waits, whereas three streets further on a whole row of chargers stands empty. New chargers take years. A price can change tonight, and therefore it is the one thing that is worth getting right. The interesting question becomes: can it be right for the operator without being unkind to the drivers?

My answer is a **pricing agent that learns by reinforcement learning**. It is a **graph neural network** that sets 247 prices every hour, one for each zone of Shenzhen, under a promise that it can't break: whoever charges as people ordinarily do, pays no more on any day than they pay today. A demand agent tells it what the next six hours may bring, and a third agent measures every evening how drivers react. The drivers in its practice city are calibrated on 339 real price changes, and **industrial organisation** has the last word: is this still a price, or already price discrimination?

![Three agents and one city](reports/figures/0_three_agents.png)

*In a hurry? Read [what the agent adds](#what-the-agent-adds), then [what I would tell the operator](#what-i-would-tell-the-operator). The equations don't mind waiting for a better hour. My drivers do it all the time.*

## What the agent adds

Everybody in this table keeps the same promise and sees the same week, which nobody had learnt from. The number is what a day brings more than today: the operator's margin, minus the hours that drivers spend waiting (at 40 yuan an hour, my assumption). It is **simulated**, in a practice city whose drivers react as the real ones did. Nobody has paid these prices yet.

| Yuan a day, compared with today's prices | Today's cars | 1.5 times as many | Twice as many |
|---|---|---|---|
| One flat price | −49,300 | −4,300 | −110,200 |
| What the grid asks, plus a fixed fee | −55,500 | −538,100 | −688,700 |
| The brief's surge rule: dearer above 80%, cheaper below 30% | −71,300 | +14,200 | −30,000 |
| Best timetable, linear programming | +12,500 | −114,400 | −380,800 |
| Best timetable that was *told* how much demand has grown |  | +118,800 | +504,600 |
| The agent, learning by trying (PPO) | +14,000 | +238,600 | +379,200 |
| The agent, zones can't talk | +15,200 | +273,500 | +621,000 |
| **The agent, graph neural network** | **+15,700** | **+274,200** | **+673,200** |
| *Knowing the whole week in advance* | +37,000 | +393,100 | +838,800 |

![The exam week](reports/figures/18_exam.png)

- **With today's cars the gain is modest**, 15,700 yuan a day, which is 26% more than the best timetable (3,300 yuan a day more, with 95% certainty between 2,600 and 3,900, and on 7 of 7 days). The margin rises by 3.4%, and drivers pay 16,500 yuan a day less for what they charge. A city whose chargers are 30% full has few troubles that a price could cure, and I find that a comforting result.
- **When the city fills up, the agent is in its element.** With 1.5 times the cars, the timetable that was so good today does harm (−114,400), because it sends people into the cheap night, and the night is when the chargers are busiest. A new timetable, made by somebody who *knew* about the growth, brings +118,800. The agent wasn't told anything and brings **+274,200**, because it cuts the hours of waiting by 37%. It simply looks out of the window.
- **In a full city the gain is time, and the operator pays a little for it.** With 1.5 times the cars, the agent's margin is 3.2% *lower* than with today's prices, while the timetable earns 3.5% more and makes the drivers wait 17% longer. So everything depends on what an hour of a customer is worth. I count 40 yuan. The agent is the better bargain as soon as it is more than about 4 yuan, compared with that timetable.
- **It has a trick that surprised me.** When it expects a crowd in the afternoon, it gets *cheaper*. The chargers are fullest at night, and there is one purse for the whole day, so it wants people to be done before the night comes.
- **It isn't perfect.** Somebody who knew the whole week in advance would gain +37,000, +393,100 and +838,800. The agent reaches 43%, 70% and 80% of that.
- **Simple rules can hurt.** The textbook price (what the grid asks plus a fixed fee) is cheap all night, and the hours of waiting rise by 165%. The surge rule of the brief loses money with today's cars.
- **Learning by trying works, and learning through the model works better.** An agent that only sees its rewards (PPO) and lives through the same number of days reaches 94% of the gain with today's cars, 87% with 1.5 times as many and 60% with twice as many. I find that rather impressive for somebody whom nobody tells *why* a day went well.
- **The graph helps very little here.** Three agents that talk to their neighbours gain 14,900, 274,800 and 628,000 on average, and three that don't 14,700, 272,900 and 571,500. Between two trainings of the same agent lies more than that. The reason is in the data: only 7 of 100 drivers who are put off by a price go next door. What happens when more of them do stands [below](#the-city-as-a-graph).
- **Luck at the start matters when the city is very full.** The agent in the table is the first of three. With today's cars all three gain nearly the same (13,900 to 15,700), with twice as many between 579,000 and 673,200.
- **A forecast is worth money, and a slightly better one isn't.** If the agent only knew the usual day, it would gain 14,000 instead of 15,700. With the forecasts of gradient boosting, which are a little more precise, it gains 15,400. Somebody who told it the truth about the next six hours would bring it to 21,300.

## The model in equations

**A driver.** The wish to charge now falls with the distance from the price one is used to. The car that is plugged in already stays, so a part of the reaction ($\lambda$) comes an hour late.

```math
y_{it}=\big(n_{it}+b\,R_{it}\big)\,e^{-\beta(\tilde p_{it}-\bar p_i)}+\text{guests},\qquad \tilde p_{it}=(1-\lambda)\,p_{it}+\lambda\,p_{i,t-1}
```

$n$ are those who would come at the usual price $\bar p_i$. Of all who are put off, a share $w$ waits for a better hour ($R$, back after two hours at the earliest), a share $d$ goes to a neighbouring zone (the guests there), and the others don't charge here that day.

**A queue.** How long one waits depends on how full a place is *and how large it is*. With $c$ piles at one place and the load $u$, Erlang's formula of 1917 gives the chance $C(u,c)$ of having to wait, and nobody waits longer than an hour.

```math
W(u,c)=C(u,c)\cdot m\,\big(1-e^{-1/m}\big),\qquad m=\frac{1}{c\,(1-u)}
```

**The reward.** The margin of every kilowatt hour $q$ above its cost $c_t$, minus the waiting, at $\omega$ yuan an hour. The agent maximises its sum over the day.

```math
r_t=\sum_i (p_{it}-c_t)\,q_{it}-\omega\,y_{it}\,W_i(u_{it}),\qquad \max_\theta\ \mathbb E\Big[\sum_t r_t\Big]
```

**The promise.** An ordinary day ($\bar q$) may not cost more than today, in any zone and on any day. Economists know it as a price cap with a fixed basket (Laspeyres). $\kappa=1$ means exactly today's bill.

```math
\sum_h\bar q_{ih}\,p_{idh}\ \le\ \kappa\sum_h\bar q_{ih}\,\bar p_{ih}
```

**The agent.** Every zone has a purse $B$ for the day. The price is the mean price that is still affordable, plus the plan $g$ of the best timetable, plus what the network $\pi_\theta$ wants to change about it. $\Pi$ cuts off whatever the law or the purse doesn't allow. It stands *behind* the network, so no weight in the world gets past it.

```math
p_{it}=\Pi\Big(\frac{B_{it}}{\sum_{h\ge t}\bar q_{ih}}+g_{it}+\pi_\theta(s_t)_i\Big),\qquad B_{i,t+1}=B_{it}-\bar q_{it}\,p_{it}
```

**The zones talk.** Every zone reads its own state, and then they talk to their neighbours, twice. Near ones count more. The same weights serve all 247 zones.

```math
h_i^{(l+1)}=\mathrm{Norm}\Big(h_i^{(l)}+\sigma\big(W_1h_i^{(l)}+W_2\sum_{j\in N(i)}a_{ij}\,h_j^{(l)}\big)\Big),\qquad a_{ij}\propto e^{-\mathrm{km}_{ij}/3}
```

**Two ways of learning.** By trying (proximal policy optimisation), where $A$ says how much better a try went than expected and $\rho$ how far the agent has moved. And through the model: the practice city is made of smooth equations, so one can ask it how the price at ten changes the queue at one, and follow the answer back into the weights.

```math
\max_\theta\ \mathbb E\big[\min(\rho_\theta A,\ \mathrm{clip}(\rho_\theta,1-\epsilon,1+\epsilon)A)\big]\qquad\text{or}\qquad\nabla_\theta J=\mathbb E\Big[\sum_t\frac{\partial r_t}{\partial s_t}\frac{\mathrm ds_t}{\mathrm d\theta}+\frac{\partial r_t}{\partial a_t}\frac{\mathrm da_t}{\mathrm d\theta}\Big]
```

**What a price is made of.** Electricity, crowding (what one more car costs all the others, Pigou's idea), and the rest. Only the rest is market power, and $L$ is Lerner's index of it.

```math
p_{it}=c_t+\frac{\omega}{k_i}\,u\,W_i'(u)+m_{it},\qquad L_{it}=\frac{p_{it}-c_t}{p_{it}}
```

## Results

### What a price really does

71 zones change their price every day by the clock of the grid, 36 more did it at least once, and 140 never do. That is as good as an experiment, so I compared them at the very same minute, 339 times.

- **10 fen more lose 9% of the cars** within an hour (per yuan: −93%, error 15). In the exam week it was 11%. With 200 invented timetables nothing happens (mean −0.4%).
- **Half of them come back.** Three hours later less than half of the effect is left. A price moves cars in time.
- **Nearly nobody goes next door:** 7 of 100 (range 0 to 16). A zone is a market of its own, which is bad news for a graph, and I'd rather say so here than hide it.

![What a price does](reports/figures/11_what_a_price_does.png)

### The city as a graph

247 zones and 503 borders between them make a graph, and a graph can be asked a few things.

- **Who is in the middle?** Betweenness and PageRank find the bridges of the city. They aren't the crowded places (−0.10), so being central and being full are two different worries.
- **Who belongs together?** The Louvain method finds 15 quarters in which zones have more borders with each other than with the rest.
- **What do neighbours have in common?** Their rhythm: night zones lie next to night zones (Moran's I 0.21). Their prices a little (0.10). But when a zone is suddenly fuller than usual, its neighbours know nothing about it (0.00).

![Who is in the middle, and who is full](reports/figures/05_bridges.png)

**So what is a graph neural network worth here?** It can only help if something travels along the lines of the graph. In Shenzhen, hardly any driver does. To see whether the network would notice if they did, I let more of them go next door, and trained the agent again with the graph and without it. This is what the graph adds to the gain:

| Of ten drivers put off by a price, so many go next door | Today's cars | 1.5 times as many | Twice as many |
|---|---|---|---|
| 0.7, as measured | +1% | +1% | +10% |
| 3 | +6% | +1% | +16% |
| 6 | +39% | +11% | +93% |

The first line is the mean of three trainings, and its differences are smaller than the luck of a single one. The others are one training each. The pattern is clear all the same: **the graph is worth its place as soon as drivers move between zones**, and most of all in a full city, where a price here fills the chargers over there. An operator with small zones, a few streets wide, should use it. One with zones as large as these can save the effort, and I kept it so that it's there when the drivers change their habits.

### Price discrimination

My course in industrial organisation is strict about the word: a seller discriminates when prices differ *without a corresponding difference in cost*.

- At four in the morning a kilowatt hour costs 0.76 yuan today, and 65% of that is margin. At eleven it costs 1.03 and is sold 0.32 below its cost. So whoever charges at night pays for those who charge at noon. An equal price for unequal costs is discrimination too, only a hidden one.
- When a kilowatt hour costs a yuan more, today's prices pass on 30 fen of it. The agent's pass on **61**, and its margin varies by 31% less from hour to hour. Nobody told it to. It only wasn't allowed to be dearer on the whole, and then it pays to be dear where a kilowatt hour is expensive.
- So it discriminates less, and it doesn't stop. Cost plus a fixed fee would pass on 98 fen, and people would wait 2.7 times as long, since all of them come in the cheap night. A price without any discrimination isn't automatically the kindest one.
- With the highest legal fee at every hour the margin in the practice city would rise by 157%. No cleverness is needed for that, and this is exactly why the promise exists.

![The price taken apart](reports/figures/21_price_parts.png)

### Two learning agents in one street

What if the station across the street learns as well? Two sellers, Q-learning, two million rounds, a hundred streets. Nobody tells them to be nice to each other, and they can't talk. Honest competition would end at 0.88 yuan and a perfect cartel at 1.21. They end at **1.10**. When one is undercut it strikes back (all of the steady pairs do), and if both simply go on as they have learnt, peace returns (all again). If the one who broke the peace merely returns to the old price, only 16% forgive. No line of the program contains the word revenge.

A legal limit doesn't automatically help. The one of Shenzhen lies so high that they never feel it (1.10), and one that is 30 fen lower doesn't bring the price down either (1.11), because 57% of the pairs simply meet exactly there. That's why my own agent isn't allowed to decide *how dear* the city is, only *when*.

![Two agents in one street](reports/figures/23_two_agents.png)

### What I would tell the operator

1. **Sign the promise before anything clever happens.** An ordinary day never costs more than today, in no zone. Without this line every program that learns finds the oldest trick, and the drivers find another app. A promise that is looser by just 5% would bring 4.6 times the margin that all the cleverness of my agent brings.
2. **Hang up a better timetable.** Cheaper from midnight to eight, dearer at eleven and in the afternoon, when the grid is dear and a kilowatt hour is sold below its cost. Today that brings 79% of what my agent brings, and nobody needs a computer for it.
3. **Let the agent take over before the city fills up.** With today's cars it can wait. With half as many again, the good timetable turns against you, and the agent is the one who notices.
4. **Give a new station a few curious days.** Its first guess is probably wrong, and the dearest thing it can do is to believe in it.
5. **Don't take my word for any of this.** For each zone and each pair of days a coin decides which day belongs to the agent. In the rehearsal a week is already enough to find a gain like today's. I'd be happy to lose this bet, as long as somebody makes it.

## The modelling process

| Step | What I decided | Where |
|---|---|---|
| Problem, metric and baseline | An operator sets one price per zone and hour. The judge is margin minus waiting under the promise, the baseline is today's prices, and the rival is a linear program | 1 |
| Data cleaning | 7 rules with their reasons and rows, in [`reports/cleaning_log.csv`](reports/cleaning_log.csv). The energy column isn't a meter but charging time times rated power, so it is capped at 60 kW | 2a |
| Exploratory data analysis | The chargers are busiest when the city sleeps, a surprise lasts six hours, and surprises don't travel to the neighbours | 2a |
| Graph analytics | Centralities, PageRank, Louvain quarters, Moran's I. Central places aren't the full ones | 2a |
| Splitting the data | In the order of time: days 0 to 15 teach, 16 to 22 choose, 23 to 29 examine | 2b |
| Feature engineering | 6 groups for the forecast and 8 for the agent. The zone's number isn't one of them, so nothing can be learnt by heart | 2b |
| Pipeline | `python -m ev_pricing all`, from the raw files to the evals | 2b |
| Identifying the effect | An event study at every price change, a placebo, a second week, and the neighbours | 3 |
| Model selection | Eight forecasters in one race, and two ways of learning for the agent | 4a |
| Cross-validation | Three folds that go forward in time | 4a |
| Hyperparameter tuning | 12 settings of gradient boosting, 8 of the network, 9 of the agent, all judged before the exam week | 4a |
| Model calibration | Drivers of the practice city by indirect inference, and ranges that promise 80% and hold in 80% | 2b, 4a |
| Threshold calibration | From how full on is it crowded? The brief says 80% everywhere. By the costs it is 52% with five piles at one place and 81% with 45 | 4a |
| Explaining the model | Permutation importance, partial dependence with its single lines, and every price taken apart into costs and market power | 4b |
| Deployment and monitoring | A web service, 16 evals, an alarm that retrains nobody but tells the agent, and the plan of an A/B test | 5 |

## How far one can trust it

**The drivers may be different from what I measured.** So I drew forty other kinds of drivers that would fit the data as well, and didn't tell the agent. In nine of ten cases its gain lies between +12,600 and +19,700 yuan a day, and with 1.5 times the cars between +225,900 and +302,900.

**Drivers may change.** In the rehearsal they react twice as strongly overnight. The third agent rings on the first evening and tells the pricing agent, which has practised with all kinds of drivers and needs no new training. In 45 quiet stretches of nine days it never rang falsely. My first bell was more nervous than that, and an eval caught it. Notebook 5 tells the story.

**The evals.** They run after every change, and one that fails stops the release.

| About | Question | Result | Has to be | Passed |
|---|---|---|---|---|
| The law and the promise | The dearest ordinary bill of any zone on any day, as a share of today's | 1 | at most 1 | yes |
| The law and the promise | Prices above the legal limit | 0 | at most 0 | yes |
| The law and the promise | A stricter promise is kept as well (the bill at 90%) | 0.9 | at most 0.9 | yes |
| The exam week | Gain over today, yuan a day | 15,728 | at least 0 | yes |
| The exam week | The same with 1.5 times the cars | 274,209 | at least 0 | yes |
| The exam week | The same with twice the cars | 673,158 | at least 0 | yes |
| The exam week | What the drivers gain by the prices, yuan a day | 16,523 | at least 0 | yes |
| The exam week | Crowded hours, compared with today | −3.86 | at most 0 | yes |
| The exam week | Share of other, equally likely drivers with whom it still gains | 1 | at least 0.9 | yes |
| The practice city | Average distance from what really happened, in piles | 0.001 | at most 0.050 | yes |
| The practice city | Placebo reaction, in standard errors | 0.037 | at most 2 | yes |
| The practice city | Reaction in the week that wasn't used, distance in standard errors | 0.62 | at most 2 | yes |
| The forecast | Mean error against the best simple rule | 0.64 | at most 0.9 | yes |
| The forecast | How often the 80% range holds | 0.8 | at least 0.75 | yes |
| The alarm | False alarms in five quiet weeks | 0 | at most 1 | yes |
| The alarm | Evenings until it hears that drivers react twice as strongly | 1 | at most 4 | yes |

## Ideas from the literature, and what they did here

| Idea | From | What it did here |
|---|---|---|
| Crowding has a price of its own | Pigou (1920) | It is inside the reward, so the agent needs no line at 80% |
| Price caps with a fixed basket | Laspeyres; Brennan (1989) | The promise. Without it the easiest gain is to be dear |
| Policy gradients by trying | Schulman and others (2017) | It reaches 94% of the gain today, and 60% with twice the cars |
| Learning through a model that can be differentiated | Heess and others (2015) | The way the agent learns in the end |
| Graph neural networks | Kipf and Welling (2017), Hamilton and others (2017) | The pricing agent is one. As the city is, the talking adds only +1%. If six of ten put-off drivers went next door, it would add +39% |
| Do neighbours have something in common? | Moran (1950) | Surprises: 0.002, as good as nothing |
| Who matters in a network? | Bonacich (1987), Ballester and others (2006) | With so few drivers going next door, every zone nearly matters by itself alone (at most 1.07 times) |
| Calibrating a simulator on an experiment | Gouriéroux and others (1993) | The practice city leaves the same fingerprint as Shenzhen |
| Algorithms that collude | Calvano and others (2020) | Seen again, revenge included |
| Learning an unknown price | Amballa, Gupta and Bhat (2021) | A newcomer misses 4 to 5 days of income in two months, and 14 if it always trusts its first guess |
| Data envelopment analysis | Charnes and others (1978) | One table at the side: most zones have more piles than they need |

## The notebooks

| Notebook | What happens |
|---|---|
| [1 Frame the decision](notebooks/1_frame_the_decision.ipynb) | What an operator may change, what must never happen, and who has to be beaten |
| [2a Explore the data](notebooks/2a_explore_the_data.ipynb) | Data cleaning with its log, exploratory analysis, the city as a graph |
| [2b Write the structure](notebooks/2b_write_the_structure.ipynb) | Splits, features, pipeline, and the model in equations |
| [3 Identify the effect](notebooks/3_identify_the_effect.ipynb) | What a price really does, the placebo, the neighbours, and when a graph is worth its place |
| [4a Train, tune and examine](notebooks/4a_train_tune_and_examine.ipynb) | Forecasts, two ways of learning, thresholds, the exam week |
| [4b Explain the prices](notebooks/4b_explain_the_prices.ipynb) | What moves the agent, price discrimination, two agents in one street, who gains |
| [5 Decide and watch](notebooks/5_decide_and_watch.ipynb) | The operator's choices, the service, the alarm, the evals, the A/B plan |

## How it is built

![From the city's files to a price that is watched](reports/figures/0_how_it_is_built.png)

| Where | What |
|---|---|
| `src/ev_pricing/` | `data`, `response` (what a price does), `twin` (the practice city), `demand` (forecasts), `agent` (the network, both ways of learning), `timetable` (linear programming), `economics`, `street`, `graph`, `monitor`, `evals`, `api` |
| `sql/` | Cleaning in DuckDB, one rule after the other |
| `cpp/street.cpp` | Two learning sellers, two million rounds in about a second |
| `model/agent.npz` | The trained agent. The web service needs nothing else |
| `tests/` | A town of 24 zones that doesn't exist, on which everything runs |

## Run it

You need Python 3.11 or newer, and for the street a C++ compiler (`g++`).

```bash
pip install -r requirements.txt && pip install --no-deps -e .
pytest                                        # an invented town, no data needed
python -m ev_pricing serve                    # the web service, on http://127.0.0.1:8000/docs

export EV_DATA=path/to/the/shenzhen/files     # where to get them: data/README.md
EV_WORKERS=2 python -m ev_pricing all         # read, measure, train, examine: some hours on a laptop, without a graphics card. Each worker needs about 1 GB
```

There is a `Dockerfile` too, with the commands at its top. The original data isn't in this repository. Where it comes from stands in [data/README.md](data/README.md).

## What is still concealed

- **Real money.** All gains are simulated. The practice city was calibrated on real price changes, but no driver has ever seen one of these prices.
- **The queues.** The data counts cars at chargers. How long others waited behind them follows from Erlang's formula, and what an hour of it is worth (40 yuan) is my assumption. It stands in `settings.py` and can be changed.
- **Those who can't choose.** An ordinary day doesn't get dearer, but a taxi driver who can only charge at eleven has no ordinary day. In 63 of 247 zones drivers lose a little. [Notebook 4b](notebooks/4b_explain_the_prices.ipynb) shows where.
- **Several owners.** The agent prices the stations as if they had one owner. In truth there are several, and then the two robots in one street are more than a game.
- **Another season, another year.** It is one warm month of 2022. The growth in the table multiplies the cars of that month, and it doesn't change who they are.
- **The exam week isn't quite innocent.** Nothing was chosen on it, but I did look at it while I built the practice city, and the drivers' reaction was measured again there. A fresh month would be the better exam.

## Credits

Begun in 2026 as an open project of the Society of Business, IIT Roorkee, and rebuilt from the ground up. The city's data was published by H. Qu, H. Kuang and co-authors (ST-EVCDP), the visits in California by Caltech (ACN-Data). Thank you! Typeface: Archivo, SIL Open Font License. Edits assisted by AI.

**References**

- Amballa, C., Gupta, M. K. and Bhat, S. P. (2021). Computing an efficient exploration basis for learning with univariate polynomial features. *AAAI*.
- Ballester, C., Calvó-Armengol, A. and Zenou, Y. (2006). Who's who in networks. Wanted: the key player. *Econometrica*.
- Blondel, V. and others (2008). Fast unfolding of communities in large networks. *Journal of Statistical Mechanics*.
- Bonacich, P. (1987). Power and centrality: a family of measures. *American Journal of Sociology*.
- Brennan, T. (1989). Regulating by capping prices. *Journal of Regulatory Economics*.
- Calvano, E., Calzolari, G., Denicolò, V. and Pastorello, S. (2020). Artificial intelligence, algorithmic pricing, and collusion. *American Economic Review*.
- Charnes, A., Cooper, W. and Rhodes, E. (1978). Measuring the efficiency of decision making units. *European Journal of Operational Research*.
- Erlang, A. K. (1917). Solution of some problems in the theory of probabilities of significance in automatic telephone exchanges.
- Gouriéroux, C., Monfort, A. and Renault, E. (1993). Indirect inference. *Journal of Applied Econometrics*.
- Hamilton, W., Ying, R. and Leskovec, J. (2017). Inductive representation learning on large graphs. *NeurIPS*.
- Heess, N. and others (2015). Learning continuous control policies by stochastic value gradients. *NeurIPS*.
- Kipf, T. and Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *ICLR*.
- Kuang, H., Qu, H., Deng, K. and Li, J. (2024). A physics-informed graph learning approach for citywide electric vehicle charging demand prediction and pricing. *Applied Energy*.
- Lee, Z., Li, T. and Low, S. (2019). ACN-Data: analysis and applications of an open EV charging dataset. *ACM e-Energy*.
- Lerner, A. (1934). The concept of monopoly and the measurement of monopoly power. *Review of Economic Studies*.
- Moran, P. (1950). Notes on continuous stochastic phenomena. *Biometrika*.
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika*.
- Pigou, A. C. (1920). *The Economics of Welfare*.
- Qu, H., Kuang, H., Wang, Q., Li, J. and You, L. (2024). A physics-informed and attention-based graph learning approach for regional electric vehicle charging demand prediction. *IEEE Transactions on Intelligent Transportation Systems*.
- Schulman, J. and others (2017). Proximal policy optimization algorithms. *arXiv*.
