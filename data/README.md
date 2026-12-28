# Where the data comes from

Nothing of the original data is in this repository, only totals and results. To run everything again, get the files and put them into `data/raw/`,
or leave them where they are and name the folder in `EV_DATA` (and `EV_SESSIONS` for the second one).

| What | Where | Files | Licence |
|---|---|---|---|
| **Shenzhen**, 19 June to 18 July 2022: 247 traffic zones with 18,061 public charging piles, every five minutes | [IntelligentSystemsLab/ST-EVCDP](https://github.com/IntelligentSystemsLab/ST-EVCDP) | `information.csv`, `time.csv`, `occupancy.csv`, `duration.csv`, `volume.csv`, `price.csv`, `adj.csv`, `distance.csv`, `stations.csv` | MIT |
| **A campus in California**, 2018: 16,304 single visits to charging points | [ACN-Data](https://ev.caltech.edu/dataset) | `acndata_sessions.json.xlsx` | free for research, cite the paper |

- H. Qu, H. Kuang, Q. Wang, J. Li and L. You (2024). *A physics-informed and attention-based graph learning approach for regional electric vehicle charging demand prediction.* IEEE Transactions on Intelligent Transportation Systems.
- H. Kuang, H. Qu, K. Deng and J. Li (2024). *A physics-informed graph learning approach for citywide electric vehicle charging demand prediction and pricing.* Applied Energy.
- Z. J. Lee, T. Li and S. H. Low (2019). *ACN-Data: analysis and applications of an open EV charging dataset.* e-Energy '19.

**Not in the data, and put in by me** (all in [`settings.py`](../src/ev_pricing/settings.py), all changeable):

- *The price of electricity for a station.* The hours come from the city's notice of the tariff, the four prices from the press of July 2022.
- *The legal limit of the service fee*, 0.80 yuan per kWh, in force in Shenzhen since July 2018.
- *What an hour of waiting is worth to a driver*, 40 yuan. This one is my assumption.
