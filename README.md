# Market-Based Infrastructure and Service Design for UAM

This project implements a two-layer optimization framework for shared urban air mobility (UAM). It couples a heuristic search for vertiport and depot locations with auction-based flight scheduling, passenger assignment, and fare setting.

## How the framework works

### 1. Infrastructure and demand

The outer layer starts with a small network and proposes changes to routes, vertiports, and depots. For each candidate network, it assigns travelers to feasible itineraries through the open sites and estimates their willingness to pay from the resulting travel times and ground access costs. A quick grouping of travelers with compatible time windows estimates ridership and cost recovery. The strongest candidates advance to the auction.

The search retains the network that serves the most riders among those that cover costs at every active site. If all evaluated networks have deficits, it favors the smallest total daily shortfall. The retained network becomes the starting point for the next round.

### 2. Auction and facility pricing

For each shortlisted network, the inner layer builds feasible shared flights from travelers with compatible itineraries and time windows. An ascending-price auction selects flights, assigns passengers, and determines the fare each served passenger pays. A flight is selected when its passengers' payments cover its modeled cost, including facility fees, and each fare is within the passenger's bid.

The resulting flight activity determines projected usage at each vertiport and depot. If a site falls short of its daily cost, the pricing loop adjusts its facility fee and reruns the auction. The verified ridership, fees, and site balances feed back into the network search.

## Numerical example

The framework was developed using a morning commute case study in the U.S. Northeast and Mid-Atlantic, covering major metropolitan areas including Boston, New York City, Philadelphia, and Washington, DC. The study inputs describe travel demand, road access, and candidate vertiport and depot locations.

![Map of candidate origin and destination vertiports, depots, and the automobile road network in the U.S. Northeast and Mid-Atlantic](docs/images/northeast-uam-network.png)

*Study-area map showing candidate facilities and the road network for the drive-alone and two-person carpool subset.*

## Run the model

Use Python 3.12 and install the dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

The planner expects the Northeast inputs under `Samples/US_Northeast/`. Use the following paths relative to that directory.

| Input file | Format |
|---|---|
| `Drive_Network.xlsx` | Excel workbook with `Nodes` and `Arcs` sheets. Nodes have IDs, names, and coordinates. Arcs specify endpoints, travel times, and distances. |
| `Vertiports.csv` | CSV with `GEOID`, `place_name`, `latitude`, `longitude`, `NetworkNodeID`, and `SelectionType`. Node IDs must match the road network. |
| `Depots.csv` | CSV with `DepotID`, `Latitude`, and `Longitude`. |
| `puma_income_distributions.csv` | CSV of weighted household income bins keyed by `Distribution_Key`. |
| `uam_leg_inputs.xlsx` | Excel workbook with a `UAM_Legs` sheet. Each row describes an origin–destination pair, demand by commute mode, itinerary inputs, and income-distribution keys. |

- Put the network, vertiport, and depot files in `raw_inputs/`.
- Put the income distributions in `preprocessed/`.
- Put the UAM leg workbook in `scenarios/cost_mid__battery_1x__profit_zero/preprocessed/`.

The study datasets are supplied separately. With the raw demand and network files in place, `UAM_Input_Generation.py` builds the baseline leg workbook. `Income_Generation.py` builds the income distributions from the Census microdata and geographic inputs. Scenario and flight-candidate assumptions live in `Samples/US_Northeast/input_generation_config.json` and `candidate_generation_config.json`.

Run a short check or the full morning scenario:

```sh
python Run_UAM_Planning.py --sample 4000 --rounds 1 --output outputs/smoke
python Run_UAM_Planning.py --full-dataset --run-all-rounds --output outputs/full_morning_4x
```

The full command uses 15 outer rounds, at most 10 auctions per candidate network, and a 4× morning usage multiplier for facility revenue. Use a new output directory for each run. The output includes `summary.json` for the retained network and `trace.jsonl` for the full search. Resume an interrupted run with the same settings, `--resume <previous-output>`, and a new `--output` path.

## Repository structure

```text
Market_Based_Infrastructure_and_Service_Design_for_UAM/
├── Run_UAM_Planning.py
├── Auction.py
├── Candidate_Generation.py
├── Models.py
├── Income_Generation.py
├── UAM_Input_Generation.py
├── Request_Generation.py
├── Scenario_Configuration.py
├── candidate_generation_config.json
├── Samples/
│   └── US_Northeast/
│       └── input_generation_config.json
├── docs/
│   └── images/
│       └── northeast-uam-network.png
├── requirements.txt
└── README.md
```

### Main scripts

- `Run_UAM_Planning.py` contains the network search, facility pricing, and run commands.
- `Auction.py`, `Candidate_Generation.py`, and `Models.py` define the auction, feasible flight bundles, and their data structures.
- `Income_Generation.py`, `UAM_Input_Generation.py`, `Request_Generation.py`, and `Scenario_Configuration.py` prepare and configure the study inputs.

## Contact

For questions about the UAM framework, study inputs, or running the model, email [Danial Chekani](mailto:danialchekani@arizona.edu) at the [Urban Ecosystems Lab](https://github.com/Urban-Ecosystems-Lab).
