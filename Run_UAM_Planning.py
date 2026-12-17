"""Search UAM networks and adjust facility fees using auction results."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import ceil
import json
from pathlib import Path
import sys
from time import perf_counter


import numpy as np
import pandas as pd

from Auction import solve_auction
from Candidate_Generation import generate_direct_od_candidate_bundles, load_candidate_config
from Models import Request
from Request_Generation import (
    MODE_DEMAND_COLUMNS, MODE_INCOME_KEY_COLUMNS, add_costs_and_wtp,
    add_one_day_time_windows_and_bids, assign_household_incomes,
)
from UAM_Input_Generation import (
    NODE_ID, VERTIPORT_ID, VERTIPORT_SELECTION_TYPE, build_name_to_node,
    haversine_miles, load_depots, load_network, load_vertiports,
    minimum_feasible_cycle, route_value, shortest_paths_from,
)


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "Samples/US_Northeast"
FLOOR = 10.0


def _minutes(value: str) -> float:
    hour, minute = str(value).split(":")[:2]
    return 60.0 * int(hour) + int(minute)


def sample_requests(config, limit, seed):
    path = BASE / "scenarios/cost_mid__battery_1x__profit_zero/preprocessed/uam_leg_inputs.xlsx"
    legs = pd.read_excel(path, sheet_name="UAM_Legs")
    flows = []
    for mode, column in MODE_DEMAND_COLUMNS.items():
        flow = legs.loc[legs[column].astype(int).gt(0)].copy()
        flow["Current_Mode"] = mode
        flow["Income_Distribution_Key"] = flow[MODE_INCOME_KEY_COLUMNS[mode]]
        flow["count"] = flow[column].astype(int)
        flows.append(flow)
    flows = pd.concat(flows, ignore_index=True)
    cumulative = flows["count"].cumsum().to_numpy()
    population = int(cumulative[-1])
    indices = np.sort(np.random.default_rng(seed).choice(population, min(limit, population), replace=False))
    requests = flows.iloc[np.searchsorted(cumulative, indices, side="right")].reset_index(drop=True)
    requests["Request_ID"] = np.arange(len(requests))
    income = pd.read_csv(BASE / "preprocessed/puma_income_distributions.csv", keep_default_na=False)
    return assign_household_incomes(requests, income, config), population


class Planner:
    def __init__(self, args):
        self.args = args
        self.depot_allowance = getattr(args, "depot_allowance", 0.0)
        self.config = json.loads((BASE / "input_generation_config.json").read_text())
        self.config["profit_margin"] = 0.0
        operating = self.config["runtime_parameters"]["uam_operating_costs"]
        operating["selected_cost_level"] = args.cost
        for level in operating["per_flight_cost_levels"].values():
            level.pop("landing_fees", None)
        self.requests, population = sample_requests(self.config, args.sample, args.seed)
        self.population = population
        self.weight = args.demand_multiplier
        self.sample_size = len(self.requests)
        graph, nodes, _ = load_network(BASE)
        names = build_name_to_node(nodes)
        ports = load_vertiports(BASE, set(nodes[NODE_ID].astype(int)))
        ports[VERTIPORT_ID] = ports[VERTIPORT_ID].astype(int)
        self.ports = ports.set_index(VERTIPORT_ID, verify_integrity=True)
        counts = [
            self.requests.groupby(column).size()
            for column in ("Origin_Vertiport_ID", "Destination_Vertiport_ID")
        ]
        self.depots = load_depots(BASE)
        self.destination_ports = set(self.ports.index[self.ports[VERTIPORT_SELECTION_TYPE].str.contains(
            "central_city", case=False, na=False)])
        self.origin_ports = set(self.ports.index) - self.destination_ports
        self.origin_ports = set(sorted(self.origin_ports, key=lambda p: (-counts[0].get(p, 0), p))[:args.origins])
        self.destination_ports = set(sorted(self.destination_ports, key=lambda p: (-counts[1].get(p, 0), p))[:args.destinations])
        self.ports = self.ports.loc[sorted(self.origin_ports | self.destination_ports)]
        self.candidate_config = load_candidate_config(str(ROOT / "candidate_generation_config.json"))
        self.access = {}
        reverse = graph.reverse(copy=False)
        for name in self.requests.Destination.unique():
            times, paths = shortest_paths_from(reverse, names[name])
            options = [(port, route_value(times, paths, int(self.ports.loc[port, "_node_id"]), reverse))
                       for port in sorted(self.destination_ports)]
            self.access["destination", name] = sorted(
                (route[0], route[1], port) for port, route in options if route is not None)
        origins = {name: names[name] for name in self.requests.Origin.unique()}
        for name in origins:
            self.access["origin", name] = []
        for port in sorted(self.origin_ports):
            times, paths = shortest_paths_from(reverse, int(self.ports.loc[port, "_node_id"]))
            for name, node in origins.items():
                route = route_value(times, paths, node, reverse)
                if route is not None:
                    self.access["origin", name].append((*route, port))
        for name in origins:
            self.access["origin", name].sort()

    @lru_cache(maxsize=None)
    def depot_cycle(self, origin, destination, depot):
        return minimum_feasible_cycle(self.ports.loc[origin], self.ports.loc[destination],
                                           self.depot_rows[depot], self.config)

    def cycle(self, origin, destination, depot_ids):
        if not hasattr(self, "prices"):
            depots = self.depots[self.depots.DepotID.astype(str).isin(depot_ids)]
            return minimum_feasible_cycle(self.ports.loc[origin], self.ports.loc[destination], depots, self.config)
        options = (self.depot_cycle(origin, destination, d) for d in depot_ids)
        best = min((x for x in options if x is not None),
                   key=lambda x: (x["cost"] + self.prices[x["depot_id"]], x["depot_id"]), default=None)
        if best is not None:
            return {**best, "cost": best["cost"] + self.prices[origin] + self.prices[destination]
                    + self.prices[best["depot_id"]]}
        return None

    def prepare(self, ports, depots):
        assignments = []
        cycles, minutes = {}, {}
        for origin, destination in self.requests[["Origin", "Destination"]].drop_duplicates().itertuples(index=False):
            for dt, dm, dest in self.access["destination", destination]:
                if dest not in ports:
                    continue
                for ot, om, orig in self.access["origin", origin]:
                    if ot > self.config["origin_vertiport_access"]["maximum_drive_time_minutes"]:
                        break
                    if orig not in ports:
                        continue
                    cycle = self.cycle(orig, dest, depots)
                    if cycle is not None:
                        a, b = self.ports.loc[orig], self.ports.loc[dest]
                        miles = haversine_miles(a.latitude, a.longitude, b.latitude, b.longitude)
                        air = self.config["uam_air_leg"]
                        duration = miles / air["cruise_speed_mph"] * 60 + air["fixed_terminal_time_minutes"]
                        cycles[orig, dest] = {**cycle, "cost": cycle["cost"] + self.depot_allowance + 2 * self.args.fee}
                        minutes[orig, dest] = duration
                        assignments.append((origin, destination, orig, dest, ot, om, dt, dm, miles, duration,
                                            cycle["cost"] + self.depot_allowance, cycle["battery_kwh"]))
                        break
                else:
                    continue
                break
        columns = ["Origin", "Destination", "Origin_Vertiport_ID", "Destination_Vertiport_ID",
                   "Origin_To_Vertiport_Drive_Time_Minutes", "Origin_To_Vertiport_Drive_Distance_Miles",
                   "Destination_Vertiport_To_Destination_Uber_Time_Minutes",
                   "Destination_Vertiport_To_Destination_Uber_Distance_Miles",
                   "UAM_Direct_Distance_Miles", "UAM_Direct_Travel_Time_Minutes",
                   "Full_Cycle_Aircraft_Cost", "Full_Cycle_Battery_Usage_kWh"]
        assigned = self.requests.drop(columns=columns[2:], errors="ignore").merge(
            pd.DataFrame(assignments, columns=columns), on=columns[:2], how="left", sort=False)
        # Keep all original rows through window generation so the seed assigns
        # the same departure and slack draws to each commuter in every trial.
        assigned = add_costs_and_wtp(assigned, self.config)
        assigned["UAM_Direct_Travel_Time_Minutes"] = assigned["UAM_Direct_Travel_Time_Minutes"].fillna(0)
        request_ids = assigned["Request_ID"]
        expanded = assigned.set_index("Request_ID").reindex(range(self.sample_size))
        expanded["UAM_Direct_Travel_Time_Minutes"] = expanded["UAM_Direct_Travel_Time_Minutes"].fillna(0)
        assigned = add_one_day_time_windows_and_bids(expanded, self.config).loc[request_ids].reset_index()
        eligible = assigned[assigned.Time_Saving_Minutes.ge(self.config["runtime_parameters"][
            "request_filters"]["minimum_time_saving_minutes_to_retain"])]
        requests = {r.Request_ID: Request(
            r.Request_ID, int(r.Origin_Vertiport_ID), int(r.Destination_Vertiport_ID),
            _minutes(r.Earliest_Departure), _minutes(r.Latest_Departure),
            _minutes(r.Earliest_Arrival), _minutes(r.Latest_Arrival),
            r.Service_Time_Seconds / 60, r.Bid,
        ) for r in eligible.itertuples()}
        return requests, minutes, cycles


def affordable_routes(p, depots, route_members=None):
    """Count individually affordable routes, including options beyond the assigned pair."""
    vehicle = p.config["uam_air_leg"]
    runtime = p.config["runtime_parameters"]
    drive = runtime["current_drive_cost"]
    uber = runtime["request_generation"]["uber_cost"]
    vot = runtime["willingness_to_pay"]
    rate = drive["fuel_price_per_gallon"]/drive["vehicle_miles_per_gallon"] + drive["maintenance_cost_per_mile"]
    limit = p.config["origin_vertiport_access"]["maximum_drive_time_minutes"]
    minimum = runtime["request_filters"]["minimum_time_saving_minutes_to_retain"]
    legs = {}
    for o in sorted(p.origin_ports):
        for d in sorted(p.destination_ports):
            cycle = p.cycle(o, d, depots)
            if cycle is not None:
                a,b = p.ports.loc[o], p.ports.loc[d]
                duration = haversine_miles(a.latitude, a.longitude, b.latitude, b.longitude)
                legs[o,d] = (duration / vehicle["cruise_speed_mph"] * 60
                             + vehicle["fixed_terminal_time_minutes"],
                             (cycle["cost"] + p.depot_allowance + 2*p.args.fee)/4)
    counts = Counter()
    potential = set()
    for (origin, destination), group in p.requests.groupby(["Origin", "Destination"], sort=False):
        pairs, times, costs = [], [], []
        for dt, dm, d in p.access["destination", destination]:
            egress = uber["initial_fee"] + dt*uber["cost_per_minute"] + dm*uber["cost_per_mile"] if dt or dm else 0
            for ot, om, o in p.access["origin", origin]:
                if ot > limit:
                    break
                if (o,d) in legs:
                    duration, fare = legs[o,d]
                    pairs.append((o,d))
                    times.append(ot+dt+duration)
                    costs.append(om*rate+egress+fare)
        if not pairs:
            continue
        for r in group.itertuples():
            saving = r.Current_Mode_Travel_Time_Minutes - np.asarray(times)
            value = r.Current_Mode_Travel_Distance_Miles*rate + drive["parking_cost"] + drive["toll_cost"]
            if r.Current_Mode == "2_Person_Carpool":
                value *= drive["carpool_cost_share"]
            willingness = value + saving/60*r.Household_Income/vot["annual_work_hours"]*vot["commute_vot_fraction"]
            mask = (saving >= minimum) & (willingness >= costs)
            if mask.any():
                potential.add(r.Request_ID)
                eligible_pairs = [pairs[i] for i in np.flatnonzero(mask)]
                counts.update(eligible_pairs)
                if route_members is not None:
                    for pair in eligible_pairs:
                        route_members.setdefault(frozenset(pair), set()).add(r.Request_ID)
    return counts, potential


def greedy_flights(requests, minutes, cycles):
    by_od = defaultdict(list)
    for request in requests.values():
        by_od[request.origin_id, request.destination_id].append(request)
    ridership = 0
    visits = Counter()
    operating = 0.0
    for od, riders in by_od.items():
        duration = minutes[od]
        price = cycles[od]["cost"]
        def interval(r):
            return (max(r.earliest_departure, r.earliest_arrival - duration),
                    min(r.latest_departure, r.latest_arrival - duration))
        ordered = sorted(((interval(r), r) for r in riders),
                         key=lambda x: (x[0][1], x[1].request_id))
        used = set()
        for index, ((lower, upper), seed) in enumerate(ordered):
            if seed.request_id in used or lower > upper:
                continue
            for size in range(4, 0, -1):
                if seed.bid + 1e-9 < price / size:
                    continue
                group = [seed.request_id]
                if size > 1:
                    for (lo, hi), other in ordered[index+1:]:
                        if (other.request_id not in used and lo <= upper <= hi
                                and other.bid + 1e-9 >= price / size):
                            group.append(other.request_id)
                            if len(group) == size:
                                break
                if len(group) == size:
                    used.update(group)
                    ridership += size
                    visits.update(od)
                    operating += price
                    break
    return ridership, visits, operating


def rank(result):
    if result["recovering"]:
        return 2, result["riders"], -round(result["system_cost"], 2)
    if result["riders"]:
        return 1, -round(result["shortfall"], 2), result["riders"]
    return 0, -round(result["shortfall"], 2), 0


class Search:
    def __init__(self, planner, args, routes, output):
        self.p = planner
        self.args = args
        self.routes = routes
        self.route_members = {}
        self.output = output
        pool = planner.origin_ports | planner.destination_ports
        self.budgets = {i: args.vertiport_budget for i in pool}
        self.budgets.update({d: args.depot_budget for d in planner.depot_rows})
        self.ceilings = {i: args.depot_max if isinstance(i,str) else args.vertiport_max for i in self.budgets}
        self.auctions = 0
        self.screens = 0
        self.network_number = 0

    def log(self, event, **details):
        with self.output.open("a") as f:
            f.write(json.dumps(dict(event=event, **details))+"\n")

    def fees(self, network, incumbent=None):
        old = incumbent["fees"] if incumbent else {}
        return {i: old.get(str(i), FLOOR) for group in network for i in sorted(group)}

    def evaluate(self, network, fees, auction):
        started = perf_counter()
        p = self.p
        p.prices = fees
        ports, depots = network
        requests, minutes, cycles = p.prepare(ports, tuple(sorted(depots)))
        eligible = {i:r for i,r in requests.items()
                    if 4*r.bid + 1e-8 >= cycles[r.origin_id,r.destination_id]["cost"]}
        counts = Counter()
        operating = 0
        if auction:
            self.auctions += 1
            bundles = generate_direct_od_candidate_bundles(eligible, minutes, cycles, p.candidate_config)
            bundles = [b for b in bundles if b.total_bid >= b.total_cost]
            ids = {i for b in bundles for i in b.request_ids}
            served, flights, prices = solve_auction({i:eligible[i] for i in ids}, bundles,
                price_increase_rate=p.candidate_config["auction"]["price_increase_rate"])
            assert all(prices[i] <= eligible[i].bid + 1e-8 for i in served)
            for flight in flights:
                assert sum(prices[i] for i in flight.request_ids) >= flight.total_cost - 1e-8
                ids = (flight.origin_id, flight.destination_id, flight.depot_id)
                counts.update(ids)
                operating += flight.total_cost - sum(fees[i] for i in ids)
            riders = len(served)
        else:
            self.screens += 1
            by_route = defaultdict(dict)
            for i,r in eligible.items():
                by_route[r.origin_id,r.destination_id][i] = r
            riders = 0
            for od, group in by_route.items():
                served, visits, _ = greedy_flights(group, minutes, cycles)
                riders += served
                n = visits[od[0]]
                d = cycles[od]["depot_id"]
                for i in (*od,d):
                    counts[i] += n
                operating += n*(cycles[od]["cost"] - sum(fees[i] for i in (*od,d)))
        sites = {}
        for i, fee in fees.items():
            usage = counts[i]*p.weight
            revenue = fee*usage
            sites[str(i)] = dict(kind="depot" if isinstance(i,str) else "vertiport",
                                 sample_usage=counts[i], projected_daily_usage=usage, fee=fee,
                                 daily_budget=self.budgets[i], revenue=revenue, balance=revenue-self.budgets[i])
        shortfall = sum(max(0,-s["balance"]) for s in sites.values())
        rider_details = {}
        if auction:
            rider_details["served_by_route"] = [
                (flight.origin_id, flight.destination_id, [int(i) for i in flight.request_ids])
                for flight in flights
            ]
        return dict(**rider_details, ports=sorted(ports), depots=sorted(depots), fees={str(i):x for i,x in fees.items()},
                    riders=riders, flights=sum(counts[d] for d in depots), affordable=len(eligible),
                    route_eligible=len(requests), shortfall=shortfall,
                    recovering=bool(riders) and shortfall <= 1e-8,
                    system_cost=operating*p.weight+sum(self.budgets[i] for i in fees),
                    sites=sites, seconds=perf_counter()-started)

    def verify(self, network, start, label, round_number):
        self.network_number += 1
        number = self.network_number
        fees = {i: start["fees"][str(i)] for group in network for i in sorted(group)}
        self.log("network", id=number, move=label, round=round_number, screen=start)
        visited = set()
        best = None
        anchor = None
        stalled = 0
        stop = "fee_trial_limit"
        for step in range(1, self.args.fee_trials + 1):
            if tuple(fees.values()) in visited:
                stop = "repeated_fees"
                break
            visited.add(tuple(fees.values()))
            result = self.evaluate(network, fees, True)
            self.log("auction", network=number, trial=step, result=result)
            if best is None or rank(result) > rank(best):
                best = {**result, "trial": step, "network": number}
            if result["riders"] and result["shortfall"] <= 1e-8:
                stop = "all_sites_recover"
                break

            improved = anchor is None or (
                (bool(result["riders"]), -result["shortfall"])
                > (bool(anchor["riders"]), -anchor["shortfall"] + 1e-8)
            )
            if improved:
                anchor = result
                stalled = 0
                updated = {}
                for i, fee in fees.items():
                    site = result["sites"][str(i)]
                    usage = site["projected_daily_usage"]
                    if site["balance"] >= -1e-8:
                        target = fee
                    elif usage:
                        target = ceil(100 * self.budgets[i] / usage - 1e-9) / 100
                    else:
                        # Try restoring demand if an unused site is above the floor.
                        target = FLOOR
                    bounded = min(self.ceilings[i], max(FLOOR, target))
                    updated[i] = bounded
                action = "break_even"
            else:
                stalled += 1
                if stalled >= 3:
                    stop = "three_unimproved_fee_trials"
                    break
                updated = {i: round((fee + anchor["fees"][str(i)]) / 2, 2)
                           for i, fee in fees.items()}
                action = "halfway"
            self.log("fee_update", network=number, trial=step, action=action,
                     anchor_shortfall=anchor["shortfall"], next_fees=updated)
            fees = updated
        self.log("network_finished", id=number, stop=stop, best_trial=best["trial"])
        return best

    def route_proposals(self, network, incumbent):
        """Generate distinct site sets from changes to the currently available routes."""
        ports, depots = network
        self.p.prices = self.fees(network, incumbent)
        depot_ids = tuple(sorted(depots))
        incident = {port: set() for port in ports}
        for route in self.routes:
            if route <= ports:
                origin = next(iter(route & self.p.origin_ports))
                destination = next(iter(route & self.p.destination_ports))
                if any(self.p.depot_cycle(origin, destination, depot) for depot in depot_ids):
                    for port in route:
                        incident[port].add(route)

        moves = {}
        def add_sites(sites, label):
            if sites != ports and sites & self.p.origin_ports and sites & self.p.destination_ports:
                moves.setdefault((sites, depots), label)

        for route in self.routes:
            if route - ports:
                add_sites(ports | route, "route_add")

        served = {r for _, _, riders in incumbent["served_by_route"] for r in riders}
        drop_sets = {frozenset({route}) for links in incident.values() for route in links}
        drop_sets.update(frozenset(links) for links in incident.values() if len(links) == 2)
        for dropped in sorted(drop_sets, key=lambda group: (len(group), sorted(sorted(r) for r in group))):
            removed = frozenset(port for port, links in incident.items() if links and links <= dropped)
            if not removed:
                continue
            surviving = ports - removed
            add_sites(surviving, "route_drop" if len(dropped) == 1 else "paired_route_drop")
            if len(dropped) != 1:
                continue
            affected = {r for o, d, riders in incumbent["served_by_route"]
                        if o in removed or d in removed for r in riders}
            replacements = {}
            for route, riders in self.route_members.items():
                sites = surviving | route
                if sites == ports or sites == surviving or route in dropped:
                    continue
                origin = next(iter(route & self.p.origin_ports))
                destination = next(iter(route & self.p.destination_ports))
                if not any(self.p.depot_cycle(origin, destination, depot) for depot in depot_ids):
                    continue
                scores = len(affected & riders), len(riders - served)
                replacements[route] = scores
            for priority in (0, 1):
                if replacements:
                    route = max(replacements, key=lambda r: (replacements[r][priority],
                                replacements[r][1-priority], tuple(-i for i in sorted(r))))
                    add_sites(surviving | route, "route_replacement")
                    del replacements[route]

        targets = sorted(ports, key=lambda port: (incumbent["sites"][str(port)]["balance"], port))[:3]
        closure_sets = [frozenset({port}) for port in targets]
        if self.args.paired_site_closure:
            deficit_sites = [port for port in targets if incumbent["sites"][str(port)]["balance"] < 0]
            if len(deficit_sites) >= 2:
                closure_sets.append(frozenset(deficit_sites[:2]))
        for closed in closure_sets:
            lost_routes = set().union(*(incident[port] for port in closed))
            isolated = {other for other, links in incident.items() if links and links <= lost_routes}
            remaining = ports - isolated - closed
            label = "paired_site_closure" if len(closed) == 2 else "site_closure"
            if label == "paired_site_closure":
                self.log("paired_closure", incumbent=incumbent["network"], removed=sorted(ports-remaining),
                         usable=bool(remaining & self.p.origin_ports and remaining & self.p.destination_ports))
            add_sites(remaining, label)
        return moves

    def run(self):
        p = self.p
        all_depots = frozenset(p.depot_rows)
        if self.args.resume:
            source = self.args.resume
            entries = []
            with (source/"trace.jsonl").open() as trace:
                for line in trace:
                    if not line.endswith("\n"):
                        break
                    entries.append(json.loads(line))
            checkpoints = [i for i, row in enumerate(entries) if row["event"] == "round_finished"]
            if not checkpoints:
                raise ValueError("The trace has no completed outer round.")
            entries = entries[:checkpoints[-1] + 1]
            retained = entries[-1]["retained"]
            best_trial = next(row["best_trial"] for row in entries
                              if row["event"] == "network_finished" and row["id"] == retained)
            winner = next(row for row in entries if row["event"] == "auction"
                          and row["network"] == retained and row["trial"] == best_trial)
            saved = {"best": {**winner["result"], "network": retained, "trial": best_trial},
                     "auctions": sum(row["event"] == "auction" for row in entries)}
            setup = next(row for row in entries if row["event"]=="setup")
            expected = (self.args.sample, self.args.vertiport_budget, self.args.depot_budget,
                        self.args.vertiport_max, self.args.depot_max)
            recorded = (setup["sample"], setup["budgets"]["vertiport"], setup["budgets"]["depot"],
                        setup["ceilings"]["vertiport"], setup["ceilings"]["depot"])
            if expected != recorded or setup["projection_weight"] != p.weight:
                raise ValueError("Resume requires the original sample and pricing settings.")
            if (not setup.get("route_moves") or not setup.get("adaptive_pricing")
                    or bool(setup.get("paired_site_closure")) != self.args.paired_site_closure
                    or setup["fee_trials"] != self.args.fee_trials
                    or setup.get("persistent_halfway") or setup.get("bracket_pricing")):
                raise ValueError("Resume requires the same network and pricing rules.")
            tried = {}
            for row in entries:
                if row["event"] != "auction":
                    continue
                result = row["result"]
                network = frozenset(result["ports"]), frozenset(result["depots"])
                if network not in tried or rank(result)>rank(tried[network]):
                    tried[network] = {**result, "network":row["network"], "trial":row["trial"]}
            self.network_number = max(row["id"] for row in entries if row["event"] == "network")
            previous = saved["best"]
            current = frozenset(previous["ports"]), frozenset(previous["depots"])
            tried[current] = previous
            previous_rounds = [r for r in entries if r["event"]=="round_finished"]
            first_round = max((r["round"] for r in previous_rounds), default=0)+1
            with self.output.open("a") as trace:
                trace.writelines(json.dumps(row) + "\n" for row in entries if row["event"] != "setup")
            self.log("resumed", source=str(source), prior_rounds=first_round-1,
                     prior_auctions=saved["auctions"], incumbent=previous)
            print(f"Resumed after round {first_round-1}: {previous['riders']} riders; "
                  f"{len(tried)} previously auctioned networks",flush=True)
        else:
            first_round = 1
            seeds = []
            for route in self.routes:
                o,d = sorted(route & p.origin_ports)[0], sorted(route & p.destination_ports)[0]
                p.prices = {i:FLOOR for i in (o,d,*sorted(all_depots))}
                choice = p.cycle(o,d,tuple(sorted(all_depots)))
                if choice:
                    network = route, frozenset({choice["depot_id"]})
                    quick = self.evaluate(network,self.fees(network),False)
                    if quick["riders"]:
                        seeds.append((network,quick))
            seeds.sort(key=lambda x: rank(x[1]),reverse=True)
            if not seeds:
                raise RuntimeError("No affordable seed with compatible riders.")
            tried = {}
            for network,quick in seeds[:3]:
                tried[network] = self.verify(network,quick,"seed",0)
            current = max(tried,key=lambda n: rank(tried[n]))
            print("Seed:",tried[current]["riders"],"riders",flush=True)
        stalled = 0
        reason = "round_limit"
        for index in range(first_round,self.args.rounds+1):
            round_started = perf_counter()
            screens_before, auctions_before = self.screens, self.auctions
            ports, depots = current
            incumbent = tried[current]
            move_labels = self.route_proposals(current, incumbent)
            v_moves = set(move_labels)
            d_moves = {(ports,depots|{d}) for d in all_depots-depots}
            if len(depots)>1:
                d_moves.update((ports,depots-{d}) for d in depots)
            # A replacement is still a depot-only move.
            for d in sorted(depots):
                for replacement in sorted(all_depots-depots):
                    d_moves.add((ports,depots-{d}|{replacement}))
            shortlisted = []
            screening = []
            for label,moves,limit in [("vertiport",v_moves,3),("depot",d_moves,2)]:
                ranked = [(n,self.evaluate(n,self.fees(n,incumbent),False))
                          for n in sorted(moves-tried.keys(),key=lambda n:(sorted(n[0]),sorted(n[1])))]
                ranked.sort(key=lambda x:rank(x[1]),reverse=True)
                if label=="vertiport":
                    # Combine a bounded set of strong openings and res
                    opening=[n for n,_ in ranked if n[0]-ports
                             and move_labels[n] == "route_add"][:6]
                    composites={(a[0]|b[0],depots) for i,a in enumerate(opening)
                                for b in opening[i+1:] if (a[0]|b[0],depots) not in moves}
                    move_labels.update(dict.fromkeys(composites, "paired_route_add"))
                    ranked.extend((n,self.evaluate(n,self.fees(n,incumbent),False))
                                  for n in sorted(composites-tried.keys(),key=lambda n: sorted(n[0])))
                    ranked.sort(key=lambda x:rank(x[1]),reverse=True)
                screening.append(dict(move=label, evaluated=len(ranked),
                    shortlist=[dict(proposal=move_labels.get(n,label), ports=sorted(n[0]),depots=sorted(n[1]),riders=q["riders"],
                                    shortfall=q["shortfall"]) for n,q in ranked[:limit]]))
                shortlisted.extend((move_labels.get(n,label),n,q) for n,q in ranked[:limit])
            self.log("round_screen", round=index, incumbent=incumbent["network"], screening=screening)
            if not shortlisted:
                reason="no_untested_proposals"
                break
            winner=current
            for label,network,quick in shortlisted:
                tried[network]=self.verify(network,quick,label,index)
                if rank(tried[network])>rank(tried[winner]):
                    winner=network
            improved=winner!=current
            current=winner
            stalled=0 if improved else stalled+1
            self.log("round_finished",round=index,retained=tried[current]["network"],improved=improved,
                     seconds=perf_counter()-round_started, screens=self.screens-screens_before,
                     auctions=self.auctions-auctions_before)
            print(f"Round {index}: {tried[current]['riders']} riders, shortfall ${tried[current]['shortfall']:,.0f}",flush=True)
            if stalled>=2 and not self.args.run_all_rounds:
                reason="two_unimproved_rounds"
                break
        return tried[current],reason


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-dataset", action="store_true")
    parser.add_argument("--run-all-rounds", action="store_true")
    parser.add_argument("--sample",type=int,default=12000)
    parser.add_argument("--rounds",type=int,default=15)
    parser.add_argument("--fee-trials",type=int,default=10)
    parser.add_argument("--vertiport-budget",type=float,default=3223.731193770025)
    parser.add_argument("--depot-budget",type=float,default=532)
    parser.add_argument("--vertiport-max",type=float,default=150)
    parser.add_argument("--depot-max",type=float,default=100)
    parser.add_argument("--paired-site-closure", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--demand-multiplier", type=float, default=4)
    parser.add_argument("--resume", type=Path, help="Previous completed benchmark directory")
    parser.add_argument("--output",type=Path,default=ROOT / "outputs" / "uam_planning")
    args=parser.parse_args()
    if not 0 < args.demand_multiplier < float("inf"):
        parser.error("The demand multiplier must be positive and finite.")
    if min(args.sample,args.rounds,args.fee_trials)<1 or min(args.vertiport_max,args.depot_max)<FLOOR:
        parser.error("Positive sample and trial limits are required, and ceilings must be at least $10.")
    started=perf_counter()
    args.output.mkdir(parents=True,exist_ok=False)
    p=Planner(argparse.Namespace(sample=sys.maxsize if args.full_dataset else args.sample,seed=42,cost="mid",demand_multiplier=args.demand_multiplier,
                                 origins=225,destinations=225,fee=FLOOR,depot_allowance=FLOOR))
    args.sample = len(p.requests)
    print(f"Loaded {args.sample:,} of {p.population:,} morning requests", flush=True)
    p.depot_rows={str(d.DepotID):p.depots.iloc[[i]] for i,d in enumerate(p.depots.itertuples(index=False))}
    route_members = {}
    counts,potential=affordable_routes(p,tuple(sorted(p.depot_rows)), route_members)
    p.requests=p.requests[p.requests.Request_ID.isin(potential)].copy()
    p.args.fee=0
    p.depot_allowance=0
    search=Search(p,args,[frozenset(r) for r in counts],args.output/"trace.jsonl")
    search.route_members = route_members
    search.log("setup",route_moves=True, paired_site_closure=args.paired_site_closure,sample=args.sample,potential=len(potential),routes=len(counts),projection_weight=p.weight,
               seconds=perf_counter()-started, fee_floor=FLOOR, fee_trials=args.fee_trials,
               adaptive_pricing=True, persistent_halfway=False,
               bracket_pricing=False,
               budgets={"vertiport":args.vertiport_budget,"depot":args.depot_budget},
               ceilings={"vertiport":args.vertiport_max,"depot":args.depot_max})
    print(f"Setup: {len(potential)} riders, {len(counts)} routes, {perf_counter()-started:.1f}s",flush=True)
    best, reason = search.run()
    summary=dict(best=best,stop_reason=reason,auctions=search.auctions,screens=search.screens,
                 seconds=perf_counter()-started)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    search.log("complete",**summary)
    print({k:v for k,v in summary.items() if k!="best"},flush=True)


if __name__ == "__main__":
    main()
