#!/usr/bin/env python3
"""Preprocess US-Northeast demand and network inputs for the UAM auction.

This stage intentionally caches only network-dependent values.  Household
income assignment, current-mode cost, UAM passenger cost, willingness to pay,
and request filtering remain runtime calculations so their assumptions can be
changed without rerunning shortest paths.

Run:
    python UAM_Input_Generation.py --config Samples/US_Northeast/input_generation_config.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from Scenario_Configuration import load_scenario


EARTH_RADIUS_MILES = 3958.7613
DEMAND_FILE = "raw_inputs/Demand.xlsx"
DRIVE_NETWORK_FILE = "raw_inputs/Drive_Network.xlsx"
VERTIPORTS_FILE = "raw_inputs/Vertiports.csv"
DEPOTS_FILE = "raw_inputs/Depots.csv"
DEMAND_SHEETS = ["Drove_Alone", "2_Person_Carpool"]
NODES_SHEET = "Nodes"
ARCS_SHEET = "Arcs"
ROAD_OD_FILE = "preprocessed/road_od.xlsx"
UAM_LEG_FILE = "preprocessed/uam_leg_inputs.xlsx"
MANIFEST_FILE = "preprocessed/input_generation_manifest.json"

NODE_ID = "Node ID"
NODE_NAME = "Name"
NODE_LATITUDE = "Latitude"
NODE_LONGITUDE = "Longitude"
ARC_ORIGIN = "Origin"
ARC_DESTINATION = "Destination"
ARC_TIME = "Travel Time (min)"
ARC_DISTANCE = "Travel Distance (miles)"
VERTIPORT_ID = "GEOID"
VERTIPORT_NAME = "place_name"
VERTIPORT_LATITUDE = "latitude"
VERTIPORT_LONGITUDE = "longitude"
VERTIPORT_NODE_ID = "NetworkNodeID"
VERTIPORT_SELECTION_TYPE = "SelectionType"
CENTRAL_CITY_MARKER = "central_city"


def require_columns(table: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    angle = 2 * math.asin(math.sqrt(
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    ))
    return EARTH_RADIUS_MILES * angle


def decimal_degrees(value: Any) -> float:
    """Accept either decimal degrees or the degree-minute-second node format."""
    if isinstance(value, (int, float)) and not pd.isna(value):
        return float(value)
    text = str(value).replace("Â", "").strip()
    numbers = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", text)]
    if not numbers:
        raise ValueError(f"Cannot parse coordinate: {value!r}")
    degrees = numbers[0] + (numbers[1] / 60 if len(numbers) > 1 else 0) + (numbers[2] / 3600 if len(numbers) > 2 else 0)
    return -degrees if text.upper().endswith(("S", "W")) else degrees


def read_demand_matrices(demand_file: Path, sheets: list[str]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    matrices: dict[str, pd.DataFrame] = {}
    destinations: list[str] | None = None
    for sheet in sheets:
        matrix = pd.read_excel(demand_file, sheet_name=sheet)
        if matrix.shape[1] < 2:
            raise ValueError(f"Demand sheet '{sheet}' must have an Origin column and at least one destination column.")
        origin_column = matrix.columns[0]
        if str(origin_column).strip().lower() != "origin":
            raise ValueError(f"Demand sheet '{sheet}' must start with an 'Origin' column; found '{origin_column}'.")
        matrix = matrix.rename(columns={origin_column: "Origin"})
        matrix["Origin"] = matrix["Origin"].astype(str)
        matrix = matrix.dropna(subset=["Origin"])
        sheet_destinations = [str(column) for column in matrix.columns[1:]]
        if destinations is None:
            destinations = sheet_destinations
        elif destinations != sheet_destinations:
            raise ValueError("All selected demand sheets must have the same destination columns in the same order.")
        matrices[sheet] = matrix
    return matrices, destinations or []


def load_network(base: Path) -> tuple[nx.DiGraph, pd.DataFrame, pd.DataFrame]:
    workbook = base / DRIVE_NETWORK_FILE
    nodes = pd.read_excel(workbook, sheet_name=NODES_SHEET)
    arcs = pd.read_excel(workbook, sheet_name=ARCS_SHEET)
    require_columns(nodes, [NODE_ID, NODE_NAME, NODE_LATITUDE, NODE_LONGITUDE], "Drive-network Nodes")
    require_columns(arcs, [ARC_ORIGIN, ARC_DESTINATION, ARC_TIME, ARC_DISTANCE], "Drive-network Arcs")

    graph = nx.DiGraph()
    for _, row in arcs.iterrows():
        origin = int(row[ARC_ORIGIN])
        destination = int(row[ARC_DESTINATION])
        graph.add_edge(
            origin,
            destination,
            time=float(row[ARC_TIME]), distance=float(row[ARC_DISTANCE]),
        )
        graph.add_edge(destination, origin, time=float(row[ARC_TIME]), distance=float(row[ARC_DISTANCE]))
    return graph, nodes, arcs


def shortest_paths_from(graph: nx.DiGraph, source: int) -> tuple[dict[int, float], dict[int, list[int]]]:
    return nx.single_source_dijkstra(graph, source=source, weight="time")


def path_distance(graph: nx.DiGraph, path: list[int]) -> float:
    return float(sum(graph[u][v]["distance"] for u, v in zip(path[:-1], path[1:])))


def route_value(
    times: dict[int, float], paths: dict[int, list[int]], target: int, graph: nx.DiGraph,
) -> tuple[float, float] | None:
    if target not in times:
        return None
    return float(times[target]), path_distance(graph, paths[target])


def build_name_to_node(nodes: pd.DataFrame) -> dict[str, int]:
    duplicates = nodes[nodes.duplicated(NODE_NAME, keep=False)][NODE_NAME].dropna().unique().tolist()
    if duplicates:
        raise ValueError(f"Drive-network node names must be unique; examples: {duplicates[:5]}")
    return dict(zip(nodes[NODE_NAME].astype(str), nodes[NODE_ID].astype(int)))


def load_vertiports(base: Path, valid_node_ids: set[int]) -> pd.DataFrame:
    table = pd.read_csv(base / VERTIPORTS_FILE, encoding="utf-8-sig", dtype={VERTIPORT_ID: str})
    require_columns(
        table,
        [VERTIPORT_ID, VERTIPORT_NAME, VERTIPORT_LATITUDE, VERTIPORT_LONGITUDE, VERTIPORT_NODE_ID, VERTIPORT_SELECTION_TYPE],
        "Vertiports",
    )
    if table[VERTIPORT_ID].duplicated().any():
        raise ValueError("Vertiport IDs must be unique.")
    table = table.copy()
    table["_node_id"] = pd.to_numeric(table[VERTIPORT_NODE_ID], errors="coerce")
    missing = table.loc[table["_node_id"].isna(), VERTIPORT_NAME].tolist()
    if missing:
        raise ValueError("Vertiports must have valid NetworkNodeID values. Missing: " + ", ".join(map(str, missing[:10])))
    table["_node_id"] = table["_node_id"].astype(int)
    missing_nodes = table.loc[~table["_node_id"].isin(valid_node_ids), VERTIPORT_NAME].tolist()
    if missing_nodes:
        raise ValueError("Vertiport NetworkNodeIDs are absent from the drive network: " + ", ".join(map(str, missing_nodes[:10])))
    return table


def load_depots(base: Path) -> pd.DataFrame:
    table = pd.read_csv(base / DEPOTS_FILE, encoding="utf-8-sig", dtype={"DepotID": str})
    require_columns(table, ["DepotID", "Latitude", "Longitude"], "Depots")
    if table.empty:
        raise ValueError("At least one depot is required for UAM full-cycle feasibility.")
    return table


def minimum_feasible_cycle(
    origin_vp: pd.Series, destination_vp: pd.Series, depots: pd.DataFrame, config: dict[str, Any],
) -> dict[str, float | str] | None:
    """Find the lowest-cost feasible depot--origin--destination--depot cycle."""
    vehicle = config["uam_vehicle"]
    air = config["uam_air_leg"]
    operating = config["runtime_parameters"]["uam_operating_costs"]
    static_kwh = sum(float(vehicle[key]) for key in ("takeoff_battery_kwh", "landing_battery_kwh", "hover_battery_kwh"))
    usable_kwh = float(vehicle["battery_capacity_kwh"]) * (1.0 - float(vehicle["battery_reserve_fraction"]))
    fixed_flight_cost = sum(
        float(value) for value in operating["per_flight_cost_levels"][operating["selected_cost_level"]].values()
    ) + float(operating["support_staff_cost_per_flight"])
    origin_lat, origin_lon = float(origin_vp[VERTIPORT_LATITUDE]), float(origin_vp[VERTIPORT_LONGITUDE])
    destination_lat, destination_lon = float(destination_vp[VERTIPORT_LATITUDE]), float(destination_vp[VERTIPORT_LONGITUDE])
    passenger_miles = haversine_miles(origin_lat, origin_lon, destination_lat, destination_lon)
    candidates = []
    for depot in depots.itertuples(index=False):
        total_miles = (
            haversine_miles(float(depot.Latitude), float(depot.Longitude), origin_lat, origin_lon)
            + passenger_miles
            + haversine_miles(destination_lat, destination_lon, float(depot.Latitude), float(depot.Longitude))
        )
        # One takeoff/landing/hover allowance and one fixed service-cost set
        # apply to the complete cycle.  Only flight energy and pilot time grow
        # with the depot repositioning legs.
        battery_kwh = static_kwh + total_miles * float(vehicle["flight_battery_kwh_per_mile"])
        if battery_kwh > usable_kwh + 1e-9:
            continue
        flight_minutes = total_miles / float(air["cruise_speed_mph"]) * 60.0 + 3 * float(air["fixed_terminal_time_minutes"])
        total_cost = (
            fixed_flight_cost
            + flight_minutes / 60.0 * float(operating["pilot_cost_per_hour"])
            + battery_kwh * float(operating["energy_cost_per_kwh"])
        )
        candidates.append({
            "depot_id": str(depot.DepotID), "distance_miles": total_miles,
            "flight_minutes": flight_minutes, "battery_kwh": battery_kwh, "cost": total_cost,
        })
    return min(candidates, key=lambda value: value["cost"]) if candidates else None


def positive_demand_by_od(matrices: dict[str, pd.DataFrame], destinations: list[str]) -> pd.DataFrame:
    rows: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for mode, matrix in matrices.items():
        for row in matrix.itertuples(index=False):
            origin = str(row[0])
            for destination, value in zip(destinations, row[1:]):
                demand = pd.to_numeric(value, errors="coerce")
                if pd.notna(demand) and float(demand) > 0:
                    rows[(origin, destination)][mode] = float(demand)
    output = []
    for (origin, destination), mode_values in rows.items():
        record = {"Origin": origin, "Destination": destination, **mode_values}
        record["Total_Demand"] = sum(mode_values.values())
        output.append(record)
    return pd.DataFrame(output).fillna(0.0)


def write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            worksheet = writer.book[sheet_name]
            worksheet.freeze_panes = "B2"
            worksheet.auto_filter.ref = worksheet.dimensions


def attach_shared_income_keys(legs: pd.DataFrame, base: Path) -> pd.DataFrame:
    """Attach the shared origin-PUMA/mode keys to a scenario's UAM legs."""
    shared = base / "preprocessed"
    pumas = pd.read_csv(shared / "puma_location_mapping.csv").set_index("Location")["PUMA_Key"].to_dict()
    available = set(pd.read_csv(shared / "puma_income_distributions.csv", usecols=["Distribution_Key"])["Distribution_Key"])
    output = legs.copy()
    output["Origin_PUMA_Key"] = output["Origin"].map(pumas)
    output["Destination_PUMA_Key"] = output["Destination"].map(pumas)
    if output[["Origin_PUMA_Key", "Destination_PUMA_Key"]].isna().any().any():
        raise ValueError("Run Income_Generation.py before generating scenario-specific UAM legs.")
    for mode, column in (("Drove_Alone", "Drove_Alone_Income_Distribution_Key"), ("2_Person_Carpool", "Two_Person_Carpool_Income_Distribution_Key")):
        primary = "Origin_Mode|" + output["Origin_PUMA_Key"] + "|" + mode
        fallback = "Origin_Any_Mode|" + output["Origin_PUMA_Key"] + "|All"
        output[column] = primary.where(primary.isin(available), fallback)
        if not output[column].isin(available).all():
            raise ValueError("A required shared income distribution is missing.")
    return output


def build_preprocessed_inputs(config: dict[str, Any], base: Path, scenario_dir: Path) -> dict[str, int]:
    matrices, destinations = read_demand_matrices(base / DEMAND_FILE, DEMAND_SHEETS)
    graph, nodes, _ = load_network(base)
    name_to_node = build_name_to_node(nodes)
    vertiports = load_vertiports(base, set(nodes[NODE_ID].astype(int)))
    depots = load_depots(base)
    # The vertiport source classifies every central-city location as a
    # destination vertiport (e.g., central_city_existing or
    # central_city_manual). Every other row is an origin vertiport.
    destination_mask = vertiports[VERTIPORT_SELECTION_TYPE].astype(str).str.contains(
        CENTRAL_CITY_MARKER, case=False, na=False,
    )
    origin_vertiports = vertiports.loc[~destination_mask].copy()
    destination_vertiports = vertiports.loc[destination_mask].copy()
    if origin_vertiports.empty or destination_vertiports.empty:
        raise ValueError(
            "The vertiport file must contain origin rows and destination rows "
            "whose SelectionType contains 'central_city'."
        )

    origins = sorted(set().union(*(set(frame["Origin"]) for frame in matrices.values())))
    missing_origins = sorted(set(origins).difference(name_to_node))
    missing_destinations = sorted(set(destinations).difference(name_to_node))
    if missing_origins or missing_destinations:
        raise ValueError(
            "Demand locations must match drive-network node Names. "
            f"Missing origins: {missing_origins[:5]}; missing destinations: {missing_destinations[:5]}"
        )

    destination_node_ids = {name: name_to_node[name] for name in destinations}
    od_time_rows = {origin: {"Origin": origin} for origin in origins}
    od_distance_rows = {origin: {"Origin": origin} for origin in origins}
    origin_access: dict[str, tuple[float, float, int]] = {}
    origin_access_by_vertiport: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    destination_access: dict[str, tuple[float, float, int]] = {}
    reverse_graph = graph.reverse(copy=False)

    # Running Dijkstra from every destination on the reversed graph gives the
    # travel-time-minimising route from every origin to that destination in the
    # original graph.  This needs 91 searches here rather than one per origin.
    for count, (destination, node_id) in enumerate(destination_node_ids.items(), start=1):
        times, paths = shortest_paths_from(reverse_graph, node_id)
        for origin in origins:
            value = route_value(times, paths, name_to_node[origin], reverse_graph)
            if value is None:
                raise ValueError(f"No drive-network path exists from '{origin}' to '{destination}'.")
            minutes, miles = value
            od_time_rows[origin][destination] = round(minutes, 3)
            od_distance_rows[origin][destination] = round(miles, 3)
        destination_candidates = []
        for index, vp in destination_vertiports.iterrows():
            value = route_value(times, paths, int(vp["_node_id"]), reverse_graph)
            if value is not None:
                minutes, miles = value
                destination_candidates.append((minutes, miles, int(index)))
        if not destination_candidates:
            raise ValueError(f"No destination vertiport can reach demand destination '{destination}'.")
        destination_access[destination] = min(destination_candidates)
        if count % 10 == 0 or count == len(destination_node_ids):
            print(f"Computed OD paths for {count:,}/{len(destination_node_ids):,} destinations.")

    # The same reverse-graph approach yields origin -> vertiport paths, one
    # search for each candidate origin vertiport.
    for count, (index, vp) in enumerate(origin_vertiports.iterrows(), start=1):
        times, paths = shortest_paths_from(reverse_graph, int(vp["_node_id"]))
        for origin in origins:
            value = route_value(times, paths, name_to_node[origin], reverse_graph)
            if value is None:
                continue
            minutes, miles = value
            origin_access_by_vertiport[origin][int(index)] = (minutes, miles)
            candidate = (minutes, miles, int(index))
            if origin not in origin_access or candidate < origin_access[origin]:
                origin_access[origin] = candidate
        if count % 10 == 0 or count == len(origin_vertiports):
            print(f"Computed origin-vertiport paths for {count:,}/{len(origin_vertiports):,} vertiports.")

    unreachable_origins = sorted(set(origins).difference(origin_access))
    if unreachable_origins:
        raise ValueError("Origins cannot reach any vertiport on the drive network: " + ", ".join(unreachable_origins[:10]))
    demand_ods = positive_demand_by_od(matrices, destinations)
    destination_access_config = config["destination_uber_access"]
    if not bool(destination_access_config.get("use_nearest_destination_vertiport", False)):
        raise ValueError(
            "This scenario assigns each demand destination to its nearest destination vertiport. "
            "Set use_nearest_destination_vertiport to true."
        )
    maximum_origin_access_minutes = float(
        config["origin_vertiport_access"]["maximum_drive_time_minutes"]
    )
    air = config["uam_air_leg"]
    vehicle = config["uam_vehicle"]
    static_battery_kwh = sum(float(vehicle[key]) for key in ("takeoff_battery_kwh", "landing_battery_kwh", "hover_battery_kwh"))
    usable_battery_kwh = float(vehicle["battery_capacity_kwh"]) * (1.0 - float(vehicle["battery_reserve_fraction"]))
    direct_range_miles = max(0.0, (usable_battery_kwh - static_battery_kwh) / float(vehicle["flight_battery_kwh_per_mile"]))
    destination_feasible_origins: dict[str, dict[int, dict[str, float | str]]] = {}
    for destination in destinations:
        _, _, destination_vp_index = destination_access[destination]
        destination_vp = destination_vertiports.loc[destination_vp_index]
        destination_latitude = float(destination_vp[VERTIPORT_LATITUDE])
        destination_longitude = float(destination_vp[VERTIPORT_LONGITUDE])
        destination_feasible_origins[destination] = {
            int(index): cycle
            for index, vp in origin_vertiports.iterrows()
            if (cycle := minimum_feasible_cycle(vp, destination_vp, depots, config)) is not None
        }
    leg_rows = []
    for _, row in demand_ods.iterrows():
        origin, destination = str(row["Origin"]), str(row["Destination"])
        origin_minutes, origin_miles, nearest_origin_vp_index = origin_access[origin]
        destination_uber_minutes, destination_uber_miles, destination_vp_index = destination_access[destination]
        destination_vp = destination_vertiports.loc[destination_vp_index]
        destination_latitude = float(destination_vp[VERTIPORT_LATITUDE])
        destination_longitude = float(destination_vp[VERTIPORT_LONGITUDE])
        feasible_candidates = destination_feasible_origins[destination]
        # Only origins within the configured passenger access-drive limit may
        # be selected. Among those, choose the closest full-cycle-feasible one.
        reachable_candidates = [
            (minutes, miles, index)
            for index, (minutes, miles) in origin_access_by_vertiport[origin].items()
            if index in feasible_candidates and minutes <= maximum_origin_access_minutes
        ]
        origin_vp_index = nearest_origin_vp_index
        reassigned_for_range = False
        full_cycle = None
        if reachable_candidates:
            origin_minutes, origin_miles, origin_vp_index = min(reachable_candidates)
            reassigned_for_range = origin_vp_index != nearest_origin_vp_index
            full_cycle = feasible_candidates[origin_vp_index]
        origin_vp = vertiports.loc[origin_vp_index]
        air_miles = haversine_miles(
            float(origin_vp[VERTIPORT_LATITUDE]), float(origin_vp[VERTIPORT_LONGITUDE]),
            destination_latitude, destination_longitude,
        )
        air_minutes = air_miles / float(air["cruise_speed_mph"]) * 60.0 + float(air["fixed_terminal_time_minutes"])
        direct_battery_kwh = static_battery_kwh + air_miles * float(vehicle["flight_battery_kwh_per_mile"])
        record = {
            "Origin": origin,
            "Destination": destination,
            "Origin_Vertiport_ID": origin_vp[VERTIPORT_ID],
            "Origin_Vertiport_Name": origin_vp[VERTIPORT_NAME],
            "Nearest_Origin_Vertiport_ID": vertiports.loc[nearest_origin_vp_index, VERTIPORT_ID],
            "Origin_Vertiport_Reassigned_For_Range": int(reassigned_for_range),
            "Destination_Vertiport_ID": destination_vp[VERTIPORT_ID],
            "Destination_Vertiport_Name": destination_vp[VERTIPORT_NAME],
            "Origin_To_Vertiport_Drive_Time_Minutes": round(origin_minutes, 3),
            "Origin_To_Vertiport_Drive_Distance_Miles": round(origin_miles, 3),
            "Origin_Access_Drive_Time_Limit_Minutes": maximum_origin_access_minutes,
            "UAM_Direct_Distance_Miles": round(air_miles, 3),
            "UAM_Direct_Travel_Time_Minutes": round(air_minutes, 3),
            "UAM_Direct_Battery_Usage_kWh": round(direct_battery_kwh, 3),
            "UAM_Direct_Range_Miles": round(direct_range_miles, 3),
            "UAM_Direct_Range_Feasible": int(air_miles <= direct_range_miles),
            "UAM_Range_Feasible": int(full_cycle is not None),
            "Full_Cycle_Depot_ID": full_cycle["depot_id"] if full_cycle else "",
            "Full_Cycle_Distance_Miles": round(float(full_cycle["distance_miles"]), 3) if full_cycle else float("nan"),
            "Full_Cycle_Flight_Time_Minutes": round(float(full_cycle["flight_minutes"]), 3) if full_cycle else float("nan"),
            "Full_Cycle_Battery_Usage_kWh": round(float(full_cycle["battery_kwh"]), 3) if full_cycle else float("nan"),
            "Full_Cycle_Aircraft_Cost": round(float(full_cycle["cost"]), 2) if full_cycle else float("nan"),
            "Current_Mode_Travel_Time_Minutes": od_time_rows[origin][destination],
            "Current_Mode_Travel_Distance_Miles": od_distance_rows[origin][destination],
            "Destination_Vertiport_To_Destination_Uber_Time_Minutes": round(destination_uber_minutes, 3),
            "Destination_Vertiport_To_Destination_Uber_Distance_Miles": round(destination_uber_miles, 3),
        }
        for mode in DEMAND_SHEETS:
            record[f"{mode}_Demand"] = float(row.get(mode, 0.0))
        record["Total_Demand"] = float(row["Total_Demand"])
        leg_rows.append(record)

    write_excel(
        base / ROAD_OD_FILE,
        {"TT": pd.DataFrame(od_time_rows.values()), "Distance": pd.DataFrame(od_distance_rows.values())},
    )
    legs = attach_shared_income_keys(pd.DataFrame(leg_rows), base)
    scenario_preprocessed = scenario_dir / "preprocessed"
    write_excel(scenario_preprocessed / "uam_leg_inputs.xlsx", {"UAM_Legs": legs})
    manifest = {
        "unique_origins": len(origins),
        "destinations": len(destinations),
        "demand_relevant_ods": len(leg_rows),
        "uam_full_cycle_range_feasible_ods": int(legs["UAM_Range_Feasible"].sum()),
        "origin_vertiports": len(origin_vertiports),
        "destination_vertiports": len(destination_vertiports),
        "road_od_file": str(base / ROAD_OD_FILE),
        "uam_leg_file": str(scenario_preprocessed / "uam_leg_inputs.xlsx"),
    }
    manifest_path = scenario_preprocessed / "input_generation_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def refresh_full_cycle_fields(config: dict[str, Any], base: Path, scenario_dir: Path) -> dict[str, int]:
    """Update full-cycle columns without recomputing the fixed road network."""
    path = scenario_dir / UAM_LEG_FILE
    legs = pd.read_excel(path, sheet_name="UAM_Legs")
    vertiports = pd.read_csv(base / VERTIPORTS_FILE, dtype={VERTIPORT_ID: str}).set_index(VERTIPORT_ID)
    depots = load_depots(base)
    records = []
    for row in legs.itertuples(index=False):
        origin = vertiports.loc[str(row.Origin_Vertiport_ID)]
        destination = vertiports.loc[str(row.Destination_Vertiport_ID)]
        cycle = minimum_feasible_cycle(origin, destination, depots, config)
        records.append(cycle)
    legs["UAM_Range_Feasible"] = [int(value is not None) for value in records]
    legs["Full_Cycle_Depot_ID"] = [value["depot_id"] if value else "" for value in records]
    for column, key in (
        ("Full_Cycle_Distance_Miles", "distance_miles"),
        ("Full_Cycle_Flight_Time_Minutes", "flight_minutes"),
        ("Full_Cycle_Battery_Usage_kWh", "battery_kwh"),
        ("Full_Cycle_Aircraft_Cost", "cost"),
    ):
        legs[column] = [round(float(value[key]), 3 if key != "cost" else 2) if value else float("nan") for value in records]
    write_excel(path, {"UAM_Legs": legs})
    return {"uam_full_cycle_range_feasible_ods": int(legs["UAM_Range_Feasible"].sum()), "uam_leg_file": str(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate cached UAM input tables from road-network data.")
    parser.add_argument("--cost-level", required=True, choices=["low", "mid", "high"])
    parser.add_argument("--battery-level", required=True, choices=["1x", "2x", "3x"])
    parser.add_argument("--profit-level", required=True, choices=["zero", "twenty_five_percent"])
    parser.add_argument("--refresh-full-cycle-only", action="store_true")
    args = parser.parse_args()
    config, scenario_dir, scenario_id = load_scenario(args.cost_level, args.battery_level, args.profit_level)
    base = Path("Samples/US_Northeast")
    manifest = (
        refresh_full_cycle_fields(config, base, scenario_dir)
        if args.refresh_full_cycle_only
        else build_preprocessed_inputs(config, base, scenario_dir)
    )
    manifest["scenario_id"] = scenario_id
    manifest["profit_margin"] = config["profit_margin"]
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
