#!/usr/bin/env python3
"""Build PUMA-based household-income distributions for US Northeast demand.

The script combines 2017-2021 ACS PUMS person records with PUMA polygons.
It joins each commuter to their PUMS household record, then creates weighted
household-income-bin ratios by residence PUMA and travel mode. It also
creates a request lookup table for every positive-demand OD-mode flow in the
UAM inputs.

Run from the repository root:
    python Income_Generation.py
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import shapefile


SCENARIO_DIR = Path("Samples/US_Northeast")
INCOME_SOURCE_DIR = SCENARIO_DIR / "Income_generation"
PUMA_SHAPE_DIR = SCENARIO_DIR / "Shapefiles" / "PUMA"
DEMAND_FILE = SCENARIO_DIR / "raw_inputs/Demand.xlsx"
NETWORK_FILE = SCENARIO_DIR / "raw_inputs/Drive_Network.xlsx"
OUTPUT_DIR = SCENARIO_DIR / "preprocessed"

DEMAND_SHEETS = ("Drove_Alone", "2_Person_Carpool")
MODE_COLUMNS = {
    "Drove_Alone": "Drove_Alone_Demand",
    "2_Person_Carpool": "2_Person_Carpool_Demand",
}

# The terminal bins intentionally refine the former single $200k+ category.
INCOME_BINS = (
    (-math.inf, 0.0, "Negative"),
    (0.0, 10_000.0, "0_to_9_999"),
    (10_000.0, 15_000.0, "10_000_to_14_999"),
    (15_000.0, 20_000.0, "15_000_to_19_999"),
    (20_000.0, 25_000.0, "20_000_to_24_999"),
    (25_000.0, 30_000.0, "25_000_to_29_999"),
    (30_000.0, 35_000.0, "30_000_to_34_999"),
    (35_000.0, 40_000.0, "35_000_to_39_999"),
    (40_000.0, 45_000.0, "40_000_to_44_999"),
    (45_000.0, 50_000.0, "45_000_to_49_999"),
    (50_000.0, 60_000.0, "50_000_to_59_999"),
    (60_000.0, 75_000.0, "60_000_to_74_999"),
    (75_000.0, 100_000.0, "75_000_to_99_999"),
    (100_000.0, 125_000.0, "100_000_to_124_999"),
    (125_000.0, 150_000.0, "125_000_to_149_999"),
    (150_000.0, 200_000.0, "150_000_to_199_999"),
    (200_000.0, 250_000.0, "200_000_to_249_999"),
    (250_000.0, 300_000.0, "250_000_to_299_999"),
    (300_000.0, 400_000.0, "300_000_to_399_999"),
    (400_000.0, 500_000.0, "400_000_to_499_999"),
    (500_000.0, 750_000.0, "500_000_to_749_999"),
    (750_000.0, 1_000_000.0, "750_000_to_999_999"),
    (1_000_000.0, math.inf, "1_000_000_plus"),
)
BIN_ORDER = [label for _, _, label in INCOME_BINS]
BIN_POSITION = {label: position for position, label in enumerate(BIN_ORDER, start=1)}
BIN_BOUNDS = {label: (lower, upper) for lower, upper, label in INCOME_BINS}

STATE_FIPS = {
    "Connecticut": "09", "Conneticut": "09", "Delaware": "10",
    "District of Columbia": "11", "Maine": "23", "Maryland": "24",
    "Massachusetts": "25", "New Hampshire": "33", "New Jersey": "34",
    "New York": "36", "Pennsylvania": "42", "Rhode Island": "44",
    "Vermont": "50", "Virginia": "51",
}


def decimal_degrees(value: Any) -> float:
    if isinstance(value, (int, float)) and not pd.isna(value):
        return float(value)
    text = str(value).replace("Â", "").strip()
    values = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", text)]
    if not values:
        raise ValueError(f"Cannot parse coordinate {value!r}.")
    result = values[0] + (values[1] / 60 if len(values) > 1 else 0) + (values[2] / 3600 if len(values) > 2 else 0)
    return -result if text.upper().endswith(("S", "W")) else result


def state_from_location_name(location: str) -> str:
    text = str(location)
    for state_name, fips in STATE_FIPS.items():
        if re.search(rf",\s*{re.escape(state_name)}(?:\s|$)", text):
            return fips
    raise ValueError(f"Cannot identify a state from demand location '{location}'.")


def code(value: Any, width: int) -> str | None:
    if pd.isna(value):
        return None
    numeric = pd.to_numeric(value, errors="coerce")
    if pd.notna(numeric) and float(numeric).is_integer():
        integer = int(numeric)
    else:
        digits = re.sub(r"\D", "", str(value))
        if not digits:
            return None
        integer = int(digits)
    if integer <= 0 or integer >= 10 ** width - 1:
        return None
    return f"{integer:0{width}d}"


def puma_key(state: str | None, puma: str | None) -> str | None:
    return f"{state}-{puma}" if state and puma else None


def income_bin(income: float) -> str:
    for lower, upper, label in INCOME_BINS:
        if lower <= income < upper:
            return label
    raise ValueError(f"Income is not covered by bins: {income}")


def point_in_ring(x: float, y: float, points: Iterable[tuple[float, float]]) -> bool:
    inside = False
    ring = list(points)
    for index, (x1, y1) in enumerate(ring):
        x2, y2 = ring[(index + 1) % len(ring)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def point_in_shape(x: float, y: float, geometry: shapefile.Shape) -> bool:
    min_x, min_y, max_x, max_y = geometry.bbox
    if x < min_x or x > max_x or y < min_y or y > max_y:
        return False
    parts = list(geometry.parts) + [len(geometry.points)]
    # Even-odd membership handles multipart polygons and interior holes.
    contained = False
    for start, end in zip(parts[:-1], parts[1:]):
        if point_in_ring(x, y, geometry.points[start:end]):
            contained = not contained
    return contained


def nearest_puma(x: float, y: float, candidates: list[tuple[str, shapefile.Shape]]) -> tuple[str, float]:
    """Return nearest PUMA using the polygon vertices as an auditable fallback."""
    longitude_scale = math.cos(math.radians(y))
    best_puma, best_distance = "", math.inf
    for puma, geometry in candidates:
        distance = min(
            math.hypot((point_x - x) * longitude_scale, point_y - y)
            for point_x, point_y in geometry.points
        )
        if distance < best_distance:
            best_puma, best_distance = str(puma), distance
    return best_puma, best_distance * 69.0


def demand_locations() -> tuple[list[str], list[str]]:
    origins: set[str] = set()
    destinations: list[str] | None = None
    for sheet in DEMAND_SHEETS:
        matrix = pd.read_excel(DEMAND_FILE, sheet_name=sheet)
        origins.update(matrix.iloc[:, 0].dropna().astype(str))
        current_destinations = [str(value) for value in matrix.columns[1:]]
        if destinations is None:
            destinations = current_destinations
        elif destinations != current_destinations:
            raise ValueError("Demand sheets have inconsistent destination columns.")
    return sorted(origins), destinations or []


def source_file_audit(required_states: set[str]) -> dict[str, dict[str, str]]:
    person_files = {
        match.group(1): path
        for path in INCOME_SOURCE_DIR.glob("csv_p*/psam_p*.csv")
        if (match := re.search(r"psam_p(\d{2})\.csv$", path.name))
    }
    household_files = {
        match.group(1): path
        for path in INCOME_SOURCE_DIR.glob("csv_h*/psam_h*.csv")
        if (match := re.search(r"psam_h(\d{2})\.csv$", path.name))
    }
    shapefiles = {
        match.group(1): path
        for path in PUMA_SHAPE_DIR.glob("tl_2021_*_puma10/tl_2021_*_puma10.shp")
        if (match := re.search(r"tl_2021_(\d{2})_puma10\.shp$", path.name))
    }
    missing_person = sorted(required_states.difference(person_files))
    missing_household = sorted(required_states.difference(household_files))
    missing_shapes = sorted(required_states.difference(shapefiles))
    if missing_person or missing_household or missing_shapes:
        raise FileNotFoundError(
            "Required PUMA source coverage is incomplete. "
            f"Missing person PUMS files for: {missing_person or 'none'}; "
            f"missing household PUMS files for: {missing_household or 'none'}; "
            f"missing PUMA shapefiles for: {missing_shapes or 'none'}."
        )
    return {
        state: {"person": str(person_files[state]), "household": str(household_files[state])}
        for state in sorted(required_states)
    }


def build_location_puma_map(locations: list[str], required_states: set[str]) -> pd.DataFrame:
    nodes = pd.read_excel(NETWORK_FILE, sheet_name="Nodes")
    name_to_node = nodes.set_index("Name")
    missing_nodes = sorted(set(locations).difference(name_to_node.index.astype(str)))
    if missing_nodes:
        raise ValueError(f"Demand locations missing from drive-network Nodes: {missing_nodes[:20]}")

    shapes_by_state: dict[str, list[tuple[str, shapefile.Shape]]] = {}
    for state in required_states:
        path = PUMA_SHAPE_DIR / f"tl_2021_{state}_puma10" / f"tl_2021_{state}_puma10.shp"
        reader = shapefile.Reader(str(path))
        fields = [field[0] for field in reader.fields[1:]]
        shapes_by_state[state] = [
            (record[fields.index("PUMACE10")], geometry)
            for record, geometry in zip(reader.records(), reader.shapes())
        ]

    rows, nearest_assignments = [], []
    for location in locations:
        state = state_from_location_name(location)
        node = name_to_node.loc[location]
        longitude, latitude = decimal_degrees(node["Longitude"]), decimal_degrees(node["Latitude"])
        matches = [str(puma) for puma, geometry in shapes_by_state[state] if point_in_shape(longitude, latitude, geometry)]
        if len(matches) > 1:
            raise ValueError(
                f"Location '{location}' is inside multiple {state} PUMA polygons: {matches}. "
                "The PUMA shapefile geometry must be resolved before income assignment."
            )
        matched_puma = matches[0] if matches else None
        assignment_method, nearest_distance_miles = "within_polygon", 0.0
        if matched_puma is None:
            matched_puma, nearest_distance_miles = nearest_puma(longitude, latitude, shapes_by_state[state])
            assignment_method = "nearest_puma_fallback"
            nearest_assignments.append(location)
        rows.append({
            "Location": location, "Node_ID": int(node["Node ID"]), "Latitude": latitude, "Longitude": longitude,
            "State_FIPS": state, "PUMA": matched_puma, "PUMA_Key": puma_key(state, matched_puma),
            "PUMA_Assignment_Method": assignment_method, "Nearest_PUMA_Distance_Miles": nearest_distance_miles,
        })
    return pd.DataFrame(rows)


def add_summary(
    source: pd.DataFrame, grouping: list[str], level: str,
    weights: dict[tuple[str, str, str, str, str, str], list[float]],
) -> None:
    grouped = source.groupby(grouping + ["Income_Bin"], observed=True).agg(
        Weighted_Persons=("PWGTP", "sum"), Source_Records=("PWGTP", "size"), Income_Weight=("Weighted_Income", "sum"),
    ).reset_index()
    for row in grouped.itertuples(index=False):
        values = row._asdict()
        origin = values["Origin_PUMA_Key"]
        destination = values.get("Destination_PUMA_Key", "")
        mode = values.get("Mode", "All")
        key = (level, origin, destination, mode, values["Income_Bin"], "")
        aggregate = weights[key]
        aggregate[0] += float(values["Weighted_Persons"])
        aggregate[1] += float(values["Source_Records"])
        aggregate[2] += float(values["Income_Weight"])


def build_weighted_distributions(pums_files: dict[str, dict[str, str]], required_states: set[str]) -> pd.DataFrame:
    weights: dict[tuple[str, str, str, str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    person_columns = ["SERIALNO", "ST", "PUMA", "POWPUMA", "POWSP", "JWTRNS", "PWGTP"]
    household_columns = ["SERIALNO", "HINCP", "ADJINC"]
    for state, source_files in pums_files.items():
        households = pd.read_csv(
            source_files["household"], usecols=household_columns, dtype={"SERIALNO": str}, low_memory=False,
        )
        households["Income"] = (
            pd.to_numeric(households["HINCP"], errors="coerce").fillna(0.0)
            * pd.to_numeric(households["ADJINC"], errors="coerce").fillna(1_000_000.0)
            / 1_000_000.0
        )
        households = households[["SERIALNO", "Income"]].drop_duplicates("SERIALNO")
        for chunk in pd.read_csv(
            source_files["person"], usecols=person_columns, dtype={"SERIALNO": str},
            chunksize=200_000, low_memory=False,
        ):
            chunk = chunk.merge(households, on="SERIALNO", how="left", validate="many_to_one")
            chunk["Origin_State"] = chunk["ST"].map(lambda value: code(value, 2))
            chunk["Origin_PUMA"] = chunk["PUMA"].map(lambda value: code(value, 5))
            chunk["Destination_State"] = chunk["POWSP"].map(lambda value: code(value, 2))
            chunk["Destination_PUMA"] = chunk["POWPUMA"].map(lambda value: code(value, 5))
            chunk["Mode"] = chunk["JWTRNS"].map({1: "Drove_Alone", 2: "2_Person_Carpool", "01": "Drove_Alone", "02": "2_Person_Carpool"})
            # Destination is deliberately not part of the selected
            # distribution. Keep every eligible commuter from each origin
            # PUMA, including those whose workplace lies outside the study
            # region, to obtain the best origin-mode sample.
            chunk = chunk[chunk["Mode"].notna() & chunk["Origin_PUMA"].notna()].copy()
            if chunk.empty:
                continue
            chunk["Origin_PUMA_Key"] = chunk["Origin_State"] + "-" + chunk["Origin_PUMA"]
            chunk["Destination_PUMA_Key"] = chunk["Destination_State"] + "-" + chunk["Destination_PUMA"]
            # HINCP is inflation-adjusted household income. A commuter inherits
            # the value of their linked PUMS household through SERIALNO.
            chunk["Income"] = pd.to_numeric(chunk["Income"], errors="coerce").fillna(0.0)
            chunk["PWGTP"] = pd.to_numeric(chunk["PWGTP"], errors="coerce").fillna(0.0)
            chunk = chunk[chunk["PWGTP"] > 0].copy()
            chunk["Income_Bin"] = chunk["Income"].map(income_bin)
            chunk["Weighted_Income"] = chunk["Income"] * chunk["PWGTP"]
            add_summary(chunk, ["Origin_PUMA_Key", "Mode"], "Origin_Mode", weights)
            # A rare origin may have no survey observations for one requested
            # mode. Retain an origin-wide distribution solely for that
            # no-data fallback, rather than discarding those demand records.
            add_summary(chunk, ["Origin_PUMA_Key"], "Origin_Any_Mode", weights)

    rows = []
    by_source: dict[tuple[str, str, str, str], list[tuple[str, list[float]]]] = defaultdict(list)
    for (level, origin, destination, mode, bin_name, _), values in weights.items():
        by_source[(level, origin, destination, mode)].append((bin_name, values))
    for (level, origin, destination, mode), bin_values in by_source.items():
        total_weight = sum(values[0] for _, values in bin_values)
        total_records = sum(values[1] for _, values in bin_values)
        values_by_bin = dict(bin_values)
        for bin_name in BIN_ORDER:
            values = values_by_bin.get(bin_name, [0.0, 0.0, 0.0])
            lower, upper = BIN_BOUNDS[bin_name]
            rows.append({
                "Distribution_Level": level, "Origin_PUMA_Key": origin, "Destination_PUMA_Key": destination,
                "Mode": mode, "Income_Bin": bin_name, "Income_Bin_Order": BIN_POSITION[bin_name],
                "Distribution_Key": (
                    f"Origin_Mode|{origin}|{mode}"
                    if level == "Origin_Mode" else f"Origin_Any_Mode|{origin}|All"
                ),
                "Bin_Lower_Income": lower, "Bin_Upper_Income": upper,
                "Income_Measure": "household_income",
                "Weighted_Persons": values[0], "Weighted_Share": values[0] / total_weight if total_weight else 0.0,
                "Weighted_Mean_Income": values[2] / values[0] if values[0] else 0.0,
                "Source_Records": int(total_records),
            })
    return pd.DataFrame(rows).sort_values(
        ["Distribution_Level", "Origin_PUMA_Key", "Destination_PUMA_Key", "Mode", "Income_Bin_Order"]
    )


def build_request_mapping(distributions: pd.DataFrame, locations: pd.DataFrame) -> pd.DataFrame:
    puma_by_location = locations.set_index("Location")["PUMA_Key"].to_dict()
    source_records = distributions.groupby(
        ["Distribution_Level", "Origin_PUMA_Key", "Mode"], dropna=False,
    )["Source_Records"].first().to_dict()
    rows = []
    for sheet, mode in (("Drove_Alone", "Drove_Alone"), ("2_Person_Carpool", "2_Person_Carpool")):
        matrix = pd.read_excel(DEMAND_FILE, sheet_name=sheet)
        matrix = matrix.dropna(subset=[matrix.columns[0]])
        destinations = [str(column) for column in matrix.columns[1:]]
        for values in matrix.itertuples(index=False):
            origin = str(values[0])
            origin_puma = puma_by_location[origin]
            for destination, raw_demand in zip(destinations, values[1:]):
                numeric_demand = pd.to_numeric(raw_demand, errors="coerce")
                demand = float(numeric_demand) if pd.notna(numeric_demand) else 0.0
                if demand <= 0:
                    continue
                destination_puma = puma_by_location[destination]
                origin_mode_records = int(source_records.get(("Origin_Mode", origin_puma, mode), 0))
                origin_any_records = int(source_records.get(("Origin_Any_Mode", origin_puma, "All"), 0))
                if origin_mode_records:
                    level, source_record_count = "Origin_Mode", origin_mode_records
                    selected_key = f"Origin_Mode|{origin_puma}|{mode}"
                elif origin_any_records:
                    level, source_record_count = "Origin_Any_Mode", origin_any_records
                    selected_key = f"Origin_Any_Mode|{origin_puma}|All"
                else:
                    level, source_record_count, selected_key = "Zero_Share", 0, ""
                rows.append({
                    "Origin": origin, "Destination": destination, "Mode": mode,
                    "Origin_PUMA_Key": origin_puma, "Destination_PUMA_Key": destination_puma,
                    "Demand": demand, "Origin_Mode_Source_Records": source_record_count,
                    "Distribution_Level_Used": level,
                    "Distribution_Key": selected_key,
                    "Source_Records": source_record_count,
                })
    return pd.DataFrame(rows)


class PUMAIncomeSampler:
    """Reusable sampler for household incomes assigned to runtime requests."""

    def __init__(self, distributions: pd.DataFrame, request_mapping: pd.DataFrame) -> None:
        self.lookup = {
            (row.Origin, row.Destination, row.Mode): row.Distribution_Key
            for row in request_mapping.itertuples(index=False)
        }
        self.distributions: dict[str, list[dict[str, Any]]] = {}
        for key, rows in distributions.groupby("Distribution_Key"):
            self.distributions[key] = rows.to_dict("records")

    @classmethod
    def from_preprocessed_files(cls) -> "PUMAIncomeSampler":
        return cls(
            pd.read_csv(OUTPUT_DIR / "puma_income_distributions.csv", keep_default_na=False),
            pd.read_csv(OUTPUT_DIR / "puma_request_income_mapping.csv", keep_default_na=False),
        )

    def sample(self, origin: str, destination: str, mode: str, rng: random.Random) -> float:
        source_key = self.lookup.get((origin, destination, mode))
        if not source_key:
            raise ValueError(f"No income distribution is available for {origin} -> {destination} ({mode}).")
        rows = self.distributions[source_key]
        selected = rng.choices(rows, weights=[float(row["Weighted_Share"]) for row in rows], k=1)[0]
        lower, upper, mean = float(selected["Bin_Lower_Income"]), float(selected["Bin_Upper_Income"]), float(selected["Weighted_Mean_Income"])
        if not math.isfinite(lower) or not math.isfinite(upper):
            return mean
        return rng.uniform(lower, upper)


def main() -> None:
    origins, destinations = demand_locations()
    locations = sorted(set(origins).union(destinations))
    required_states = {state_from_location_name(location) for location in locations}
    person_files = source_file_audit(required_states)
    location_map = build_location_puma_map(locations, required_states)
    distributions = build_weighted_distributions(person_files, required_states)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    location_map.to_csv(OUTPUT_DIR / "puma_location_mapping.csv", index=False)
    distributions.to_csv(OUTPUT_DIR / "puma_income_distributions.csv", index=False)
    print(json.dumps({
        "required_state_fips": sorted(required_states),
        "person_pums_files": len(person_files),
        "household_pums_files": len(person_files),
        "locations_mapped": len(location_map),
        "distribution_rows": len(distributions),
        "nearest_puma_location_assignments": location_map.loc[
            location_map["PUMA_Assignment_Method"].eq("nearest_puma_fallback"), "Location"
        ].tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
