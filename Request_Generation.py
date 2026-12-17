#!/usr/bin/env python3
"""Generate individual, UAM-feasible requests from preprocessed UAM legs.

Run from the repository root with a scenario selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Scenario_Configuration import load_scenario


UAM_LEGS_FILE = "preprocessed/uam_leg_inputs.xlsx"
INCOME_DISTRIBUTIONS_FILE = "preprocessed/puma_income_distributions.csv"
REQUESTS_FILE = "preprocessed/requests.csv"
ALL_REQUESTS_FILE = "requests_all.csv"
ALL_REQUESTS_COLUMNS = [
    "Study_Request_ID",
    "Household_Income",
    "Value_of_Time_Saving",
    "Willingness_To_Pay",
]
REPORT_FILE = "preprocessed/request_generation_report.json"
MODE_DEMAND_COLUMNS = {
    "Drove_Alone": "Drove_Alone_Demand",
    "2_Person_Carpool": "2_Person_Carpool_Demand",
}
MODE_INCOME_KEY_COLUMNS = {
    "Drove_Alone": "Drove_Alone_Income_Distribution_Key",
    "2_Person_Carpool": "Two_Person_Carpool_Income_Distribution_Key",
}


def allocate_income_bins(
    request_count: int, distribution: pd.DataFrame, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate integer bin quotas using largest remainders, then draw incomes.

    This stratified method preserves each origin-mode distribution's shares as
    closely as possible for the finite number of requests in that flow. It is
    preferable here to unconstrained independent sampling, whose realised
    proportions can be noisy for small OD flows.
    """
    distribution = distribution.sort_values("Income_Bin_Order").reset_index(drop=True)
    shares = distribution["Weighted_Share"].to_numpy(dtype=float)
    exact_counts = shares * request_count
    counts = np.floor(exact_counts).astype(int)
    remainder = request_count - int(counts.sum())
    if remainder:
        fractional = exact_counts - counts
        # Random tie-breaking keeps otherwise equal bins from always receiving
        # the extra individual in the same order.
        priority = np.lexsort((rng.random(len(fractional)), -fractional))
        counts[priority[:remainder]] += 1

    bin_positions = np.repeat(np.arange(len(distribution)), counts)
    rng.shuffle(bin_positions)
    labels = distribution["Income_Bin"].to_numpy()[bin_positions]
    lower = distribution["Bin_Lower_Income"].to_numpy(dtype=float)[bin_positions]
    upper = distribution["Bin_Upper_Income"].to_numpy(dtype=float)[bin_positions]
    # Represent the negative-income bin as a draw up to zero. Keep the upper
    # infinity of the top bin intact; it is replaced with the configurable cap
    # by the caller.
    finite_lower = np.where(np.isfinite(lower), lower, 0.0)
    return labels, finite_lower, upper


def expand_demand_to_requests(legs: pd.DataFrame) -> pd.DataFrame:
    flows = []
    for mode, demand_column in MODE_DEMAND_COLUMNS.items():
        key_column = MODE_INCOME_KEY_COLUMNS[mode]
        required = [demand_column, key_column]
        missing = [column for column in required if column not in legs.columns]
        if missing:
            raise ValueError(
                "UAM-leg inputs are missing income keys. Run Income_Generation.py first. "
                f"Missing: {', '.join(missing)}"
            )
        frame = legs.loc[legs[demand_column].gt(0)].copy()
        frame["Current_Mode"] = mode
        frame["Income_Distribution_Key"] = frame[key_column]
        frame["Flow_Demand"] = frame[demand_column].astype(int)
        flows.append(frame)
    expanded = pd.concat(flows, ignore_index=True)
    return expanded.loc[expanded.index.repeat(expanded["Flow_Demand"])].reset_index(drop=True)


def assign_household_incomes(
    requests: pd.DataFrame, distributions: pd.DataFrame, config: dict,
) -> pd.DataFrame:
    rng = np.random.default_rng(int(config["runtime_parameters"]["income_assignment"]["random_seed"]))
    distributions_by_key = {
        key: group for key, group in distributions.groupby("Distribution_Key", sort=False)
    }
    household_income = np.empty(len(requests), dtype=float)
    income_bins = np.empty(len(requests), dtype=object)
    top_bound = float(config["runtime_parameters"]["request_generation"]["top_income_bin_upper_bound"])

    for key, indices in requests.groupby("Income_Distribution_Key", sort=False).groups.items():
        distribution = distributions_by_key.get(key)
        if distribution is None:
            raise ValueError(f"Income distribution key '{key}' is not in {INCOME_DISTRIBUTIONS_FILE}.")
        positions = np.asarray(indices, dtype=int)
        labels, lower, upper = allocate_income_bins(len(positions), distribution, rng)
        upper = np.where(np.isfinite(upper), upper, top_bound)
        if np.any(upper < lower):
            raise ValueError(f"Invalid income-bin limits for distribution '{key}'.")
        income_bins[positions] = labels
        household_income[positions] = rng.uniform(lower, upper)

    output = requests.copy()
    output["Household_Income_Bin"] = income_bins
    output["Household_Income"] = household_income.round(2)
    return output


def add_costs_and_wtp(requests: pd.DataFrame, config: dict) -> pd.DataFrame:
    runtime = config["runtime_parameters"]
    drive = runtime["current_drive_cost"]
    operating = runtime["uam_operating_costs"]
    uam_vehicle = config["uam_vehicle"]
    uam_air = config["uam_air_leg"]
    uber = runtime["request_generation"]["uber_cost"]

    output = requests.copy()
    current_distance = output["Current_Mode_Travel_Distance_Miles"].astype(float)
    current_time = output["Current_Mode_Travel_Time_Minutes"].astype(float)
    fuel_per_mile = float(drive["fuel_price_per_gallon"]) / float(drive["vehicle_miles_per_gallon"])
    road_variable_cost_per_mile = fuel_per_mile + float(drive["maintenance_cost_per_mile"])
    current_total_cost = (
        current_distance * road_variable_cost_per_mile
        + float(drive["parking_cost"])
        + float(drive["toll_cost"])
    )
    carpool = output["Current_Mode"].eq("2_Person_Carpool")
    current_cost = current_total_cost.where(~carpool, current_total_cost * float(drive["carpool_cost_share"]))

    origin_drive_distance = output["Origin_To_Vertiport_Drive_Distance_Miles"].astype(float)
    origin_drive_cost = origin_drive_distance * road_variable_cost_per_mile
    uber_time = output["Destination_Vertiport_To_Destination_Uber_Time_Minutes"].astype(float)
    uber_distance = output["Destination_Vertiport_To_Destination_Uber_Distance_Miles"].astype(float)
    priced_uber_cost = (
        float(uber["initial_fee"])
        + uber_time * float(uber["cost_per_minute"])
        + uber_distance * float(uber["cost_per_mile"])
    )
    # No Uber is required when the destination vertiport and the traveller's
    # destination coincide, so do not charge a base fare for a zero-length leg.
    uber_cost = priced_uber_cost.where((uber_time > 0.0) | (uber_distance > 0.0), 0.0)

    uam_distance = output["UAM_Direct_Distance_Miles"].astype(float)
    uam_time = uam_distance / float(uam_air["cruise_speed_mph"]) * 60.0 + float(uam_air["fixed_terminal_time_minutes"])
    battery_kwh = (
        float(uam_vehicle["takeoff_battery_kwh"])
        + float(uam_vehicle["landing_battery_kwh"])
        + float(uam_vehicle["hover_battery_kwh"])
        + uam_distance * float(uam_vehicle["flight_battery_kwh_per_mile"])
    )
    level = operating["selected_cost_level"]
    per_flight = operating["per_flight_cost_levels"][level]
    fixed_flight_cost = sum(float(value) for value in per_flight.values()) + float(operating["support_staff_cost_per_flight"])
    # The passenger-facing UAM price requirement includes the scenario profit
    # margin. Access driving and destination Uber remain passenger costs and
    # are deliberately outside this operator markup.
    aircraft_operating_cost = output["Full_Cycle_Aircraft_Cost"].astype(float)
    aircraft_flight_cost = aircraft_operating_cost * (1.0 + float(config["profit_margin"]))
    uam_cost_per_passenger = aircraft_flight_cost / float(uam_vehicle["passenger_capacity"])
    minimum_uam_cost = origin_drive_cost + uber_cost + uam_cost_per_passenger
    total_uam_time = output["Origin_To_Vertiport_Drive_Time_Minutes"].astype(float) + uam_time + uber_time
    time_saving = current_time - total_uam_time
    hourly_household_income = (
        output["Household_Income"].astype(float)
        / float(runtime["willingness_to_pay"]["annual_work_hours"])
    )
    vot = hourly_household_income * float(runtime["willingness_to_pay"]["commute_vot_fraction"])
    value_of_time_saving = time_saving / 60.0 * vot

    output["Current_Travel_Time_Minutes"] = current_time.round(3)
    output["Current_Travel_Cost"] = current_cost.round(2)
    output["Origin_Vertiport_Drive_Cost"] = origin_drive_cost.round(2)
    output["Destination_Uber_Cost"] = uber_cost.round(2)
    output["UAM_Travel_Time_Minutes"] = uam_time.round(3)
    output["UAM_Battery_Usage_kWh"] = output["Full_Cycle_Battery_Usage_kWh"].astype(float).round(3)
    output["UAM_Aircraft_Operating_Cost"] = aircraft_operating_cost.round(2)
    output["UAM_Aircraft_Flight_Cost"] = aircraft_flight_cost.round(2)
    output["UAM_Aircraft_Cost_Per_Passenger"] = uam_cost_per_passenger.round(2)
    output["Minimum_UAM_Travel_Cost"] = minimum_uam_cost.round(2)
    output["Total_UAM_Travel_Time_Minutes"] = total_uam_time.round(3)
    output["Time_Saving_Minutes"] = time_saving.round(3)
    output["Hourly_Household_Income"] = hourly_household_income.round(2)
    output["Hourly_Value_of_Time"] = vot.round(2)
    output["Value_of_Time_Saving"] = value_of_time_saving.round(2)
    # Preserve the raw door-to-door WTP calculation. A negative value indicates
    # that the traveler would need compensation to switch to UAM; the fare bid
    # is separately floored at zero below.
    output["Willingness_To_Pay"] = (current_cost + value_of_time_saving).round(2)
    return output


def add_one_day_time_windows_and_bids(requests: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Create deterministic one-day windows for the UAM flight only.

    Access driving and destination Uber are fixed legs outside the requested
    aircraft time window and are added only after a flight is selected.
    """
    settings = config["runtime_parameters"]["request_generation"]["time_windows"]
    rng = np.random.default_rng(int(settings["random_seed"]))
    count = len(requests)
    earliest_departure = rng.uniform(
        float(settings["departure_start_hour"]) * 60.0,
        float(settings["departure_end_hour"]) * 60.0,
        size=count,
    ).astype(int)
    departure_window = rng.integers(
        int(settings["departure_window_min_minutes"]),
        int(settings["departure_window_max_minutes"]) + 1,
        size=count,
    )
    arrival_slack = rng.integers(
        int(settings["arrival_slack_min_minutes"]),
        int(settings["arrival_slack_max_minutes"]) + 1,
        size=count,
    )
    latest_departure = earliest_departure + departure_window
    uam_flight_time = requests["UAM_Direct_Travel_Time_Minutes"].to_numpy(dtype=float)
    earliest_arrival = (earliest_departure + uam_flight_time).astype(int)
    latest_arrival = (latest_departure + uam_flight_time + arrival_slack).astype(int)

    def time_text(minutes: np.ndarray) -> list[str]:
        return [f"{value // 60:02d}:{value % 60:02d}" for value in minutes]

    output = requests.copy()
    output["Earliest_Departure"] = time_text(earliest_departure)
    output["Latest_Departure"] = time_text(latest_departure)
    output["Earliest_Arrival"] = time_text(earliest_arrival)
    output["Latest_Arrival"] = time_text(latest_arrival)
    output["Service_Time_Seconds"] = int(settings["service_time_seconds"])
    # WTP represents the passenger's full door-to-door budget. Origin access
    # driving and destination Uber are fixed passenger expenses outside the
    # auction, so only the remainder can be bid for the UAM fare itself.
    output["Original_Bid"] = output["Willingness_To_Pay"]
    output["Maximum_UAM_Fare_Bid"] = (
        output["Willingness_To_Pay"]
        - output["Origin_Vertiport_Drive_Cost"]
        - output["Destination_Uber_Cost"]
    ).clip(lower=0.0).round(2)
    output["Bid"] = output["Maximum_UAM_Fare_Bid"]
    return output


def write_od_cluster_summary(requests: pd.DataFrame, path: Path) -> pd.DataFrame:
    clusters = (
        requests.groupby(
            ["Origin_Vertiport_ID", "Origin_Vertiport_Name", "Destination_Vertiport_ID", "Destination_Vertiport_Name"],
            dropna=False,
        )
        .size()
        .reset_index(name="Request_Count")
        .sort_values("Request_Count", ascending=False)
    )
    clusters.to_csv(path, index=False)
    return clusters


def main() -> None:
    parser = argparse.ArgumentParser(description="Create filtered individual UAM requests.")
    parser.add_argument("--cost-level", required=True, choices=["low", "mid", "high"])
    parser.add_argument("--battery-level", required=True, choices=["1x", "2x", "3x"])
    parser.add_argument("--profit-level", required=True, choices=["zero", "twenty_five_percent"])
    args = parser.parse_args()
    config, scenario_dir, scenario_id = load_scenario(args.cost_level, args.battery_level, args.profit_level)
    base = Path("Samples/US_Northeast")
    scenario_preprocessed = scenario_dir / "preprocessed"
    legs = pd.read_excel(scenario_preprocessed / "uam_leg_inputs.xlsx", sheet_name="UAM_Legs")
    distributions = pd.read_csv(base / INCOME_DISTRIBUTIONS_FILE, keep_default_na=False)
    income_measures = set(distributions.get("Income_Measure", pd.Series(dtype=str)).dropna().unique())
    if income_measures != {"household_income"}:
        raise ValueError(
            "The income distributions are not household-income distributions. "
            "Run Income_Generation.py before generating requests."
        )
    requests = assign_household_incomes(expand_demand_to_requests(legs), distributions, config)
    requests.insert(0, "Study_Request_ID", np.arange(1, len(requests) + 1))
    requests = add_costs_and_wtp(requests, config)
    # Retain only the complete-study-demand fields needed by the VTTS, WTP,
    # and household-income visualizations. The auction still receives the
    # full filtered request table below.
    requests.loc[:, ALL_REQUESTS_COLUMNS].to_csv(
        scenario_preprocessed / ALL_REQUESTS_FILE, index=False
    )

    filters = config["runtime_parameters"]["request_filters"]
    total = len(requests)
    after_range = requests.loc[requests["UAM_Range_Feasible"].eq(1)].copy()
    after_wtp = after_range.loc[
        after_range["Willingness_To_Pay"].ge(after_range["Minimum_UAM_Travel_Cost"])
    ].copy()
    final = after_wtp.loc[
        after_wtp["Time_Saving_Minutes"].ge(float(filters["minimum_time_saving_minutes_to_retain"]))
    ].copy()
    final.insert(0, "Request_ID", np.arange(1, len(final) + 1))
    final = add_one_day_time_windows_and_bids(final, config)
    clusters = write_od_cluster_summary(final, scenario_preprocessed / "od_cluster_summary.csv")

    report = {
        "scenario_id": scenario_id,
        "cost_level": args.cost_level,
        "battery_level": args.battery_level,
        "profit_margin": config["profit_margin"],
        "total_network_demand": total,
        "dropped_full_cycle_range_infeasible": total - len(after_range),
        "remaining_after_full_cycle_range_filter": len(after_range),
        "dropped_willingness_to_pay_below_minimum_uam_cost": len(after_range) - len(after_wtp),
        "remaining_after_willingness_to_pay_filter": len(after_wtp),
        "dropped_below_minimum_time_saving": len(after_wtp) - len(final),
        "final_retained_requests": len(final),
        "od_clusters": len(clusters),
        "minimum_requests_per_od_cluster": int(clusters["Request_Count"].min()) if not clusters.empty else 0,
        "median_requests_per_od_cluster": float(clusters["Request_Count"].median()) if not clusters.empty else 0.0,
        "maximum_requests_per_od_cluster": int(clusters["Request_Count"].max()) if not clusters.empty else 0,
    }
    output_path = scenario_preprocessed / "requests.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(output_path, index=False)
    (scenario_preprocessed / "request_generation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
