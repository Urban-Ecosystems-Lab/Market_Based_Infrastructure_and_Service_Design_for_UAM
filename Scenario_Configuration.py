"""Shared scenario selection and output locations for the US Northeast case."""

from __future__ import annotations

import copy
import json
from pathlib import Path


SCENARIO_ROOT = Path("Samples/US_Northeast")
CONFIG_FILE = SCENARIO_ROOT / "input_generation_config.json"
SCENARIO_OUTPUT_ROOT = SCENARIO_ROOT / "scenarios"


def load_scenario(cost_level: str, battery_level: str, profit_level: str) -> tuple[dict, Path, str]:
    with CONFIG_FILE.open(encoding="utf-8") as handle:
        config = json.load(handle)
    dimensions = config["scenario_dimensions"]
    if cost_level not in dimensions["cost_levels"]:
        raise ValueError(f"Unknown cost level '{cost_level}'.")
    if battery_level not in dimensions["battery_capacity_levels_kwh"]:
        raise ValueError(f"Unknown battery level '{battery_level}'.")
    if profit_level not in dimensions["profit_margins"]:
        raise ValueError(f"Unknown profit level '{profit_level}'.")

    resolved = copy.deepcopy(config)
    resolved["uam_vehicle"]["battery_capacity_kwh"] = float(
        dimensions["battery_capacity_levels_kwh"][battery_level]
    )
    resolved["runtime_parameters"]["uam_operating_costs"]["selected_cost_level"] = cost_level
    resolved["profit_margin"] = float(dimensions["profit_margins"][profit_level])
    scenario_id = f"cost_{cost_level}__battery_{battery_level}__profit_{profit_level}"
    return resolved, SCENARIO_OUTPUT_ROOT / scenario_id, scenario_id
