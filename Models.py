"""Small data objects used by the single-day UAM auction."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    """One individual UAM request, already filtered during preprocessing."""

    request_id: int
    origin_id: int
    destination_id: int
    earliest_departure: float
    latest_departure: float
    earliest_arrival: float
    latest_arrival: float
    service_time_minutes: float
    bid: float
    household_income: float = 0.0
    origin_access_minutes: float = 0.0
    destination_access_minutes: float = 0.0


@dataclass(frozen=True)
class Depot:
    """A possible home depot for an otherwise unlimited aircraft fleet."""

    depot_id: str
    latitude: float
    longitude: float


@dataclass
class CandidateBundle:
    """A fixed direct UAM flight serving one origin--destination vertiport pair."""

    candidate_id: str
    request_ids: tuple[int, ...]
    origin_id: int
    destination_id: int
    depot_id: str | None
    departure_minutes: float
    arrival_minutes: float
    total_cost: float
    total_bid: float
    cycle_distance_miles: float
    battery_kwh: float
    seed_request_id: int
    time_cluster_id: int
