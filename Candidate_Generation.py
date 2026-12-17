"""Candidate generation for direct, single-flight UAM service.

Every candidate is one aircraft trip for one vertiport OD pair.  There is no
pickup/dropoff sequencing: a candidate only needs a common feasible departure
time for up to ``uam_capacity`` riders.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from Models import CandidateBundle, Request


def load_candidate_config(config_path: str = "candidate_generation_config.json") -> dict:
    """Load direct-UAM candidate settings and fill deliberate defaults."""
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    defaults = {
        "uam_capacity": 4,
        "target_cluster_size": 20,
        "max_time_clusters_per_request": 3,
        "bid_sampling_exponent": 1.0,
        "random_seed": 42,
    }
    for key, value in defaults.items():
        config.setdefault(key, value)
    if config["uam_capacity"] < 1:
        raise ValueError("uam_capacity must be at least one.")
    if config["target_cluster_size"] < 1:
        raise ValueError("target_cluster_size must be at least one.")
    return config


def _time_clusters(
    members: list[Request], target_size: int, memberships_per_request: int,
) -> list[list[Request]]:
    """Build overlapping k-means time clusters within one OD group.

    Features are the midpoints of the requested UAM departure and arrival
    windows. Every request is assigned to its nearest ``memberships_per_request``
    centroids, creating controlled overlap for boundary requests.
    """
    if len(members) <= target_size:
        return [members]
    cluster_count = int(np.ceil(len(members) / target_size))
    features = np.asarray([
        [
            (request.earliest_departure + request.latest_departure) / 2.0,
            (request.earliest_arrival + request.latest_arrival) / 2.0,
        ]
        for request in members
    ], dtype=float)
    # Standardisation prevents one time dimension from dominating solely due to
    # a wider numerical spread.
    scales = features.std(axis=0)
    scales[scales == 0.0] = 1.0
    normalised = (features - features.mean(axis=0)) / scales
    # Deterministic chronological initial centroids make scenario runs repeatable.
    order = np.argsort(normalised[:, 0], kind="stable")
    initial_positions = np.linspace(0, len(members) - 1, cluster_count).round().astype(int)
    centroids = normalised[order[initial_positions]].copy()
    for _ in range(100):
        distances = ((normalised[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        updated = centroids.copy()
        for cluster_id in range(cluster_count):
            cluster_points = normalised[labels == cluster_id]
            if len(cluster_points):
                updated[cluster_id] = cluster_points.mean(axis=0)
        if np.allclose(updated, centroids, atol=1e-8):
            break
        centroids = updated
    distances = ((normalised[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    memberships = min(int(memberships_per_request), cluster_count)
    nearest_clusters = np.argsort(distances, axis=1, kind="stable")[:, :memberships]
    clusters: list[list[Request]] = [[] for _ in range(cluster_count)]
    for member, cluster_ids in zip(members, nearest_clusters):
        for cluster_id in cluster_ids:
            clusters[int(cluster_id)].append(member)
    # K-means can leave an unused centroid in a degenerate time pattern.
    return [cluster for cluster in clusters if cluster]


def _feasible_schedule(group: Iterable[Request], flight_minutes: float) -> tuple[float, float] | None:
    """Return one common flight schedule satisfying all rider time windows."""
    riders = list(group)
    # Windows are specified directly for UAM boarding and UAM exit times.
    departure_lower = max(
        max(r.earliest_departure for r in riders),
        max(r.earliest_arrival - flight_minutes for r in riders),
    )
    departure_upper = min(
        min(r.latest_departure for r in riders),
        min(r.latest_arrival - flight_minutes for r in riders),
    )
    if departure_lower > departure_upper + 1e-9:
        return None
    return departure_lower, departure_lower + flight_minutes


def _weighted_order(seed: Request, pool: list[Request], rng: random.Random, exponent: float) -> list[Request]:
    """Return riders in probabilistic bid order after the mandatory seed."""
    remaining = [r for r in pool if r.request_id != seed.request_id]
    ordered = [seed]
    while remaining:
        weights = [max(r.bid, 0.0) ** exponent for r in remaining]
        if sum(weights) <= 0:
            selected = rng.choice(remaining)
        else:
            selected = rng.choices(remaining, weights=weights, k=1)[0]
        ordered.append(selected)
        remaining.remove(selected)
    return ordered


def generate_direct_od_candidate_bundles(
    requests: dict[int, Request],
    flight_minutes_by_od: dict[tuple[int, int], float],
    cycle_by_od: dict[tuple[int, int], dict],
    config: dict,
) -> list[CandidateBundle]:
    """Generate direct-flight bundles while considering each request at least once."""
    capacity = int(config["uam_capacity"])
    target_size = int(config["target_cluster_size"])
    memberships_per_request = int(config["max_time_clusters_per_request"])
    rng = random.Random(int(config["random_seed"]))
    by_od: dict[tuple[int, int], list[Request]] = defaultdict(list)
    for request in requests.values():
        by_od[(request.origin_id, request.destination_id)].append(request)

    candidates: list[CandidateBundle] = []
    # The same rider set can be reached from several seeds or overlapping time
    # clusters. A shared signature retains the first deterministic schedule and
    # prevents redundant alternatives from entering the auction.
    candidate_signatures: set[tuple[int, int, tuple[int, ...]]] = set()
    counter = 1
    for od, members in sorted(by_od.items()):
        flight_minutes = flight_minutes_by_od[od]
        cycle = cycle_by_od[od]
        def add_candidate(chosen: list[Request], seed: Request, cluster_id: int) -> None:
            """Save one feasible prefix unless the rider set was already emitted."""
            nonlocal counter
            schedule = _feasible_schedule(chosen, flight_minutes)
            if schedule is None:
                raise RuntimeError(
                    f"Request {seed.request_id} has no feasible candidate in "
                    f"OD {od}, time cluster {cluster_id}."
                )
            ids = tuple(sorted(r.request_id for r in chosen))
            signature = (od[0], od[1], ids)
            if signature in candidate_signatures:
                return
            candidate_signatures.add(signature)
            candidates.append(CandidateBundle(
                candidate_id=f"uam_{counter}",
                request_ids=ids,
                origin_id=od[0],
                destination_id=od[1],
                depot_id=cycle["depot_id"],
                departure_minutes=schedule[0],
                arrival_minutes=schedule[1],
                total_cost=float(cycle["cost"]),
                total_bid=sum(r.bid for r in chosen),
                cycle_distance_miles=float(cycle["distance_miles"]),
                battery_kwh=float(cycle["battery_kwh"]),
                seed_request_id=seed.request_id,
                time_cluster_id=cluster_id,
            ))
            counter += 1

        for cluster_id, cluster in enumerate(
            _time_clusters(members, target_size, memberships_per_request), start=1,
        ):
            for seed in cluster:  # mandatory coverage seed
                chosen: list[Request] = [seed]
                # Keep the one-person candidate and every subsequent feasible
                # insertion prefix through aircraft capacity.
                add_candidate(chosen, seed, cluster_id)
                for option in _weighted_order(seed, cluster, rng, float(config["bid_sampling_exponent"]))[1:]:
                    if len(chosen) == capacity:
                        break
                    if _feasible_schedule([*chosen, option], flight_minutes) is not None:
                        chosen.append(option)
                        add_candidate(chosen, seed, cluster_id)
    return candidates
