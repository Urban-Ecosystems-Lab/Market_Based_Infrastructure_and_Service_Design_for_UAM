"""Ascending auction for mutually exclusive single-day UAM candidates."""

from __future__ import annotations

from Models import CandidateBundle, Request


def solve_auction(
    requests: dict[int, Request],
    candidates: list[CandidateBundle],
    price_increase_rate: float = 0.10,
    profit_margin: float = 0.0,
) -> tuple[set[int], list[CandidateBundle], dict[int, float]]:
    """Select non-overlapping flights once their active bids cover their cost.

    Aircraft are unlimited, so candidates conflict only if they share a rider.
    """
    if price_increase_rate <= 0:
        raise ValueError("price_increase_rate must be positive.")
    active = set(requests)
    served: set[int] = set()
    prices = {request_id: 0.0 for request_id in requests}
    # Larger shared flights are evaluated first at every ascending-price step.
    # Python's stable sort preserves the generator order as the tie-breaker.
    candidates = sorted(candidates, key=lambda candidate: -len(candidate.request_ids))
    selected: list[CandidateBundle] = []
    while active:
        for request_id in active:
            prices[request_id] = round(prices[request_id] + price_increase_rate, 2)
        active = {request_id for request_id in active if prices[request_id] <= requests[request_id].bid}
        newly_selected: list[CandidateBundle] = []
        for candidate in candidates:
            rider_ids = set(candidate.request_ids)
            if rider_ids & served or not rider_ids <= active:
                continue
            if sum(prices[rider_id] for rider_id in rider_ids) >= candidate.total_cost * (1.0 + profit_margin):
                newly_selected.append(candidate)
                served.update(rider_ids)
        if newly_selected:
            selected.extend(newly_selected)
            active -= served
    return served, selected, prices
