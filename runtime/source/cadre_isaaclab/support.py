"""Seat test for cube support: torch only, so it is testable outside Isaac Sim."""
from __future__ import annotations

# A seated cube's lowest point lies within this distance of the supporting top face.
SEAT_TOLERANCE_M = .01


def seated(top, base, base_geometry):
    """top's lowest point at base's top face and top's center inside that face's horizontal footprint."""
    gap = (top["corners"][..., 2].amin(1) - base["corners"][..., 2].amax(1)).abs()
    local = (base["rotation"].transpose(1, 2) @ (top["position"] - base["position"])[..., None]).squeeze(-1)
    half = base_geometry[:, :2].abs().amax(0)
    return (gap <= SEAT_TOLERANCE_M) & (local[:, :2].abs() <= half).all(-1)
