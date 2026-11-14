"""Broad phase: swept AABB sweep-and-prune.

With two fighters and a handful of projectiles a spatial tree is pure overhead.
A single-axis sweep over swept bounding boxes gives candidate pairs in
near-linear time and is trivially cross-checked against brute force.
"""

from __future__ import annotations

from dataclasses import dataclass

from street_fighter_ii.collision.geometry import AABB


@dataclass(frozen=True, slots=True)
class Candidate:
    first: int
    second: int

    def key(self) -> tuple[int, int]:
        return (
            (self.first, self.second)
            if self.first < self.second
            else (self.second, self.first)
        )


def sweep_and_prune(boxes: list[tuple[int, AABB]]) -> list[Candidate]:
    """Return id pairs whose AABBs overlap (touching counts) on both axes."""
    ordered = sorted(boxes, key=lambda entry: (entry[1][0], entry[0]))
    active: list[tuple[int, AABB]] = []
    candidates: list[Candidate] = []
    for identifier, box in ordered:
        # Drop boxes that end before this box starts on the sweep axis.
        active = [item for item in active if item[1][2] >= box[0]]
        for other_id, other in active:
            if other[3] < box[1] or box[3] < other[1]:
                continue
            candidates.append(Candidate(other_id, identifier))
        active.append((identifier, box))
    return candidates
