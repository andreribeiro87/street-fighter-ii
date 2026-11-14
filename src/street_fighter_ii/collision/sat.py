"""Separating Axis Theorem overlap test.

SAT is the authoritative overlap decision for combat geometry.  Housing the
convex regions as authored point sets keeps the test exact for the shapes the
game actually uses (boxes, trapezoids, slanted limbs), unlike sprite silhouettes.
"""

from __future__ import annotations

from dataclasses import dataclass

from street_fighter_ii.collision.geometry import EPSILON, Point, dot, sub
from street_fighter_ii.collision.hull import Polygon


@dataclass(frozen=True, slots=True)
class Contact:
    normal: Point  # pointing from the first polygon towards the second
    penetration: float
    point: Point

    def is_touching(self) -> bool:
        return self.penetration <= EPSILON


def _axes(first: Polygon, second: Polygon) -> tuple[Point, ...]:
    return first.normals + second.normals


def overlap(
    first: Polygon | tuple[Point, ...],
    second: Polygon | tuple[Point, ...],
) -> Contact | None:
    """Return the minimum-translation contact, or ``None`` when separated."""
    polygon_a = first if isinstance(first, Polygon) else Polygon.from_points(first)
    polygon_b = second if isinstance(second, Polygon) else Polygon.from_points(second)

    best_penetration = float("inf")
    best_axis: Point | None = None
    for axis in _axes(polygon_a, polygon_b):
        if abs(axis[0]) <= EPSILON and abs(axis[1]) <= EPSILON:
            continue
        min_a, max_a = polygon_a.project(axis)
        min_b, max_b = polygon_b.project(axis)
        overlap_amount = min(max_a, max_b) - max(min_a, min_b)
        if overlap_amount < 0.0:
            return None
        if overlap_amount < best_penetration:
            best_penetration = overlap_amount
            best_axis = axis

    if best_axis is None:
        return None

    # Orient the normal from A towards B so callers can push in one direction.
    direction = sub(polygon_b.center, polygon_a.center)
    normal = (
        best_axis
        if dot(direction, best_axis) >= 0.0
        else (-best_axis[0], -best_axis[1])
    )

    # A support point on B along the normal is a reasonable contact location.
    support = polygon_b.support(normal)
    return Contact(normal, max(0.0, best_penetration), support)
