"""Convex hull construction and the immutable polygon used by combat geometry.

Authored hurt/hit regions are stored as loose point sets; loading normalises
them through a monotone-chain hull so every downstream algorithm can assume a
counter-clockwise, strictly convex polygon.  A degenerate hull (collinear or
coincident points) is rejected instead of silently producing bad normals.
"""

from __future__ import annotations

from dataclasses import dataclass

from street_fighter_ii.collision.geometry import (
    AABB,
    EPSILON,
    Point,
    aabb_of,
    cross,
    dot,
    normalize,
    perpendicular,
    shape_area,
    sub,
)

MIN_AREA = 0.5


def convex_hull(points: list[Point] | tuple[Point, ...]) -> tuple[Point, ...]:
    """Monotone chain hull, returned counter-clockwise without collinear points."""
    unique = sorted({(round(x, 6), round(y, 6)) for x, y in points})
    if len(unique) < 3:
        raise ValueError("a convex polygon needs at least three distinct points")

    def build(sequence: list[Point]) -> list[Point]:
        chain: list[Point] = []
        for point in sequence:
            while (
                len(chain) >= 2
                and cross(sub(chain[-1], chain[-2]), sub(point, chain[-2])) <= EPSILON
            ):
                chain.pop()
            chain.append(point)
        return chain

    lower = build(unique)
    upper = build(list(reversed(unique)))
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        raise ValueError("points are collinear; cannot build a convex hull")
    if shape_area(tuple(hull)) < MIN_AREA:
        raise ValueError("convex hull is degenerate (near-zero area)")
    return tuple(hull)


@dataclass(frozen=True, slots=True)
class Polygon:
    """Immutable convex polygon with cached normals and bounds."""

    points: tuple[Point, ...]
    normals: tuple[Point, ...]
    bounds: AABB

    @classmethod
    def from_points(cls, points: list[Point] | tuple[Point, ...]) -> Polygon:
        hull = convex_hull(points)
        normals = tuple(
            normalize(perpendicular(sub(hull[(i + 1) % len(hull)], hull[i])))
            for i in range(len(hull))
        )
        return cls(hull, normals, aabb_of(hull))

    @classmethod
    def box(cls, x: float, y: float, width: float, height: float) -> Polygon:
        return cls.from_points(
            [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
        )

    def translated(self, dx: float, dy: float) -> Polygon:
        return Polygon(
            tuple((x + dx, y + dy) for x, y in self.points),
            self.normals,
            (
                self.bounds[0] + dx,
                self.bounds[1] + dy,
                self.bounds[2] + dx,
                self.bounds[3] + dy,
            ),
        )

    def mirrored(self) -> Polygon:
        """Mirror across the vertical axis (used for facing swaps)."""
        mirrored = tuple((-x, y) for x, y in self.points)
        # Mirroring reverses winding; rebuild so normals stay outward-facing.
        return Polygon.from_points(mirrored)

    @property
    def center(self) -> Point:
        count = len(self.points)
        return (
            sum(p[0] for p in self.points) / count,
            sum(p[1] for p in self.points) / count,
        )

    def project(self, axis: Point) -> tuple[float, float]:
        values = [dot(point, axis) for point in self.points]
        return min(values), max(values)

    def support(self, direction: Point) -> Point:
        best = self.points[0]
        best_value = dot(best, direction)
        for point in self.points[1:]:
            value = dot(point, direction)
            if value > best_value:
                best, best_value = point, value
        return best
