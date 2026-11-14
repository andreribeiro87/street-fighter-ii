"""GJK convex distance with witness points.

SAT answers *"do these overlap?"*; GJK answers *"how far apart are they, and
where?"*.  The distance is used for range admission and attack acceptance, and
the witness points drive debug drawing.  Iterations are bounded and a failure
to converge is reported to the caller rather than being silently treated as a
miss.
"""

from __future__ import annotations

from dataclasses import dataclass

from street_fighter_ii.collision.geometry import (
    EPSILON,
    Point,
    add,
    cross,
    dot,
    length_squared,
    mul,
    sub,
)
from street_fighter_ii.collision.hull import Polygon

ORIGIN: Point = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class DistanceResult:
    distance: float
    point_a: Point
    point_b: Point
    iterations: int
    converged: bool


def _support_pair(
    a: Polygon, b: Polygon, direction: Point
) -> tuple[Point, Point, Point]:
    """Support point of the Minkowski difference plus its witnesses."""
    point_a = a.support(direction)
    point_b = b.support((-direction[0], -direction[1]))
    return (
        (point_a[0] - point_b[0], point_a[1] - point_b[1]),
        point_a,
        point_b,
    )


def _closest_on_segment(a: Point, b: Point) -> tuple[Point, tuple[float, float]]:
    ab = sub(b, a)
    denominator = dot(ab, ab)
    if denominator <= EPSILON:
        return a, (1.0, 0.0)
    t = -dot(a, ab) / denominator
    if t <= 0.0:
        return a, (1.0, 0.0)
    if t >= 1.0:
        return b, (0.0, 1.0)
    return add(a, mul(ab, t)), (1.0 - t, t)


def _closest_on_triangle(
    a: Point, b: Point, c: Point
) -> tuple[Point, tuple[float, float, float]]:
    """Closest point from the origin to a triangle, with barycentric weights."""
    ab = sub(b, a)
    bc = sub(c, b)
    ca = sub(a, c)
    d1 = cross(ab, sub(ORIGIN, a))
    d2 = cross(bc, sub(ORIGIN, b))
    d3 = cross(ca, sub(ORIGIN, c))
    has_negative = d1 < -EPSILON or d2 < -EPSILON or d3 < -EPSILON
    has_positive = d1 > EPSILON or d2 > EPSILON or d3 > EPSILON
    if not (has_negative and has_positive):
        return ORIGIN, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

    best_distance = float("inf")
    best_point: Point = ORIGIN
    best_weights = (0.0, 0.0, 0.0)
    for start, end, first, second in ((a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)):
        point, (t0, t1) = _closest_on_segment(start, end)
        distance = length_squared(point)
        if distance < best_distance:
            weights = [0.0, 0.0, 0.0]
            weights[first] = t0
            weights[second] = t1
            best_distance = distance
            best_point = point
            best_weights = (weights[0], weights[1], weights[2])
    return best_point, best_weights


def _trim(
    simplex: list[tuple[Point, Point, Point]], weights: list[float]
) -> tuple[list[tuple[Point, Point, Point]], list[float]]:
    kept_vertices: list[tuple[Point, Point, Point]] = []
    kept_weights: list[float] = []
    for vertex, weight in zip(simplex, weights, strict=False):
        if weight > 1e-9:
            kept_vertices.append(vertex)
            kept_weights.append(weight)
    if not kept_vertices:  # numerical corner: keep the newest vertex
        return [simplex[-1]], [1.0]
    return kept_vertices, kept_weights


def gjk_distance(
    first: Polygon,
    second: Polygon,
    max_iterations: int = 32,
    tolerance: float = 1e-5,
) -> DistanceResult:
    simplex: list[tuple[Point, Point, Point]] = [
        _support_pair(first, second, (1.0, 0.0))
    ]
    closest: Point = simplex[0][0]
    weights: list[float] = [1.0]
    converged = False
    iterations = 0

    for iterations in range(1, max_iterations + 1):
        if length_squared(closest) <= tolerance * tolerance:
            converged = True
            break
        search = (-closest[0], -closest[1])
        candidate = _support_pair(first, second, search)
        # No progress towards the origin means the current simplex is optimal.
        if dot(candidate[0], search) - dot(closest, search) <= tolerance:
            converged = True
            break

        simplex.append(candidate)
        if len(simplex) == 2:
            closest, (t0, t1) = _closest_on_segment(simplex[0][0], simplex[1][0])
            weights = [t0, t1]
        elif len(simplex) >= 3:
            closest, raw = _closest_on_triangle(
                simplex[0][0], simplex[1][0], simplex[2][0]
            )
            weights = list(raw)
        simplex, weights = _trim(simplex, weights)
        if length_squared(closest) <= tolerance * tolerance:
            converged = True
            break

    witness_a = [0.0, 0.0]
    witness_b = [0.0, 0.0]
    for (_, point_a, point_b), weight in zip(simplex, weights, strict=False):
        witness_a[0] += point_a[0] * weight
        witness_a[1] += point_a[1] * weight
        witness_b[0] += point_b[0] * weight
        witness_b[1] += point_b[1] * weight
    distance = length_squared(closest) ** 0.5
    return DistanceResult(
        distance=distance,
        point_a=(witness_a[0], witness_a[1]),
        point_b=(witness_b[0], witness_b[1]),
        iterations=iterations,
        converged=converged,
    )
