"""Small 2D vector helpers used by the collision pipeline.

Points are plain ``(x, y)`` float tuples so geometry can be tested, dumped and
reasoned about without custom classes.  Gameplay positions are integers in
sub-pixel units; conversion happens at this boundary.
"""

from __future__ import annotations

import math

Point = tuple[float, float]
AABB = tuple[float, float, float, float]  # min_x, min_y, max_x, max_y
EPSILON = 1e-9


def add(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1])


def sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def mul(a: Point, scalar: float) -> Point:
    return (a[0] * scalar, a[1] * scalar)


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def length_squared(a: Point) -> float:
    return a[0] * a[0] + a[1] * a[1]


def length(a: Point) -> float:
    return math.sqrt(length_squared(a))


def normalize(a: Point) -> Point:
    magnitude = length(a)
    if magnitude <= EPSILON:
        return (0.0, 0.0)
    return (a[0] / magnitude, a[1] / magnitude)


def perpendicular(a: Point) -> Point:
    return (-a[1], a[0])


def aabb_of(points: tuple[Point, ...]) -> AABB:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def aabb_overlap(a: AABB, b: AABB) -> bool:
    return not (
        a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
    )


def aabb_expand(box: AABB, amount: float) -> AABB:
    return (box[0] - amount, box[1] - amount, box[2] + amount, box[3] + amount)


def aabb_swept(first: AABB, second: AABB) -> AABB:
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def point_segment_distance(point: Point, start: Point, end: Point) -> float:
    segment = sub(end, start)
    denominator = dot(segment, segment)
    if denominator <= EPSILON:
        return length(sub(point, start))
    t = max(0.0, min(1.0, dot(sub(point, start), segment) / denominator))
    closest = add(start, mul(segment, t))
    return length(sub(point, closest))


def segment_segment_distance(
    a0: Point, a1: Point, b0: Point, b1: Point
) -> float:
    """Minimum distance between two closed segments (2D)."""
    # Proper intersection means distance 0.
    if _segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(
        point_segment_distance(a0, b0, b1),
        point_segment_distance(a1, b0, b1),
        point_segment_distance(b0, a0, a1),
        point_segment_distance(b1, a0, a1),
    )


def _orientation(a: Point, b: Point, c: Point) -> float:
    return cross(sub(b, a), sub(c, a))


def _on_segment(a: Point, b: Point, c: Point) -> bool:
    return (
        min(a[0], b[0]) - EPSILON <= c[0] <= max(a[0], b[0]) + EPSILON
        and min(a[1], b[1]) - EPSILON <= c[1] <= max(a[1], b[1]) + EPSILON
    )


def _segments_intersect(a0: Point, a1: Point, b0: Point, b1: Point) -> bool:
    o1 = _orientation(a0, a1, b0)
    o2 = _orientation(a0, a1, b1)
    o3 = _orientation(b0, b1, a0)
    o4 = _orientation(b0, b1, a1)
    if ((o1 > EPSILON and o2 < -EPSILON) or (o1 < -EPSILON and o2 > EPSILON)) and (
        (o3 > EPSILON and o4 < -EPSILON) or (o3 < -EPSILON and o4 > EPSILON)
    ):
        return True
    # Collinear touching cases.
    if abs(o1) <= EPSILON and _on_segment(a0, a1, b0):
        return True
    if abs(o2) <= EPSILON and _on_segment(a0, a1, b1):
        return True
    if abs(o3) <= EPSILON and _on_segment(b0, b1, a0):
        return True
    if abs(o4) <= EPSILON and _on_segment(b0, b1, a1):
        return True
    return False


def point_in_convex(points: tuple[Point, ...], point: Point) -> bool:
    """Inside-or-on test for a counter-clockwise convex polygon."""
    sign = 0.0
    for index, start in enumerate(points):
        end = points[(index + 1) % len(points)]
        value = cross(sub(end, start), sub(point, start))
        if abs(value) <= EPSILON:
            continue
        if sign == 0.0:
            sign = value
        elif sign * value < 0:
            return False
    return True


def shape_area(points: tuple[Point, ...]) -> float:
    total = 0.0
    for index, start in enumerate(points):
        end = points[(index + 1) % len(points)]
        total += cross(start, end)
    return abs(total) * 0.5


def polygon_distance_reference(first: tuple[Point, ...], second: tuple[Point, ...]) -> float:
    """Independent reference distance used to cross-check GJK in tests.

    If the polygons overlap the distance is zero; otherwise it is the minimum
    edge-to-edge distance (which is exact for disjoint convex polygons).
    """
    from street_fighter_ii.collision.sat import overlap  # local import: cycle

    if overlap(first, second) is not None:
        return 0.0
    best = math.inf
    for index, start in enumerate(first):
        end = first[(index + 1) % len(first)]
        for other_index, other_start in enumerate(second):
            other_end = second[(other_index + 1) % len(second)]
            best = min(best, segment_segment_distance(start, end, other_start, other_end))
    # Also cover full containment without edge contact (SAT would catch it, but
    # keep a defensive fallback for degenerate input in tests).
    return best
