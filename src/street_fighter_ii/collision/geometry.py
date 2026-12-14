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
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def aabb_swept(first: AABB, second: AABB) -> AABB:
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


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
