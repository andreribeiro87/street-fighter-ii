"""Continuous collision detection with swept SAT.

Fighters, limbs and projectiles move several pixels per tick.  Testing only the
end-of-tick pose lets a fast attack or fireball tunnel through a hurtbox, so
each pair's translation over the tick is swept and the earliest time of impact
is reported.  Rotation inside a tick is not modelled; authored geometry changes
only at tick boundaries, where an immediate overlap test covers shape changes.
"""

from __future__ import annotations

from street_fighter_ii.collision.geometry import EPSILON, Point, dot, sub
from street_fighter_ii.collision.hull import Polygon


def time_of_impact(
    first: Polygon,
    translation_first: Point,
    second: Polygon,
    translation_second: Point = (0.0, 0.0),
) -> float | None:
    """Fraction of the tick in ``[0, 1]`` when the shapes first touch.

    Returns ``None`` when they never overlap during the sweep.  A shape that is
    already overlapping yields ``0.0``.
    """
    relative = sub(translation_first, translation_second)
    enter = 0.0
    exit_ = 1.0

    for axis in first.normals + second.normals:
        if abs(axis[0]) <= EPSILON and abs(axis[1]) <= EPSILON:
            continue
        min_first, max_first = first.project(axis)
        min_second, max_second = second.project(axis)
        speed = dot(relative, axis)
        lower_first = min_first
        upper_first = max_first
        lower_second = min_second
        upper_second = max_second

        if abs(speed) <= EPSILON:
            if (
                upper_first < lower_second - EPSILON
                or upper_second < lower_first - EPSILON
            ):
                return None
            continue

        t_low = (lower_second - upper_first) / speed
        t_high = (upper_second - lower_first) / speed
        if t_low > t_high:
            t_low, t_high = t_high, t_low
        enter = max(enter, t_low)
        exit_ = min(exit_, t_high)
        if enter > exit_ + EPSILON:
            return None

    if exit_ < 0.0 or enter > 1.0:
        return None
    return min(1.0, max(0.0, enter))


def velocity(previous: Polygon, current: Polygon) -> Point:
    return (
        current.bounds[0] - previous.bounds[0],
        current.bounds[1] - previous.bounds[1],
    )
