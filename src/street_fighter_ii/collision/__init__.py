"""Collision pipeline package: hull, SAT, GJK, CCD and broad phase."""

from street_fighter_ii.collision.broadphase import Candidate, sweep_and_prune
from street_fighter_ii.collision.ccd import time_of_impact
from street_fighter_ii.collision.geometry import (
    AABB,
    Point,
    aabb_overlap,
    aabb_swept,
    point_in_convex,
    polygon_distance_reference,
)
from street_fighter_ii.collision.gjk import DistanceResult, gjk_distance
from street_fighter_ii.collision.hull import Polygon, convex_hull
from street_fighter_ii.collision.sat import Contact, overlap
from street_fighter_ii.collision.world import (
    ATTACK,
    HURT,
    PROJECTILE,
    PUSH,
    Collider,
    CollisionResult,
    CollisionWorld,
)

__all__ = [
    "AABB",
    "ATTACK",
    "Candidate",
    "Collider",
    "CollisionResult",
    "CollisionWorld",
    "Contact",
    "DistanceResult",
    "HURT",
    "PROJECTILE",
    "PUSH",
    "Point",
    "Polygon",
    "aabb_overlap",
    "aabb_swept",
    "convex_hull",
    "gjk_distance",
    "overlap",
    "point_in_convex",
    "polygon_distance_reference",
    "sweep_and_prune",
    "time_of_impact",
]
