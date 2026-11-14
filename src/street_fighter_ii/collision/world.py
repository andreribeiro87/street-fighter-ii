"""Collision world for combat.

Colliders are authored convex regions with a role: ``hurt`` (receives hits),
``attack`` (deals them) and ``push`` (keeps bodies apart).  Combat is therefore
a set of role-filtered queries, not rigid-body physics.

All pairs survive the broad phase as swept-AABB candidates, are filtered by
role, then resolved with SAT (overlap/contact) and swept SAT (time of impact).
"""

from __future__ import annotations

from dataclasses import dataclass

from street_fighter_ii.collision.broadphase import sweep_and_prune
from street_fighter_ii.collision.ccd import time_of_impact
from street_fighter_ii.collision.geometry import aabb_swept
from street_fighter_ii.collision.hull import Polygon
from street_fighter_ii.collision.sat import Contact, overlap

HURT = "hurt"
ATTACK = "attack"
PUSH = "push"
PROJECTILE = "projectile"

#: Which role combinations are worth resolving.
PAIR_RULES: frozenset[frozenset[str]] = frozenset(
    {
        frozenset((ATTACK, HURT)),
        frozenset((PROJECTILE, HURT)),
        frozenset((ATTACK, PROJECTILE)),
        frozenset((PROJECTILE, PROJECTILE)),
        frozenset((PUSH, PUSH)),
    }
)


def pair_allowed(first: str, second: str) -> bool:
    return frozenset((first, second)) in PAIR_RULES


@dataclass(slots=True)
class Collider:
    owner: int
    kind: str
    shape: Polygon
    previous: Polygon | None = None
    tag: str = ""

    @property
    def swept_bounds(self) -> tuple[float, float, float, float]:
        if self.previous is None:
            return self.shape.bounds
        return aabb_swept(self.previous.bounds, self.shape.bounds)

    @property
    def translation(self) -> tuple[float, float]:
        if self.previous is None:
            return (0.0, 0.0)
        return (
            self.shape.center[0] - self.previous.center[0],
            self.shape.center[1] - self.previous.center[1],
        )


@dataclass(slots=True)
class CollisionResult:
    first: Collider
    second: Collider
    toi: float | None
    contact: Contact | None

    @property
    def hit(self) -> bool:
        return self.toi is not None or self.contact is not None


class CollisionWorld:
    def __init__(self) -> None:
        self._colliders: list[Collider] = []

    def __len__(self) -> int:
        return len(self._colliders)

    def clear(self) -> None:
        self._colliders.clear()

    def add(self, collider: Collider) -> None:
        self._colliders.append(collider)

    @property
    def colliders(self) -> tuple[Collider, ...]:
        return tuple(self._colliders)

    def collide(self) -> list[CollisionResult]:
        colliders = self._colliders
        if len(colliders) < 2:
            return []
        boxes = [(index, item.swept_bounds) for index, item in enumerate(colliders)]
        results: list[CollisionResult] = []
        for candidate in sweep_and_prune(boxes):
            first = colliders[candidate.first]
            second = colliders[candidate.second]
            if not pair_allowed(first.kind, second.kind):
                continue
            toi: float | None = None
            if first.previous is not None or second.previous is not None:
                # A static collider still participates: its translation is zero.
                toi = time_of_impact(
                    first.previous or first.shape,
                    first.translation,
                    second.previous or second.shape,
                    second.translation,
                )
            contact = overlap(first.shape, second.shape)
            if contact is None and toi is not None:
                # Crossed and separated inside the tick: report using the
                # interpolated pose so callers still get a normal.
                offset_first = _at(first, toi)
                offset_second = _at(second, toi)
                contact = overlap(offset_first, offset_second)
            if toi is None and contact is None:
                continue
            results.append(CollisionResult(first, second, toi, contact))
        return results


def _at(collider: Collider, toi: float) -> Polygon:
    if collider.previous is None:
        return collider.shape
    delta_x = collider.translation[0] * toi
    delta_y = collider.translation[1] * toi
    return collider.previous.translated(delta_x, delta_y)
