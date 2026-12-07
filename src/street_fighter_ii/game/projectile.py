"""Hadouken-style projectiles.

Projectiles are simulated entities with their own lifetime and a single convex
collider.  They exist in the match, not in the fighter, so the host can snapshot
and replicate them as plain data.
"""

from __future__ import annotations

from dataclasses import dataclass

from street_fighter_ii.collision.hull import Polygon
from street_fighter_ii.core.fixed import SUBPIXEL, to_units
from street_fighter_ii.game.moves import ProjectileSpec
from street_fighter_ii.game.rules import GROUND_Y


@dataclass
class Projectile:
    owner: int
    direction: int
    spec: ProjectileSpec
    x: int  # sub-pixel world x
    height: int = to_units(72)
    life: int = 90
    alive: bool = True
    previous_x: int = 0
    move_id: str = "hadouken"

    @classmethod
    def spawn(
        cls,
        owner: int,
        direction: int,
        x_pixels: float,
        spec: ProjectileSpec,
        *,
        move_id: str = "hadouken",
    ) -> Projectile:
        x = to_units(x_pixels)
        return cls(
            owner=owner,
            direction=direction,
            spec=spec,
            x=x,
            life=spec.lifetime,
            previous_x=x,
            move_id=move_id,
        )

    def update(self) -> None:
        if not self.alive:
            return
        self.previous_x = self.x
        self.x += self.spec.speed * SUBPIXEL * self.direction
        self.life -= 1
        if self.life <= 0:
            self.alive = False

    def polygon(self) -> Polygon:
        centre_x = self.x / SUBPIXEL
        centre_y = GROUND_Y - self.height / SUBPIXEL
        half_w, half_h = self.spec.half_width, self.spec.half_height
        return Polygon.from_points(
            [
                (centre_x - half_w, centre_y - half_h),
                (centre_x + half_w, centre_y - half_h),
                (centre_x + half_w, centre_y + half_h),
                (centre_x - half_w, centre_y + half_h),
            ]
        )

    def previous_polygon(self) -> Polygon:
        centre_x = self.previous_x / SUBPIXEL
        centre_y = GROUND_Y - self.height / SUBPIXEL
        half_w, half_h = self.spec.half_width, self.spec.half_height
        return Polygon.from_points(
            [
                (centre_x - half_w, centre_y - half_h),
                (centre_x + half_w, centre_y - half_h),
                (centre_x + half_w, centre_y + half_h),
                (centre_x - half_w, centre_y + half_h),
            ]
        )
