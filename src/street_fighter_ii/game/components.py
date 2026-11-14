"""Reusable actor components (Component + Update patterns).

Fighters are composed from these small pieces instead of one inheritance tower:
position/velocity, health/dizzy, and animation playback.  Each has an ``update``
that advances exactly one simulation tick, so they are safe in a fixed-step loop.
"""

from __future__ import annotations

from dataclasses import dataclass

from street_fighter_ii.core.fixed import SUBPIXEL, clamp, to_units
from street_fighter_ii.game.data import Animation, SpriteFrame
from street_fighter_ii.game.rules import GRAVITY

GRAVITY_UNITS = int(GRAVITY * SUBPIXEL)


@dataclass
class Motion:
    """Sub-pixel position and velocity. ``height`` is distance above ground."""

    x: int
    height: int = 0
    vx: int = 0
    vy: int = 0

    @property
    def airborne(self) -> bool:
        return self.height > 0

    def integrate(self) -> bool:
        """Advance one tick; return True when the fighter touches the ground."""
        self.x += self.vx
        if self.height > 0 or self.vy > 0:
            self.vy -= GRAVITY_UNITS
            self.height += self.vy
            if self.height <= 0:
                self.height = 0
                self.vy = 0
                return True
        return False

    def set_walk(self, speed: float) -> None:
        self.vx = int(speed * SUBPIXEL)

    def stop(self) -> None:
        self.vx = 0

    def clamp_horizontal(self, left: int, right: int) -> None:
        self.x = clamp(self.x, to_units(left), to_units(right))


@dataclass
class Health:
    maximum: int
    current: int
    dizzy: int = 0

    @classmethod
    def full(cls, maximum: int) -> Health:
        return cls(maximum=maximum, current=maximum)

    def restore(self) -> None:
        self.current = self.maximum
        self.dizzy = 0

    def damage(self, amount: int) -> bool:
        """Apply damage; return True when this hit knocks the fighter out."""
        if amount <= 0:
            return self.current <= 0
        self.current = max(0, self.current - amount)
        return self.current == 0

    def heal(self, amount: int) -> None:
        self.current = min(self.maximum, self.current + amount)

    @property
    def ratio(self) -> float:
        return self.current / self.maximum if self.maximum else 0.0


class AnimationPlayer:
    """Plays one animation; attack states may override the elapsed frame."""

    def __init__(self, animation: Animation) -> None:
        self.animation = animation
        self.elapsed = 0

    def play(self, animation: Animation, *, restart: bool = True) -> None:
        if restart or animation is not self.animation:
            self.animation = animation
            self.elapsed = 0

    def tick(self) -> None:
        self.elapsed += 1

    def set_progress(self, fraction: float, animation: Animation | None = None) -> None:
        if animation is not None:
            self.animation = animation
        self.elapsed = int(max(0.0, min(0.999, fraction)) * self.animation.duration)

    @property
    def frame(self) -> SpriteFrame:
        return self.animation.frame_for_elapsed(self.elapsed)

    def finished(self) -> bool:
        return not self.animation.loop and self.elapsed >= self.animation.duration
