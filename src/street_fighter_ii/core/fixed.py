"""Fixed-point helpers used by the simulation.

The simulation never stores pixel floats: gameplay positions are integers in
sub-pixel units so replaying the same inputs on the same build cannot drift.
Pygame only ever receives whole pixels, converted at render time.
"""

from __future__ import annotations

SUBPIXEL_BITS = 8
SUBPIXEL = 1 << SUBPIXEL_BITS
HALF_SUBPIXEL = SUBPIXEL >> 1


def to_units(pixels: float) -> int:
    """Convert a pixel measurement to sub-pixel integer units."""
    return round(pixels * SUBPIXEL)


def floor_pixels(units: int) -> int:
    """Pixel coordinate used for drawing (floor keeps sprites aligned)."""
    return units // SUBPIXEL


def clamp(value: int, low: int, high: int) -> int:
    if value < low:
        return low
    if value > high:
        return high
    return value
