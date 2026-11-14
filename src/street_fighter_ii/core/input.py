"""Engine-independent controller state and input interpretation.

Controllers (keyboard, CPU, network) only ever produce :class:`InputFrame`
values.  The simulation derives edges from consecutive frames, so a delayed or
replayed network frame cannot smuggle in an extra button press.
"""

from __future__ import annotations

from enum import IntFlag

import msgspec

# Numpad directions, matching arcade notation used by fighting-game guides.
NEUTRAL = 5


class Button(IntFlag):
    """Action buttons plus directions packed into one mask."""

    LEFT = 1 << 0
    RIGHT = 1 << 1
    UP = 1 << 2
    DOWN = 1 << 3
    LP = 1 << 4
    MP = 1 << 5
    HP = 1 << 6
    LK = 1 << 7
    MK = 1 << 8
    HK = 1 << 9


DIRECTION_BITS = Button.LEFT | Button.RIGHT | Button.UP | Button.DOWN
PUNCH_BITS = Button.LP | Button.MP | Button.HP
KICK_BITS = Button.LK | Button.MK | Button.HK
ATTACK_BITS = PUNCH_BITS | KICK_BITS
ALL_BITS = 0x3FF

#: Strength used when several attack buttons are pressed on the same tick.
STRENGTH_ORDER = (
    Button.LP,
    Button.MP,
    Button.HP,
    Button.LK,
    Button.MK,
    Button.HK,
)


class InputFrame(msgspec.Struct, frozen=True):
    """One tick of controller state. Plain data, safe to encode for the wire."""

    mask: int = 0

    def held(self, buttons: Button) -> bool:
        return bool(self.mask & buttons)

    def pressed(self, previous: "InputFrame", buttons: Button) -> bool:
        return bool(self.mask & buttons) and not bool(previous.mask & buttons)

    def released(self, previous: "InputFrame", buttons: Button) -> bool:
        return bool(previous.mask & buttons) and not bool(self.mask & buttons)

    def with_bits(self, buttons: Button) -> "InputFrame":
        return InputFrame(self.mask | int(buttons))

    def without_bits(self, buttons: Button) -> "InputFrame":
        return InputFrame(self.mask & ~int(buttons))


NEUTRAL_FRAME = InputFrame(0)


def sanitize_mask(mask: int) -> int:
    """Drop unknown bits and neutralise impossible combinations."""
    mask &= ALL_BITS
    if mask & Button.LEFT and mask & Button.RIGHT:
        mask &= ~(Button.LEFT | Button.RIGHT)
    if mask & Button.UP and mask & Button.DOWN:
        mask &= ~(Button.UP | Button.DOWN)
    return mask


def numpad(mask: int) -> int:
    """Absolute 1..9 direction from a mask; diagonals include both bits."""
    horizontal = 0
    vertical = 0
    if mask & Button.RIGHT:
        horizontal = 1
    elif mask & Button.LEFT:
        horizontal = -1
    if mask & Button.UP:
        vertical = 1
    elif mask & Button.DOWN:
        vertical = -1
    return 5 + horizontal + 3 * vertical


_MIRROR = {1: 3, 2: 2, 3: 1, 4: 6, 5: 5, 6: 4, 7: 9, 8: 8, 9: 7}


def relative_numpad(absolute: int, facing_right: bool) -> int:
    """Numpad direction where 6 is always "towards the opponent"."""
    if absolute == NEUTRAL:
        return NEUTRAL
    return absolute if facing_right else _MIRROR[absolute]


def strongest_button(mask: int) -> Button | None:
    for button in STRENGTH_ORDER:
        if mask & button:
            return button
    return None


def diagonal_forward_high(absolute: int, facing_right: bool) -> bool:
    return absolute in (9, 3) if facing_right else absolute in (7, 1)
