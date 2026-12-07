"""Keyboard layout and controller abstraction.

Controllers only ever produce :class:`InputFrame`; the simulation derives button
edges itself.  That means keyboard, CPU and network play all travel the same
path, and a replay of input frames reproduces a match exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from street_fighter_ii.core.input import Button, InputFrame
from street_fighter_ii.engine.base import InputEvent

PLAYER_KEYS: dict[int, dict[str, Button]] = {
    0: {
        "w": Button.UP,
        "a": Button.LEFT,
        "s": Button.DOWN,
        "d": Button.RIGHT,
        "z": Button.LP,
        "x": Button.MP,
        "c": Button.HP,
        "v": Button.LK,
        "b": Button.MK,
        "n": Button.HK,
        "f": Button.FIREBALL,
    },
    1: {
        "up": Button.UP,
        "left": Button.LEFT,
        "down": Button.DOWN,
        "right": Button.RIGHT,
        "j": Button.LP,
        "k": Button.MP,
        "l": Button.HP,
        "u": Button.LK,
        "i": Button.MK,
        "o": Button.HK,
        "h": Button.FIREBALL,
    },
}

KEY_LABELS = {
    0: ("WASD", "Z X C", "V B N"),
    1: ("Setas", "J K L", "U I O"),
}

#: In a one-player match either keyboard layout can drive the human fighter.
SOLO_KEYS: dict[str, Button] = {
    **PLAYER_KEYS[0],
    **PLAYER_KEYS[1],
}


@dataclass(frozen=True, slots=True)
class FighterView:
    x: int
    height: int
    health: int
    state: str
    facing: int
    move_id: str
    crouching: bool


@dataclass(frozen=True, slots=True)
class Observation:
    """Read-only view handed to the CPU; it cannot mutate the match."""

    own: FighterView
    opponent: FighterView
    distance: int  # pixels between fighters
    tick: int
    phase: str

    @property
    def opponent_is_attacking(self) -> bool:
        return self.opponent.state == "attack"

    @property
    def opponent_airborne(self) -> bool:
        return self.opponent.height > 0

    @property
    def opponent_approaching(self) -> bool:
        return (
            self.opponent.x < self.own.x
            if self.opponent.facing > 0
            else self.opponent.x > self.own.x
        )


class Controller(Protocol):
    def choose_input(self, observation: Observation) -> InputFrame: ...


class KeyboardState:
    """Tracks held keys and latches presses that happened between ticks."""

    def __init__(self) -> None:
        self.held: set[str] = set()
        self._latched: set[str] = set()

    def handle(self, event: InputEvent) -> None:
        if event.kind == "key_down":
            if event.key not in self.held:
                self.held.add(event.key)
                self._latched.add(event.key)
        elif event.kind == "key_up":
            self.held.discard(event.key)

    def clear(self) -> None:
        self.held.clear()
        self._latched.clear()

    def mask_for(self, player: int, *, solo: bool = False) -> int:
        mapping = SOLO_KEYS if solo else PLAYER_KEYS[player]
        mask = 0
        for key, button in mapping.items():
            if key in self.held or key in self._latched:
                mask |= int(button)
        return mask

    def consume_latch(self) -> None:
        self._latched.clear()


class KeyboardController:
    def __init__(
        self, keyboard: KeyboardState, player: int, *, solo: bool = False
    ) -> None:
        self.keyboard = keyboard
        self.player = player
        self.solo = solo

    def choose_input(self, observation: Observation) -> InputFrame:
        return InputFrame(self.keyboard.mask_for(self.player, solo=self.solo))
