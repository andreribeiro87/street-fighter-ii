"""Eight-way motion recognition for command specials.

The recogniser keeps a bounded, facing-relative direction history and matches
patterns backwards from the newest sample.  It only reports a candidate; the
fighter still decides whether the move is legal in its current state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from street_fighter_ii.core.input import KICK_BITS, PUNCH_BITS, relative_numpad


@dataclass
class MotionBuffer:
    window: int = 16
    _directions: list[int] = field(default_factory=list)

    def push(self, relative_direction: int) -> None:
        if not self._directions or self._directions[-1] != relative_direction:
            self._directions.append(relative_direction)
            del self._directions[: max(0, len(self._directions) - self.window)]

    def clear(self) -> None:
        self._directions.clear()

    @property
    def directions(self) -> tuple[int, ...]:
        return tuple(self._directions)

    def matches(self, pattern: tuple[int, ...], max_gap: int = 14) -> bool:
        """True when ``pattern`` appears in order within the recent history.

        Duplicate samples are collapsed by :meth:`push`, so holding an
        intermediate diagonal for extra ticks does not break recognition.
        """
        if not pattern or not self._directions:
            return False
        if self._directions[-1] != pattern[-1]:
            return False
        index = len(self._directions) - 2
        previous_index = len(self._directions) - 1
        for expected in reversed(pattern[:-1]):
            found = False
            while index >= 0 and previous_index - index <= max_gap:
                if self._directions[index] == expected:
                    found = True
                    previous_index = index
                    index -= 1
                    break
                index -= 1
            if not found:
                return False
        return True


#: Facing-relative inputs.  6 is forward, 2 down, 3 down-forward.
PATTERNS: dict[str, tuple[int, ...]] = {
    "hadouken": (2, 3, 6),
    "shoryuken": (6, 2, 3),
    "tatsumaki": (2, 1, 4),
}

#: Checked in this order: a dragon punch also ends "down-forward + punch", so
#: it must win over the fireball when both patterns overlap.
PRECEDENCE = ("shoryuken", "tatsumaki", "hadouken")


def detect_special(
    directions: list[int],
    facing_right: bool,
    window: int = 16,
    *,
    pressed: int = 0,
) -> str | None:
    """Return the highest-priority special for this motion and button press.

    The fireball branches on the button family: punches throw the hadouken,
    kicks the tiny mini fireball.  Passing no ``pressed`` bits keeps the plain
    motion result, which is what the motion tests and replays use.
    """
    if not directions:
        return None
    buffer = MotionBuffer(window=window)
    for value in directions:
        buffer.push(relative_numpad(value, facing_right))
    for name in PRECEDENCE:
        if buffer.matches(PATTERNS[name]):
            if (
                name == "hadouken"
                and pressed & int(KICK_BITS)
                and not pressed & int(PUNCH_BITS)
            ):
                return "mini_hadouken"
            return name
    return None
