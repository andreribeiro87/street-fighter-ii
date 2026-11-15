"""Command pattern for player intents.

Controller input is interpreted once into a small command object, then executed
against the fighter.  This keeps "what the player asked for" separate from "how
the fighter state machine performs it", gives the AI and the network the exact
same path, and makes a short queued input buffer trivial to implement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # pragma: no cover - typing only
    from street_fighter_ii.game.fighter import Fighter


class Command(Protocol):
    priority: int

    def execute(self, fighter: Fighter) -> bool:
        """Apply the intent; return False when the fighter refused it."""
        ...


@dataclass(frozen=True)
class MoveCommand:
    """Walk in a facing-relative direction for one tick."""

    direction: int  # -1 back, 0 neutral, +1 forward
    crouching: bool = False
    priority: int = 10

    def execute(self, fighter: Fighter) -> bool:
        return fighter.command_move(self.direction, self.crouching)


@dataclass(frozen=True)
class JumpCommand:
    direction: int  # -1 back, 0 straight up, +1 forward
    priority: int = 20

    def execute(self, fighter: Fighter) -> bool:
        return fighter.command_jump(self.direction)


@dataclass(frozen=True)
class AttackCommand:
    move_id: str
    priority: int = 30

    def execute(self, fighter: Fighter) -> bool:
        return fighter.command_attack(self.move_id)


@dataclass(frozen=True)
class ThrowCommand:
    move_id: str
    priority: int = 40

    def execute(self, fighter: Fighter) -> bool:
        return fighter.command_throw(self.move_id)


@dataclass(frozen=True)
class CommandBuffer:
    """Bounded FIFO of pending intents.

    Only one command is executed per tick; older buffered intents expire so a
    burst of queued attacks cannot fire seconds later.
    """

    capacity: int = 2
    _queue: list[Command] = field(default_factory=list)

    def push(self, *commands: Command) -> None:
        for command in commands:
            self._queue.append(command)
        del self._queue[: max(0, len(self._queue) - self.capacity)]

    def pop(self) -> Command | None:
        if not self._queue:
            return None
        return self._queue.pop(0)

    def clear(self) -> None:
        self._queue.clear()

    def __len__(self) -> int:
        return len(self._queue)
