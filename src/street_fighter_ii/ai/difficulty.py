"""Difficulty levels for the learned AI, applied at inference (no retraining).

Easy/medium/hard all use the same golden checkpoint; only how its decisions
are turned into inputs changes:

* ``delay`` -- extra ticks between decisions (reaction time).  Hard uses the
  trained ACTION_REPEAT cadence; easy decides far less often.
* ``temperature`` -- sampling temperature on the policy logits.  Higher means
  flatter action distribution (more mistakes, still coherent play).
* ``pause`` -- probability of replacing a decision with neutral (a human
  hesitation).  Easy pauses often; hard never.

Medium is slightly handicapped vs the raw checkpoint; hard is the checkpoint
as trained.  The scripted CPU keeps its own reaction/cadence table but shares
the same English names.
"""

from __future__ import annotations

from dataclasses import dataclass

from street_fighter_ii.ai.actions import ACTION_REPEAT


@dataclass(frozen=True, slots=True)
class Difficulty:
    name: str
    delay: int  # extra ticks added to ACTION_REPEAT between decisions
    temperature: float  # logit temperature (1.0 = as trained)
    pause: float  # probability a decision becomes neutral

    @property
    def repeat(self) -> int:
        return ACTION_REPEAT + self.delay


LEVELS: dict[str, Difficulty] = {
    # Measured on the golden checkpoint: easy must be beatable by mashing/
    # bursts/mini-spam (it loses those probes) without collapsing entirely.
    "easy": Difficulty("easy", delay=10, temperature=1.7, pause=0.25),
    "medium": Difficulty("medium", delay=4, temperature=1.4, pause=0.10),
    "hard": Difficulty("hard", delay=0, temperature=1.0, pause=0.0),
}

DEFAULT = "medium"


def get(name: str | None) -> Difficulty:
    """Level by name; unknown/None falls back to medium (never crashes a match)."""
    if name in LEVELS:
        return LEVELS[name]
    return LEVELS[DEFAULT]


def names() -> tuple[str, ...]:
    return ("easy", "medium", "hard")


def cycle(name: str, step: int) -> str:
    order = names()
    current = name if name in order else DEFAULT
    return order[(order.index(current) + step) % len(order)]
