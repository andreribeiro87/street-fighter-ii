"""Fixed-timestep game loop.

Rendering runs as fast as the engine allows; simulation advances in whole
``1 / tick_hz`` steps.  Spiral-of-death protection caps catch-up work: after a
long stall the loop slows down rather than replaying dozens of combat ticks in
one frame, which would silently skip hitstop and collision windows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from street_fighter_ii.engine.base import Engine


@dataclass
class GameLoop:
    engine: Engine
    tick_hz: int
    update: Callable[[], bool]
    render: Callable[[], None]
    max_catch_up_ticks: int = 5

    def __post_init__(self) -> None:
        if self.tick_hz <= 0:
            raise ValueError("tick_hz must be positive")
        self.tick_seconds = 1.0 / self.tick_hz
        self._accumulator = 0.0
        self._last_time = self.engine.now()
        self.ticks_this_frame = 0
        self.frames = 0
        self.stopped = False
        self._pending: list[int] = field(default_factory=list)

    def advance(self, elapsed: float) -> int:
        """Feed elapsed wall time and run the due ticks; return ticks run."""
        if self.stopped:
            return 0
        self._accumulator += max(0.0, elapsed)
        ran = 0
        while self._accumulator >= self.tick_seconds and ran < self.max_catch_up_ticks:
            self._accumulator -= self.tick_seconds
            ran += 1
            if not self.update():
                self.stopped = True
                break
        if ran >= self.max_catch_up_ticks and not self.stopped:
            # Drop the backlog instead of fast-forwarding through gameplay.
            self._accumulator = min(self._accumulator, self.tick_seconds)
        self.ticks_this_frame = ran
        return ran

    def run(self, max_ticks: int | None = None) -> int:
        """Run until ``update`` returns False or ``max_ticks`` is reached."""
        executed = 0
        while not self.stopped and (max_ticks is None or executed < max_ticks):
            now = self.engine.now()
            elapsed = now - self._last_time
            self._last_time = now
            executed += self.advance(elapsed)
            if self.stopped:
                break
            self.render()
            self.frames += 1
            self.engine.delay(self.tick_seconds)
        return executed
