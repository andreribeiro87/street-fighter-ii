"""Observer pattern for simulation events.

The simulation publishes factual events ("hit landed", "round over") after it
has resolved a tick. Observers render, play effects or update counters; they
never feed back into combat decisions, which keeps gameplay deterministic.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import msgspec


class MatchEvent(msgspec.Struct, frozen=True):
    kind: str
    tick: int = 0
    actor: int = -1
    target: int = -1
    value: int = 0
    data: dict[str, Any] = msgspec.field(default_factory=dict)


Listener = Callable[[MatchEvent], None]


class EventBus:
    """Minimal typed publish/subscribe hub.

    ``subscribe(None, fn)`` receives every event.  Both the bus and the list it
    hands out are safe to mutate from inside a listener: publication iterates a
    snapshot copy.
    """

    def __init__(self) -> None:
        self._listeners: dict[str | None, list[Listener]] = defaultdict(list)
        self._history: list[MatchEvent] = []
        self._history_limit = 256

    def subscribe(self, kind: str | None, listener: Listener) -> Callable[[], None]:
        self._listeners[kind].append(listener)

        def unsubscribe() -> None:
            listeners = self._listeners.get(kind)
            if listeners and listener in listeners:
                listeners.remove(listener)

        return unsubscribe

    def publish(self, event: MatchEvent) -> None:
        self._history.append(event)
        if len(self._history) > self._history_limit:
            del self._history[: len(self._history) - self._history_limit]
        for listener in tuple(self._listeners.get(None, ())):
            listener(event)
        for listener in tuple(self._listeners.get(event.kind, ())):
            listener(event)

    def publish_all(self, events: Iterable[MatchEvent]) -> None:
        for event in events:
            self.publish(event)

    @property
    def history(self) -> list[MatchEvent]:
        return list(self._history)

    def clear(self) -> None:
        self._history.clear()
