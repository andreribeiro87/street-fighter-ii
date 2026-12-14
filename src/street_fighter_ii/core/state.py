"""Finite state machine primitives shared by scenes, matches and fighters.

Each handler owns behaviour for one state; transitions are data-driven through
guards so no gameplay rule hides inside an ``if`` chain.  Enter/exit hooks are
where per-state timers are reset, so retrying a state cannot inherit a stale
counter from a previous attempt.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Generic, Protocol, TypeVar

OwnerT = TypeVar("OwnerT", contravariant=True)


class State(Protocol[OwnerT]):
    name: str

    def enter(self, owner: OwnerT, /) -> None: ...

    def update(self, owner: OwnerT, /) -> str | None: ...

    def exit(self, owner: OwnerT, /) -> None: ...


class StateMachine(Generic[OwnerT]):
    """Explicit transition table; unknown states fail loudly."""

    def __init__(
        self,
        states: Iterable[State[OwnerT]],
        initial: str,
        transitions: dict[str, frozenset[str]] | None = None,
    ) -> None:
        self._states = {state.name: state for state in states}
        if initial not in self._states:
            raise ValueError(f"initial state {initial!r} is not registered")
        self._transitions = transitions
        self.current_name = initial
        self.previous_name: str | None = None
        self._entered = False

    # -- queries -------------------------------------------------------------
    @property
    def current(self) -> State[OwnerT]:
        return self._states[self.current_name]

    @property
    def elapsed_owner(self) -> None:  # pragma: no cover - documentation only
        return None

    def allows(self, target: str) -> bool:
        if target not in self._states:
            return False
        if self._transitions is None:
            return True
        return target in self._transitions.get(self.current_name, frozenset())

    # -- lifecycle -----------------------------------------------------------
    def start(self, owner: OwnerT) -> None:
        if not self._entered:
            self._entered = True
            self.current.enter(owner)

    def transition(self, owner: OwnerT, target: str) -> None:
        if target == self.current_name:
            return
        if not self.allows(target):
            raise ValueError(f"illegal transition {self.current_name!r} -> {target!r}")
        self.current.exit(owner)
        self.previous_name = self.current_name
        self.current_name = target
        self.current.enter(owner)

    def update(self, owner: OwnerT) -> None:
        if not self._entered:
            self.start(owner)
        target = self.current.update(owner)
        if target is not None:
            self.transition(owner, target)

    def force(self, owner: OwnerT, target: str) -> None:
        """Immediate transition used by round resets (enters target fresh)."""
        self.current.exit(owner)
        self.previous_name = self.current_name
        self.current_name = target
        self.current.enter(owner)
        self._entered = True

    def is_in(self, *names: str) -> bool:
        return self.current_name in names
