"""Service locator for application-wide engines and resources.

Exactly one :class:`Services` instance exists for the running application.  It
holds the abstraction layer (engine, asset catalogue, event bus) so scenes can
reach them without threading six constructor arguments through every object.
Simulation code deliberately does *not* read from the global: :class:`Match`
and the CPU receive their dependencies explicitly, which keeps the core pure
and testable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from street_fighter_ii.engine.base import Engine


class Services:
    """Application-owned service container (Singleton)."""

    _instance: "Services | None" = None

    def __init__(self) -> None:
        self._engine: Engine | None = None
        self._assets: Any = None
        self._config: Any = None

    # -- singleton lifecycle -------------------------------------------------
    @classmethod
    def instance(cls) -> "Services":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Drop the singleton; only tests and shutdown should call this."""
        if cls._instance is not None:
            cls._instance.clear()
        cls._instance = None

    # -- registered services -------------------------------------------------
    def provide_engine(self, engine: "Engine") -> None:
        self._engine = engine

    @property
    def engine(self) -> "Engine":
        if self._engine is None:
            raise LookupError("no engine registered in Services")
        return self._engine

    def provide_assets(self, assets: Any) -> None:
        self._assets = assets

    @property
    def assets(self) -> Any:
        if self._assets is None:
            raise LookupError("no asset catalogue registered in Services")
        return self._assets

    def provide_config(self, config: Any) -> None:
        self._config = config

    @property
    def config(self) -> Any:
        return self._config

    def clear(self) -> None:
        self._engine = None
        self._assets = None
        self._config = None
