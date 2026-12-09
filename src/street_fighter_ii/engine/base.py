"""Engine abstraction.

The simulation and the renderer speak only this interface.  ``PygameEngine`` is
the single production module allowed to import ``pygame``; a headless engine
implements the same surface for tests and the CPU-only smoke checks.  Swapping
engines therefore means writing another subclass, not touching gameplay code.

Data crossing the boundary is plain: asset ids (``str``), rectangles and points
as int tuples, and normalised :class:`InputEvent` values.  Native surfaces,
rects and event objects never leave an engine implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Color = tuple[int, int, int]
Rect = tuple[int, int, int, int]  # x, y, width, height
Point = tuple[int, int]


@dataclass(frozen=True, slots=True)
class InputEvent:
    """Normalised device event.

    ``kind`` is one of ``quit``, ``key_down``, ``key_up``, ``focus_lost``,
    ``focus_gained``.  ``key`` uses the logical key names from
    :mod:`street_fighter_ii.engine.keys`.
    """

    kind: str
    key: str = ""


class Engine(ABC):
    """Minimal window/input/drawing interface used by the presentation layer."""

    width: int
    height: int

    #: ``False`` means :class:`GameLoop` drives the while-loop and calls
    #: ``now``/``delay``.  Retained-mode backends whose platform layer owns the
    #: event loop (Bevy/winit) set this to ``True`` and implement ``run_host``.
    hosts_loop = False

    # -- lifecycle -----------------------------------------------------------
    @abstractmethod
    def open(self, title: str, width: int, height: int, scale: int = 3) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def poll_events(self) -> Sequence[InputEvent]: ...

    @abstractmethod
    def now(self) -> float:
        """Monotonic seconds; the game loop is driven entirely by this."""

    @abstractmethod
    def delay(self, seconds: float) -> None: ...

    # -- assets --------------------------------------------------------------
    @abstractmethod
    def load_image(self, asset_id: str, path: str) -> None: ...

    def has_image(self, asset_id: str) -> bool:
        return True

    # -- audio ---------------------------------------------------------------
    def load_sound(self, asset_id: str, path: str) -> None:
        """Preload a short effect.  Engines without audio ignore this."""

    def play_sound(self, asset_id: str, *, volume: float = 1.0) -> None:
        """Play a preloaded effect once (no-op when the id is unknown)."""

    def play_sound_pair(self, first: str, second: str, *, volume: float = 1.0) -> None:
        """Play two preloaded effects back to back (e.g. "you" then "win")."""

    def play_music(
        self,
        asset_id: str,
        path: str,
        *,
        loop: bool = True,
        volume: float = 1.0,
    ) -> None:
        """Stream a background track, replacing whatever was playing."""

    def stop_music(self) -> None:
        """Stop the current background track."""

    def set_music_volume(self, volume: float) -> None:
        """Set the volume of the current track without restarting it."""

    # -- frame drawing -------------------------------------------------------
    @abstractmethod
    def begin_frame(self) -> None: ...

    @abstractmethod
    def draw_image(
        self,
        asset_id: str,
        source: Rect,
        destination: Point,
        *,
        flip_x: bool = False,
        alpha: int = 255,
        scale_to: tuple[int, int] | None = None,
    ) -> None:
        """Draw ``source`` from an image; ``scale_to`` upscales the crop."""

    @abstractmethod
    def draw_rect(self, rect: Rect, color: Color, *, width: int = 0) -> None:
        """``width == 0`` fills; positive width draws an outline."""

    @abstractmethod
    def draw_ellipse(
        self, rect: Rect, color: Color, *, filled: bool = True
    ) -> None: ...

    @abstractmethod
    def load_bitmap_font(
        self,
        asset_id: str,
        path: str,
        *,
        origin: tuple[int, int] = (0, 0),
        glyph: tuple[int, int] = (8, 8),
        columns: int = 16,
        first_char: int = 32,
    ) -> None:
        """Register a fixed-grid bitmap font (8x8 glyphs, ASCII from space)."""

    @abstractmethod
    def measure_text(self, text: str, *, size: int = 12) -> tuple[int, int]:
        """Pixel size of ``text`` at ``size``; used to size panels and labels."""

    @abstractmethod
    def draw_text(
        self,
        text: str,
        position: Point,
        *,
        size: int = 12,
        color: Color = (255, 255, 255),
        align: str = "left",
    ) -> None: ...

    @abstractmethod
    def end_frame(self) -> None: ...

    # -- hosted loop ---------------------------------------------------------
    def run_host(self, frame: Callable[[float], bool]) -> None:
        """Run the backend's own loop, calling ``frame(delta_seconds)`` each tick.

        Only needed when ``hosts_loop`` is ``True``; ``frame`` returns ``False``
        to request shutdown.  The default raises, since the shared
        :class:`GameLoop` handles every loop-paced engine.
        """
        raise NotImplementedError("this engine is driven by GameLoop")
