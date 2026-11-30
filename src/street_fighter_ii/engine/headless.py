"""Headless engine used by tests, replay tools and CPU-only runs.

It implements the same drawing surface as the real engine but records commands
instead of rasterising them.  A virtual clock makes the game loop deterministic:
``delay`` advances time by exactly the requested amount.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from street_fighter_ii.engine.base import Color, Engine, InputEvent, Point, Rect


@dataclass
class DrawRecord:
    kind: str
    args: tuple[object, ...]


class HeadlessEngine(Engine):
    def __init__(self) -> None:
        self.width = 384
        self.height = 224
        self.scale = 1
        self._time = 0.0
        self._events: list[InputEvent] = []
        self.images: dict[str, str] = {}
        self.bitmap_fonts: dict[str, tuple] = {}
        self.frames = 0
        self.records: list[DrawRecord] = []
        self._current: list[DrawRecord] = []
        self.sounds: dict[str, str] = {}
        self.sound_plays: list[tuple[str, float]] = []
        self.music: str | None = None
        self.music_plays: list[tuple[str, bool]] = []
        self.music_volume = 1.0

    # -- lifecycle -----------------------------------------------------------
    def open(self, title: str, width: int, height: int, scale: int = 3) -> None:
        self.width = width
        self.height = height
        self.scale = scale

    def close(self) -> None:
        self.records.extend(self._current)
        self._current.clear()

    def queue_event(self, event: InputEvent) -> None:
        self._events.append(event)

    def poll_events(self) -> Sequence[InputEvent]:
        events = tuple(self._events)
        self._events.clear()
        return events

    def now(self) -> float:
        return self._time

    def delay(self, seconds: float) -> None:
        self._time += max(0.0, seconds)

    # -- assets --------------------------------------------------------------
    def load_image(self, asset_id: str, path: str) -> None:
        self.images[asset_id] = path

    def has_image(self, asset_id: str) -> bool:
        return asset_id in self.images

    # -- audio ---------------------------------------------------------------
    def load_sound(self, asset_id: str, path: str) -> None:
        self.sounds[asset_id] = path

    def play_sound(self, asset_id: str, *, volume: float = 1.0) -> None:
        self.sound_plays.append((asset_id, volume))

    def play_sound_pair(self, first: str, second: str, *, volume: float = 1.0) -> None:
        self.sound_plays.append((first, volume))
        self.sound_plays.append((second, volume))

    def play_music(
        self,
        asset_id: str,
        path: str,
        *,
        loop: bool = True,
        volume: float = 1.0,
    ) -> None:
        self.music = asset_id
        self.music_plays.append((asset_id, loop))
        self.music_volume = volume

    def stop_music(self) -> None:
        self.music = None

    def set_music_volume(self, volume: float) -> None:
        self.music_volume = volume

    # -- drawing -------------------------------------------------------------
    def begin_frame(self) -> None:
        self._current.clear()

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
        if asset_id not in self.images:
            raise KeyError(f"unknown image {asset_id!r}")
        self._current.append(
            DrawRecord("image", (asset_id, source, destination, flip_x, scale_to))
        )

    def draw_rect(self, rect: Rect, color: Color, *, width: int = 0) -> None:
        self._current.append(DrawRecord("rect", (rect, color, width)))

    def draw_ellipse(self, rect: Rect, color: Color, *, filled: bool = True) -> None:
        self._current.append(DrawRecord("ellipse", (rect, color, filled)))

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
        self.images[asset_id] = path
        self.bitmap_fonts[asset_id] = (origin, glyph, columns, first_char)

    def measure_text(self, text: str, *, size: int = 12) -> tuple[int, int]:
        # Deterministic approximation: good enough for layout in tests.
        return (len(text) * size // 2, size)

    def draw_text(
        self,
        text: str,
        position: Point,
        *,
        size: int = 12,
        color: Color = (255, 255, 255),
        align: str = "left",
    ) -> None:
        self._current.append(DrawRecord("text", (text, position, size, color, align)))

    def end_frame(self) -> None:
        self.frames += 1
        self.records.extend(self._current)
        # Bound memory for long headless runs; keep only the latest frame.
        self.records = self.records[-512:]
        self._current.clear()
