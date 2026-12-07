"""Pygame implementation of the engine interface.

This is the only production module that imports ``pygame``.  It owns the
window, the software back buffer, image/font/sound caches, the mixer and the
mapping from SDL key constants to the logical key names used by the game.
"""

from __future__ import annotations

from collections.abc import Sequence

import pygame

from street_fighter_ii.engine.base import Color, Engine, InputEvent, Point, Rect
from street_fighter_ii.engine.keys import (
    KEY_BACKSPACE,
    KEY_DOWN,
    KEY_ENTER,
    KEY_ESCAPE,
    KEY_F1,
    KEY_LEFT,
    KEY_RIGHT,
    KEY_SPACE,
    KEY_TAB,
    KEY_UP,
)

AUDIO_FREQUENCY = 44100
AUDIO_BUFFER = 512
AUDIO_CHANNELS = 16

_KEY_TABLE = {
    pygame.K_a: "a",
    pygame.K_b: "b",
    pygame.K_c: "c",
    pygame.K_d: "d",
    pygame.K_e: "e",
    pygame.K_f: "f",
    pygame.K_g: "g",
    pygame.K_h: "h",
    pygame.K_i: "i",
    pygame.K_j: "j",
    pygame.K_k: "k",
    pygame.K_l: "l",
    pygame.K_m: "m",
    pygame.K_n: "n",
    pygame.K_o: "o",
    pygame.K_p: "p",
    pygame.K_q: "q",
    pygame.K_r: "r",
    pygame.K_s: "s",
    pygame.K_t: "t",
    pygame.K_u: "u",
    pygame.K_v: "v",
    pygame.K_w: "w",
    pygame.K_x: "x",
    pygame.K_y: "y",
    pygame.K_z: "z",
    pygame.K_LEFT: KEY_LEFT,
    pygame.K_RIGHT: KEY_RIGHT,
    pygame.K_UP: KEY_UP,
    pygame.K_DOWN: KEY_DOWN,
    pygame.K_RETURN: KEY_ENTER,
    pygame.K_KP_ENTER: KEY_ENTER,
    pygame.K_ESCAPE: KEY_ESCAPE,
    pygame.K_SPACE: KEY_SPACE,
    pygame.K_BACKSPACE: KEY_BACKSPACE,
    pygame.K_TAB: KEY_TAB,
    pygame.K_F1: KEY_F1,
}


def fit_rect(
    window_w: int, window_h: int, content_w: int, content_h: int
) -> tuple[int, int, int, int]:
    """Letterbox ``content`` inside ``window`` without distorting it.

    Returns ``(x, y, width, height)``. Whole-number scaling is preferred so
    pixels stay square; when the window is smaller than the canvas a fractional
    fit is used, still preserving the aspect ratio.
    """
    if window_w <= 0 or window_h <= 0 or content_w <= 0 or content_h <= 0:
        return (0, 0, 0, 0)
    scale = min(window_w // content_w, window_h // content_h)
    if scale >= 1:
        width, height = content_w * scale, content_h * scale
    else:
        ratio = min(window_w / content_w, window_h / content_h)
        width = max(1, int(content_w * ratio))
        height = max(1, int(content_h * ratio))
    return ((window_w - width) // 2, (window_h - height) // 2, width, height)


class PygameEngine(Engine):
    def __init__(self) -> None:
        self.width = 384
        self.height = 224
        self.scale = 3
        self._clock: pygame.time.Clock | None = None
        self._window: pygame.Surface | None = None
        self._buffer: pygame.Surface | None = None
        self._images: dict[str, pygame.Surface] = {}
        self._flipped: dict[str, pygame.Surface] = {}
        self._scaled: dict[tuple[str, int, int, bool], pygame.Surface] = {}
        self._fonts: dict[int, pygame.font.Font] = {}
        self._bitmap_fonts: dict[str, tuple] = {}
        self._glyph_cache: dict[tuple[str, str, int], pygame.Surface] = {}
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._music_asset: str | None = None
        self._audio = False
        self._opened = False

    # -- lifecycle -----------------------------------------------------------
    def open(self, title: str, width: int, height: int, scale: int = 3) -> None:
        if self._opened:
            raise RuntimeError("engine already open")
        # pre_init only takes effect for the init() below; when the host has no
        # audio device the mixer silently stays uninitialised and every audio
        # call becomes a no-op, so the game still runs.
        pygame.mixer.pre_init(AUDIO_FREQUENCY, -16, 2, AUDIO_BUFFER)
        pygame.init()
        self._audio = pygame.mixer.get_init() is not None
        if self._audio:
            pygame.mixer.set_num_channels(AUDIO_CHANNELS)
        self.width, self.height, self.scale = width, height, max(1, scale)
        self._window = pygame.display.set_mode(
            (width * self.scale, height * self.scale), pygame.RESIZABLE
        )
        pygame.display.set_caption(title)
        self._buffer = pygame.Surface((width, height)).convert()
        self._clock = pygame.time.Clock()
        self._opened = True

    def close(self) -> None:
        if not self._opened:
            return
        if self._audio:
            pygame.mixer.music.stop()
        self._audio = False
        self._sounds.clear()
        self._music_asset = None
        self._images.clear()
        self._flipped.clear()
        self._fonts.clear()
        pygame.quit()
        self._opened = False

    @property
    def window(self) -> pygame.Surface:
        if self._window is None:
            raise RuntimeError("engine is not open")
        return self._window

    def poll_events(self) -> Sequence[InputEvent]:
        events: list[InputEvent] = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                events.append(InputEvent("quit"))
            elif event.type == pygame.KEYDOWN:
                key = _KEY_TABLE.get(event.key)
                if key:
                    events.append(InputEvent("key_down", key))
            elif event.type == pygame.KEYUP:
                key = _KEY_TABLE.get(event.key)
                if key:
                    events.append(InputEvent("key_up", key))
            elif event.type == pygame.WINDOWFOCUSLOST:
                events.append(InputEvent("focus_lost"))
            elif event.type == pygame.WINDOWFOCUSGAINED:
                events.append(InputEvent("focus_gained"))
        return events

    def now(self) -> float:
        return pygame.time.get_ticks() / 1000.0

    def delay(self, seconds: float) -> None:
        if self._clock is None:
            raise RuntimeError("engine is not open")
        self._clock.tick(max(1, round(1.0 / seconds)))

    # -- assets --------------------------------------------------------------
    def load_image(self, asset_id: str, path: str) -> None:
        image = pygame.image.load(path).convert_alpha()
        self._images[asset_id] = image
        self._flipped[asset_id] = pygame.transform.flip(image, True, False)

    def has_image(self, asset_id: str) -> bool:
        return asset_id in self._images

    # -- audio ---------------------------------------------------------------
    def load_sound(self, asset_id: str, path: str) -> None:
        if not self._audio:
            return
        try:
            self._sounds[asset_id] = pygame.mixer.Sound(path)
        except pygame.error, FileNotFoundError:
            # A corrupt or unsupported clip must not take the whole game down.
            pass

    def play_sound(self, asset_id: str, *, volume: float = 1.0) -> None:
        if not self._audio:
            return
        sound = self._sounds.get(asset_id)
        if sound is None:
            return
        sound.set_volume(max(0.0, min(1.0, volume)))
        sound.play()

    def play_sound_pair(self, first: str, second: str, *, volume: float = 1.0) -> None:
        # Announcer phrases are split into separate clips ("you" + "win"), so
        # the second has to follow the first instead of starting with it.
        if not self._audio:
            return
        sounds: list[pygame.mixer.Sound] = []
        for cue in (first, second):
            sound = self._sounds.get(cue)
            if sound is not None:
                sounds.append(sound)
        if not sounds:
            return
        channel = pygame.mixer.find_channel(True)
        if channel is None:  # pragma: no cover - mixer always has channels
            sounds[0].set_volume(max(0.0, min(1.0, volume)))
            sounds[0].play()
            return
        channel.set_volume(max(0.0, min(1.0, volume)))
        channel.play(sounds[0])
        if len(sounds) > 1:
            channel.queue(sounds[1])

    def play_music(
        self,
        asset_id: str,
        path: str,
        *,
        loop: bool = True,
        volume: float = 1.0,
    ) -> None:
        if not self._audio:
            return
        if asset_id == self._music_asset and pygame.mixer.music.get_busy():
            return
        try:
            pygame.mixer.music.stop()
            pygame.mixer.music.load(path)
            pygame.mixer.music.set_volume(max(0.0, min(1.0, volume)))
            pygame.mixer.music.play(-1 if loop else 0)
        except pygame.error:
            self._music_asset = None
            return
        self._music_asset = asset_id

    def stop_music(self) -> None:
        if not self._audio:
            return
        pygame.mixer.music.stop()
        self._music_asset = None

    def set_music_volume(self, volume: float) -> None:
        if not self._audio:
            return
        pygame.mixer.music.set_volume(max(0.0, min(1.0, volume)))

    # -- drawing -------------------------------------------------------------
    def begin_frame(self) -> None:
        if self._buffer is None:
            raise RuntimeError("engine is not open")
        self._buffer.fill((0, 0, 0))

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
        if self._buffer is None:
            raise RuntimeError("engine is not open")
        image = self._images.get(asset_id)
        if image is None:
            raise KeyError(f"unknown image {asset_id!r}")
        if scale_to is None:
            if flip_x:
                # The cached flipped sheet has mirrored pixel positions, so the
                # source rect must be mirrored too or we blit the wrong region.
                surface = self._flipped[asset_id]
                area = pygame.Rect(
                    image.get_width() - (source[0] + source[2]),
                    source[1],
                    source[2],
                    source[3],
                )
            else:
                surface = image
                area = pygame.Rect(source)
        else:
            key = (asset_id, source[2], scale_to[0], flip_x)
            cached = self._scaled.get(key)
            if cached is None or cached.get_height() != scale_to[1]:
                crop = image.subsurface(pygame.Rect(source)).copy()
                if flip_x:
                    crop = pygame.transform.flip(crop, True, False)
                cached = pygame.transform.smoothscale(crop, scale_to)
                self._scaled[key] = cached
            surface = cached
            area = None
        previous_alpha = surface.get_alpha()
        if alpha != 255:
            surface.set_alpha(alpha)
        if area is None:
            self._buffer.blit(surface, destination)
        else:
            self._buffer.blit(surface, destination, area)
        if alpha != 255:
            surface.set_alpha(previous_alpha)

    def draw_rect(self, rect: Rect, color: Color, *, width: int = 0) -> None:
        if self._buffer is None:
            raise RuntimeError("engine is not open")
        pygame.draw.rect(self._buffer, color, pygame.Rect(rect), width)

    def draw_ellipse(self, rect: Rect, color: Color, *, filled: bool = True) -> None:
        if self._buffer is None:
            raise RuntimeError("engine is not open")
        pygame.draw.ellipse(self._buffer, color, pygame.Rect(rect), 0 if filled else 1)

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
        self.load_image(asset_id, path)
        self._bitmap_fonts[asset_id] = (origin, glyph, columns, first_char)

    def _font(self, size: int) -> pygame.font.Font:
        font = self._fonts.get(size)
        if font is None:
            font = pygame.font.Font(None, max(8, size))
            self._fonts[size] = font
        return font

    def _glyph(
        self, asset_id: str, character: str, scale: int
    ) -> pygame.Surface | None:
        """Cached, scaled glyph from a registered bitmap font."""
        key = (asset_id, character, scale)
        cached = self._glyph_cache.get(key)
        if cached is not None:
            return cached
        origin, (gw, gh), columns, first_char = self._bitmap_fonts[asset_id]
        index = ord(character) - first_char
        if index < 0:
            return None
        column, row = index % columns, index // columns
        sheet = self._images[asset_id]
        rect = pygame.Rect(origin[0] + column * gw, origin[1] + row * gh, gw, gh)
        if rect.right > sheet.get_width() or rect.bottom > sheet.get_height():
            return None
        glyph = sheet.subsurface(rect).copy()
        if scale != 1:
            glyph = pygame.transform.scale(glyph, (gw * scale, gh * scale))
        self._glyph_cache[key] = glyph
        return glyph

    def measure_text(self, text: str, *, size: int = 12) -> tuple[int, int]:
        if self._bitmap_fonts:
            asset_id = next(iter(self._bitmap_fonts))
            _origin, (gw, gh), _columns, _first = self._bitmap_fonts[asset_id]
            scale = max(1, size // gh)
            return (len(text) * gw * scale, gh * scale)
        return self._font(size).size(text)

    def draw_text(
        self,
        text: str,
        position: Point,
        *,
        size: int = 12,
        color: Color = (255, 255, 255),
        align: str = "left",
    ) -> None:
        if self._buffer is None:
            raise RuntimeError("engine is not open")
        if self._bitmap_fonts:
            asset_id = next(iter(self._bitmap_fonts))
            _origin, (gw, gh), _columns, _first = self._bitmap_fonts[asset_id]
            scale = max(1, size // gh)
            width = len(text) * gw * scale
            x, y = position
            if align == "center":
                x -= width // 2
            elif align == "right":
                x -= width
            for index, character in enumerate(text):
                glyph = self._glyph(asset_id, character, scale)
                if glyph is not None:
                    self._buffer.blit(glyph, (x + index * gw * scale, y))
            return
        surface = self._font(size).render(text, False, color)
        x, y = position
        if align == "center":
            x -= surface.get_width() // 2
        elif align == "right":
            x -= surface.get_width()
        self._buffer.blit(surface, (x, y))

    def capture_frame(self, path: str) -> None:
        """Save the current back buffer (debug/preview helper)."""
        if self._buffer is None:
            raise RuntimeError("engine is not open")
        pygame.image.save(self._buffer, path)

    def end_frame(self) -> None:
        if self._buffer is None or self._window is None:
            raise RuntimeError("engine is not open")
        window_w, window_h = self._window.get_size()
        x, y, scaled_w, scaled_h = fit_rect(window_w, window_h, self.width, self.height)
        if (scaled_w, scaled_h) != (self.width, self.height):
            scaled = pygame.transform.scale(self._buffer, (scaled_w, scaled_h))
        else:
            scaled = self._buffer
        self._window.fill((0, 0, 0))
        self._window.blit(scaled, (x, y))
        pygame.display.flip()
