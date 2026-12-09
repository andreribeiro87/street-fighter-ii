"""Bevy (pybevy) implementation of the engine interface.

This is the retained-mode counterpart to :mod:`pygame_engine`.  Bevy owns the
platform event loop through winit, so the shared ``GameLoop`` while-loop is not
used here: the game hands :meth:`BevyEngine.run_host` a per-frame callback and
Bevy's ``Update`` schedule drives it.  Immediate-mode draw calls are bridged to
retained ``Sprite`` entities -- each frame despawns the previous frame's draw
entities and respawns from the recorded calls -- which keeps the two backends
visually equivalent without maintaining a persistent scene graph.

Data crossing the boundary stays plain tuples/ids exactly as with the pygame
backend; Bevy handles, entities and components never leave this module.

Audio intentionally inherits the interface's no-op defaults.  Bevy's built-in
decoder covers wav/ogg while this project's streamed music is mp3, and an
unsupported container panics the playback thread.  The wav announcer/voice
cues can be wired later through ``AudioPlayer``/``AudioSource`` (loaded with
``AssetServer.load_audio``) without touching gameplay code.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from pybevy.app import App, AppExit, DefaultPlugins, Startup, Update
from pybevy.assets import Assets, Handle
from pybevy.camera import (
    Camera2d,
    ClearColor,
    OrthographicProjection,
    Projection,
    ScalingMode,
)
from pybevy.color import Color
from pybevy.ecs import Commands, MessageReader, MessageWriter, Res, ResMut
from pybevy.image import Image, ImageSampler
from pybevy.input import ButtonInput, KeyCode
from pybevy.math import Rect, Vec2
from pybevy.prelude import Time
from pybevy.render import Extent3d
from pybevy.sprite import Sprite
from pybevy.transform import Transform
from pybevy.window import Window, WindowFocused, WindowPlugin, WindowResolution

from street_fighter_ii.engine.base import Engine, InputEvent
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

#: Active engine driving the Bevy app.  Bevy systems are module-level functions
#: (the supported registration shape) and reach the engine through this global;
#: only one Bevy window/engine runs per process.
_ACTIVE: BevyEngine | None = None

_KEY_MAP: dict[object, str] = {}
for _letter in "abcdefghijklmnopqrstuvwxyz":
    _code = getattr(KeyCode, f"Key{_letter.upper()}", None)
    if _code is not None:
        _KEY_MAP[_code] = _letter
_KEY_MAP.update(
    {
        KeyCode.ArrowLeft: KEY_LEFT,
        KeyCode.ArrowRight: KEY_RIGHT,
        KeyCode.ArrowUp: KEY_UP,
        KeyCode.ArrowDown: KEY_DOWN,
        KeyCode.Enter: KEY_ENTER,
        KeyCode.NumpadEnter: KEY_ENTER,
        KeyCode.Escape: KEY_ESCAPE,
        KeyCode.Space: KEY_SPACE,
        KeyCode.Backspace: KEY_BACKSPACE,
        KeyCode.Tab: KEY_TAB,
        KeyCode.F1: KEY_F1,
    }
)

#: Drawable z values are spawn order; keep them well inside the camera frustum.
_CAMERA_Z = 4000.0
_CAMERA_FAR = 8000.0


def _startup(commands: Commands, images: ResMut[Assets[Image]]) -> None:
    """Spawn the 2D camera and decode queued image assets once."""
    engine = _ACTIVE
    if engine is None:
        return
    ortho = OrthographicProjection(
        scaling_mode=ScalingMode.AutoMin(
            min_width=float(engine.width), min_height=float(engine.height)
        ),
        near=0.0,
        far=_CAMERA_FAR,
    )
    transform = Transform.from_xyz(engine.width / 2, -engine.height / 2, _CAMERA_Z)
    # In Bevy 0.19 the projection is the spawnable `Projection` component enum;
    # OrthographicProjection itself is plain data and cannot be spawned directly.
    commands.spawn(Camera2d(), Projection.Orthographic(ortho), transform)
    engine.upload_assets(images)


def _update(
    commands: Commands,
    time: Res[Time],
    keys: Res[ButtonInput[KeyCode]],
    focus: MessageReader[WindowFocused],
    exits: MessageWriter[AppExit],
) -> None:
    """Per-frame Bevy system: pump input, run one game frame, handle quit."""
    engine = _ACTIVE
    if engine is None or engine._app is None:
        return
    engine._commands = commands
    try:
        engine.collect_input(keys)
        # Focus loss pauses a fight, matching the pygame backend.  A network
        # match ignores it (FightScene keys off its role, not this event).
        for message in focus:
            engine._events.append(
                InputEvent("focus_gained" if message.focused else "focus_lost")
            )
        keep_running = True
        if engine._frame is not None:
            keep_running = engine._frame(time.delta_secs())
        if not keep_running:
            exits.write(AppExit.Success())
    finally:
        engine._commands = None


class BevyEngine(Engine):
    """Bevy/winit backed engine; see :class:`Engine` for the interface."""

    #: Bevy owns the platform loop, so App hands over a frame callback instead
    #: of driving the shared while-loop.
    hosts_loop = True

    def __init__(self) -> None:
        self.width = 384
        self.height = 224
        self.scale = 3
        self._app: App | None = None
        self._commands: Commands | None = None
        self._frame: Callable[[float], bool] | None = None
        self._events: list[InputEvent] = []
        self._images: dict[str, Handle[Image]] = {}
        self._image_size: dict[str, tuple[int, int]] = {}
        self._pending: dict[str, bytes] = {}
        self._fonts: dict[str, tuple] = {}
        self._pool: list = []
        self._order = 0
        self._white: Handle[Image] | None = None
        self._circle: Handle[Image] | None = None
        self._opened = False

    # -- lifecycle -----------------------------------------------------------
    def open(self, title: str, width: int, height: int, scale: int = 3) -> None:
        global _ACTIVE
        if self._opened:
            raise RuntimeError("engine already open")
        self.width, self.height, self.scale = width, height, max(1, scale)
        app = App()
        app.add_plugins(
            DefaultPlugins().set(
                WindowPlugin(
                    primary_window=Window(
                        title=title,
                        resolution=WindowResolution(
                            width * self.scale, height * self.scale
                        ),
                        resizable=True,
                    )
                )
            )
        )
        app.insert_resource(ClearColor(Color.srgb(0.0, 0.0, 0.0)))
        app.add_systems(Startup, _startup)
        app.add_systems(Update, _update)
        self._app = app
        _ACTIVE = self
        self._opened = True

    def close(self) -> None:
        global _ACTIVE
        self._opened = False
        self._commands = None
        self._frame = None
        app = self._app
        self._app = None
        if _ACTIVE is self:
            _ACTIVE = None
        if app is not None:
            try:
                app.cleanup()
            except RuntimeError:  # pragma: no cover - teardown best effort
                pass

    def run_host(self, frame: Callable[[float], bool]) -> None:
        """Hand the main thread to Bevy; ``frame(delta_seconds)`` runs each tick."""
        if self._app is None:
            raise RuntimeError("engine is not open")
        self._frame = frame
        # pybevy gates App.run() behind an entrypoint marker; the @entrypoint
        # decorator sets this same flag on the App.  The MCP/hot-reload plugin
        # auto-injection that the decorator also performs only applies under
        # `pybevy mcp`/`pybevy watch`, a different launch flow than --engine.
        self._app._mark_entrypoint()
        self._app.run()

    def poll_events(self) -> Sequence[InputEvent]:
        pending = self._events
        self._events = []
        return pending

    def now(self) -> float:
        # The hosted loop uses Bevy's Time delta; this only satisfies the
        # interface/GameLoop initial timestamp outside a Bevy frame.
        return time.monotonic()

    def delay(self, seconds: float) -> None:
        # winit paces frames itself; the hosted loop never calls this.
        return None

    # -- assets --------------------------------------------------------------
    def load_image(self, asset_id: str, path: str) -> None:
        # Read and queue now (mirrors pygame's eager file load); the GPU upload
        # happens in the Bevy Startup system where Assets<Image> is available.
        with open(path, "rb") as handle:
            self._pending[asset_id] = handle.read()

    def has_image(self, asset_id: str) -> bool:
        return asset_id in self._images or asset_id in self._pending

    def upload_assets(self, images: ResMut[Assets[Image]]) -> None:
        """Decode queued files, build procedural textures, store handles."""
        for asset_id, data in self._pending.items():
            image = Image.from_buffer(data)
            # Nearest filtering keeps 16x16 pixel-art sprites crisp; the
            # default linear sampler blurs them when scaled up.
            image.sampler = ImageSampler.nearest()
            self._image_size[asset_id] = (int(image.width()), int(image.height()))
            self._images[asset_id] = images.add(image)
        self._pending.clear()

        white = Image(
            size=Extent3d(width=1, height=1, depth_or_array_layers=1),
            data=(255, 255, 255, 255),
        )
        self._white = images.add(white)
        self._circle = images.add(self._circle_image())

    @staticmethod
    def _circle_image(size: int = 32) -> Image:
        """Hard-edged white filled circle used as a tintable ellipse sprite."""
        radius = (size - 1) / 2.0
        centre = (size - 1) / 2.0
        buffer = bytearray(size * size * 4)
        for y in range(size):
            for x in range(size):
                dx, dy = x - centre, y - centre
                if dx * dx + dy * dy <= radius * radius:
                    index = (y * size + x) * 4
                    buffer[index : index + 4] = bytes((255, 255, 255, 255))
        return Image(
            size=Extent3d(width=size, height=size, depth_or_array_layers=1),
            data=bytes(buffer),
        )

    # -- input ---------------------------------------------------------------
    def collect_input(self, keys: Res[ButtonInput[KeyCode]]) -> None:
        for code in keys.get_just_pressed():
            name = _KEY_MAP.get(code)
            if name:
                self._events.append(InputEvent("key_down", name))
        for code in keys.get_just_released():
            name = _KEY_MAP.get(code)
            if name:
                self._events.append(InputEvent("key_up", name))

    # -- frame drawing -------------------------------------------------------
    def begin_frame(self) -> None:
        if self._commands is None:
            return
        # Retained bridge: drop every entity spawned for the previous frame and
        # respawn from this frame's immediate-mode calls.  Despawns and spawns
        # share one deferred command queue flushed before Bevy renders.
        for entity in self._pool:
            self._commands.despawn(entity)
        self._pool.clear()
        self._order = 0

    def _spawn(self, sprite: Sprite, world_x: float, world_y: float) -> None:
        if self._commands is None:
            return
        transform = Transform.from_xyz(world_x, world_y, float(self._order))
        entity_commands = self._commands.spawn(sprite, transform)
        self._pool.append(entity_commands.id())
        self._order += 1

    @staticmethod
    def _tint(color: tuple[int, int, int], alpha: int = 255) -> Color:
        r, g, b = color
        return Color.srgba(
            r / 255.0, g / 255.0, b / 255.0, max(0.0, min(1.0, alpha / 255.0))
        )

    def draw_image(
        self,
        asset_id: str,
        source: tuple[int, int, int, int],
        destination: tuple[int, int],
        *,
        flip_x: bool = False,
        alpha: int = 255,
        scale_to: tuple[int, int] | None = None,
    ) -> None:
        if self._commands is None:
            return
        handle = self._images.get(asset_id)
        if handle is None:
            raise KeyError(f"unknown image {asset_id!r}")
        sx, sy, sw, sh = source
        draw_w, draw_h = scale_to if scale_to is not None else (sw, sh)
        sheet_w, sheet_h = self._image_size.get(asset_id, (sx + sw, sy + sh))
        right = min(sx + sw, sheet_w)
        bottom = min(sy + sh, sheet_h)
        if right <= sx or bottom <= sy:
            return
        sprite = Sprite(
            image=handle,
            rect=Rect(float(sx), float(sy), float(right), float(bottom)),
            flip_x=flip_x,
            custom_size=Vec2(float(draw_w), float(draw_h)),
            color=self._tint((255, 255, 255), alpha),
        )
        dx, dy = destination
        # Logical canvas is top-left origin, y-down; Bevy 2D is centred, y-up.
        self._spawn(sprite, dx + draw_w / 2, -(dy + draw_h / 2))

    def draw_rect(
        self,
        rect: tuple[int, int, int, int],
        color: tuple[int, int, int],
        *,
        width: int = 0,
    ) -> None:
        if self._commands is None or self._white is None:
            return
        x, y, w, h = rect
        tint = self._tint(color)
        if width <= 0:
            sprite = Sprite(
                image=self._white, color=tint, custom_size=Vec2(float(w), float(h))
            )
            self._spawn(sprite, x + w / 2, -(y + h / 2))
            return
        thickness = width
        bars = (
            (x, y, w, thickness),
            (x, y + h - thickness, w, thickness),
            (x, y + thickness, thickness, max(0, h - 2 * thickness)),
            (x + w - thickness, y + thickness, thickness, max(0, h - 2 * thickness)),
        )
        for bx, by, bw, bh in bars:
            if bw <= 0 or bh <= 0:
                continue
            sprite = Sprite(
                image=self._white,
                color=tint,
                custom_size=Vec2(float(bw), float(bh)),
            )
            self._spawn(sprite, bx + bw / 2, -(by + bh / 2))

    def draw_ellipse(
        self,
        rect: tuple[int, int, int, int],
        color: tuple[int, int, int],
        *,
        filled: bool = True,
    ) -> None:
        if self._commands is None or self._circle is None:
            return
        x, y, w, h = rect
        sprite = Sprite(
            image=self._circle,
            color=self._tint(color),
            custom_size=Vec2(float(w), float(h)),
        )
        self._spawn(sprite, x + w / 2, -(y + h / 2))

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
        self._fonts[asset_id] = (origin, glyph, columns, first_char)

    def measure_text(self, text: str, *, size: int = 12) -> tuple[int, int]:
        if self._fonts:
            _origin, (gw, gh), _columns, _first = next(iter(self._fonts.values()))
            scale = max(1, size // gh)
            return (len(text) * gw * scale, gh * scale)
        return (len(text) * size // 2, size)

    def draw_text(
        self,
        text: str,
        position: tuple[int, int],
        *,
        size: int = 12,
        color: tuple[int, int, int] = (255, 255, 255),
        align: str = "left",
    ) -> None:
        if self._commands is None or not self._fonts:
            # The arcade bitmap font is always bundled; without it the Bevy
            # backend has no TrueType rasteriser, so text is simply skipped.
            return
        asset_id = next(iter(self._fonts))
        origin, (gw, gh), columns, first_char = self._fonts[asset_id]
        handle = self._images.get(asset_id)
        if handle is None:
            return
        sheet_w, sheet_h = self._image_size.get(asset_id, (0, 0))
        scale = max(1, size // gh)
        step = gw * scale
        text_width = len(text) * step
        x, y = position
        if align == "center":
            x -= text_width // 2
        elif align == "right":
            x -= text_width
        tint = self._tint(color)
        ox, oy = origin
        for index_in_text, character in enumerate(text):
            glyph_index = ord(character) - first_char
            if glyph_index < 0:
                continue
            column = glyph_index % columns
            row = glyph_index // columns
            sx = ox + column * gw
            sy = oy + row * gh
            if sx + gw > sheet_w or sy + gh > sheet_h:
                continue
            sprite = Sprite(
                image=handle,
                rect=Rect(float(sx), float(sy), float(sx + gw), float(sy + gh)),
                custom_size=Vec2(float(gw * scale), float(gh * scale)),
                color=tint,
            )
            gx = x + index_in_text * step
            self._spawn(sprite, gx + gw * scale / 2, -(y + gh * scale / 2))

    def end_frame(self) -> None:
        # Entities spawned this frame stay in the pool and are despawned at the
        # next begin_frame; Bevy renders them after the deferred queue flushes.
        return None
