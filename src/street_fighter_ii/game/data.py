"""Asset metadata model and loader.

Sprite rects, anchors and animation timing are extracted offline into
``assets/frames/*.json`` and hand-curated into ``assets/animations.json``.  This
module turns that data into typed, immutable objects at start-up and validates
every reference, so a bad band number fails fast with a clear message instead of
drawing the wrong body part.

The per-frame anchor (bottom-centre of the tight sprite box) is what lets poses
with different cell widths stay planted on the same feet position.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from street_fighter_ii.engine.base import Point, Rect
from street_fighter_ii.game.moves import Move, build_moves
from street_fighter_ii.game.rules import GROUND_Y

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
ASSET_ROOT = Path(os.environ.get("SF2_ASSETS", _PROJECT_ROOT / "assets"))


#: Which way the supplied artwork faces. Every fighter rip is drawn looking
#: left (the punch extends to -x), so a fighter facing left is drawn unflipped
#: and a fighter facing right is mirrored. Keeping this as one constant means
#: the sprite flip and the feet anchor can never disagree.
SOURCE_FACING = -1


@dataclass(frozen=True, slots=True)
class SpriteFrame:
    image: str
    source: Rect
    anchor: Point  # feet anchor relative to ``source`` top-left

    def mirrored(self, facing: int) -> bool:
        """True when this frame must be drawn flipped for ``facing``."""
        return facing != SOURCE_FACING

    def destination(self, feet_x: int, feet_y: int, facing: int) -> Point:
        """Top-left draw position for a fighter facing ``facing`` (1 or -1).

        The feet anchor is measured on the unflipped art, so it mirrors with the
        sprite; otherwise a flipped fighter would drift sideways.
        """
        if self.mirrored(facing):
            anchor_x = self.source[2] - self.anchor[0]
        else:
            anchor_x = self.anchor[0]
        return (feet_x - anchor_x, feet_y - self.anchor[1])


@dataclass(frozen=True, slots=True)
class Animation:
    name: str
    frames: tuple[SpriteFrame, ...]
    ticks: tuple[int, ...]
    loop: bool

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError(f"animation {self.name!r} has no frames")
        if len(self.frames) != len(self.ticks):
            raise ValueError(
                f"animation {self.name!r}: {len(self.frames)} frames but "
                f"{len(self.ticks)} tick durations"
            )

    @property
    def duration(self) -> int:
        return sum(self.ticks)

    def frame_for_elapsed(self, elapsed: int) -> SpriteFrame:
        if self.loop:
            position = elapsed % self.duration
            for frame, ticks in zip(self.frames, self.ticks, strict=True):
                if position < ticks:
                    return frame
                position -= ticks
            return self.frames[-1]
        remaining = min(max(0, elapsed), self.duration - 1)
        for frame, ticks in zip(self.frames, self.ticks, strict=True):
            if remaining < ticks:
                return frame
            remaining -= ticks
        return self.frames[-1]

    def frame_for_progress(self, fraction: float) -> SpriteFrame:
        index = int(max(0.0, min(0.999, fraction)) * len(self.frames))
        return self.frames[index]


@dataclass(frozen=True, slots=True)
class Character:
    key: str
    name: str
    animations: Mapping[str, Animation]
    moves: Mapping[str, Move]
    portrait: SpriteFrame
    sheet_image: str
    hud_colour: tuple[int, int, int]

    def animation(self, name: str) -> Animation:
        try:
            return self.animations[name]
        except KeyError as error:  # pragma: no cover - data validation guard
            raise KeyError(
                f"character {self.key!r} has no animation {name!r}"
            ) from error

    def move(self, move_id: str) -> Move:
        try:
            return self.moves[move_id]
        except KeyError as error:
            raise KeyError(f"character {self.key!r} has no move {move_id!r}") from error


HUD_COLOURS = {
    "ryu": (238, 238, 238),
    "ken": (238, 84, 84),
}


def _read_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def load_characters(root: Path | None = None) -> dict[str, Character]:
    root = root or ASSET_ROOT
    payload = _read_json(root / "animations.json")
    characters: dict[str, Character] = {}
    for key, data in payload["characters"].items():
        image_id = f"sheet.{key}"
        frames_path = root / "frames" / Path(data["frames"]).name
        band_frames = _read_json(frames_path)["bands"]
        materialised = {band["band"]: band["frames"] for band in band_frames}

        animations: dict[str, Animation] = {}
        for name, definition in data["animations"].items():
            frames: list[SpriteFrame] = []
            for piece in definition["bands"]:
                band = piece["band"]
                entries = materialised.get(band)
                if entries is None:
                    raise KeyError(
                        f"{key}.{name}: band {band} missing from {data['frames']}"
                    )
                for frame_index in piece["frames"]:
                    if frame_index >= len(entries):
                        raise IndexError(
                            f"{key}.{name}: band {band} has {len(entries)} frames, "
                            f"asked for {frame_index}"
                        )
                    entry = entries[frame_index]
                    rect = entry["rect"]
                    source = entry["src"]
                    # The JSON anchor is relative to the band cell; rebase it on
                    # the tight source rect actually drawn.
                    anchor = (
                        entry["anchor"][0] - (source[0] - rect[0]),
                        entry["anchor"][1] - (source[1] - rect[1]),
                    )
                    frames.append(
                        SpriteFrame(
                            image=image_id,
                            source=(
                                source[0],
                                source[1],
                                source[2],
                                source[3],
                            ),
                            anchor=anchor,
                        )
                    )
            ticks = tuple(int(value) for value in definition["ticks"])
            animations[name] = Animation(
                name=name,
                frames=tuple(frames),
                ticks=ticks,
                loop=bool(definition["loop"]),
            )

        moves = build_moves(key)
        for move in moves.values():
            if move.animation not in animations:
                raise KeyError(
                    f"{key}: move {move.id!r} references missing animation "
                    f"{move.animation!r}"
                )

        portrait = _portrait(animations, data, key, frames_path)
        characters[key] = Character(
            key=key,
            name=data["name"],
            animations=MappingProxyType(animations),
            moves=MappingProxyType(moves),
            portrait=portrait,
            sheet_image=image_id,
            hud_colour=HUD_COLOURS.get(key, (255, 255, 255)),
        )
    return characters


def _portrait(
    animations: Mapping[str, Animation], data: dict, key: str, frames_path: Path
) -> SpriteFrame:
    """Portraits are standalone band slices, not part of the animation table."""
    portrait = data.get("portrait")
    if portrait is None:
        return next(iter(animations.values())).frames[0]
    payload = _read_json(frames_path)["bands"]
    for band in payload:
        if band["band"] == portrait["band"]:
            entry = band["frames"][portrait["frame"]]
            return SpriteFrame(
                image=f"sheet.{key}",
                source=tuple(entry["src"]),
                anchor=(0, 0),
            )
    raise KeyError(f"{key}: portrait band {portrait['band']} not found")


def feet_to_screen(height_units: int) -> int:
    """Convert a simulation height (sub-pixel, up) to a screen y coordinate."""
    from street_fighter_ii.core.fixed import floor_pixels

    return GROUND_Y - floor_pixels(height_units)
