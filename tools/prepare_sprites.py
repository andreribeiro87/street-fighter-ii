"""Derive transparent fighter sheets from the supplied rips.

The source sheets are RGB with an opaque per-cell background, and the shade
differs between cells (light blue, dark blue, grey-blue).  Blitting them as-is
draws rectangles around every fighter, and naive global colour keying would punch
holes wherever a background shade matches part of the costume.

This tool flood-fills the background only where it is connected to each frame's
border, then writes:

* ``assets/generated/<key>-sprites.png`` – RGBA sheet for the game
* ``assets/frames/<key>.json`` – tight source rects and feet anchors recomputed
  from the transparent result

Usage::

    python tools/prepare_sprites.py
"""

from __future__ import annotations

import json
import os
from collections import Counter, deque
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

ROOT = Path(__file__).resolve().parent.parent
TOLERANCE = 14


def _rgb(colour: pygame.Color) -> tuple[int, int, int]:
    return (colour[0], colour[1], colour[2])


def _close(
    first: tuple[int, int, int], second: tuple[int, int, int], tolerance: int
) -> bool:
    return (
        abs(first[0] - second[0]) <= tolerance
        and abs(first[1] - second[1]) <= tolerance
        and abs(first[2] - second[2]) <= tolerance
    )


def background_colours(crop: pygame.Surface) -> list[tuple[int, int, int]]:
    width, height = crop.get_size()
    border: Counter[tuple[int, int, int]] = Counter()
    for x in range(width):
        border[_rgb(crop.get_at((x, 0)))] += 1
        border[_rgb(crop.get_at((x, height - 1)))] += 1
    for y in range(height):
        border[_rgb(crop.get_at((0, y)))] += 1
        border[_rgb(crop.get_at((width - 1, y)))] += 1
    total = sum(border.values())
    return [colour for colour, count in border.items() if count >= total * 0.08]


def key_cell(
    source: pygame.Surface, rect: pygame.Rect, tolerance: int = TOLERANCE
) -> pygame.Surface:
    """Return the cell as RGBA with its border-connected background removed."""
    crop = source.subsurface(rect).copy().convert_alpha()
    width, height = crop.get_size()
    candidates = background_colours(crop)
    if not candidates:
        return crop

    background = bytearray(width * height)
    queue: deque[tuple[int, int]] = deque()

    def push(x: int, y: int) -> None:
        index = y * width + x
        if background[index]:
            return
        colour = _rgb(crop.get_at((x, y)))
        if not any(_close(colour, candidate, tolerance) for candidate in candidates):
            return
        background[index] = 1
        queue.append((x, y))

    for x in range(width):
        push(x, 0)
        push(x, height - 1)
    for y in range(height):
        push(0, y)
        push(width - 1, y)

    while queue:
        x, y = queue.popleft()
        if x > 0:
            push(x - 1, y)
        if x + 1 < width:
            push(x + 1, y)
        if y > 0:
            push(x, y - 1)
        if y + 1 < height:
            push(x, y + 1)

    for y in range(height):
        for x in range(width):
            if background[y * width + x]:
                crop.set_at((x, y), (0, 0, 0, 0))
    return crop


def tight_rect(crop: pygame.Surface) -> pygame.Rect:
    mask = pygame.mask.from_surface(crop, 8)
    rects = mask.get_bounding_rects()
    if not rects:
        return pygame.Rect(0, 0, 0, 0)
    union = pygame.Rect(rects[0])
    for rect in rects[1:]:
        union.union_ip(rect)
    return union


def process(key: str, animations_payload: dict) -> None:
    character = animations_payload["characters"][key]
    sheet_name = character["sheet"]
    frames_path = ROOT / "assets" / "frames" / Path(character["frames"]).name
    frames_payload = json.loads(frames_path.read_text())
    source = pygame.image.load(
        str(ROOT / "assets" / "sprites" / sheet_name)
    ).convert_alpha()
    output = pygame.Surface(source.get_size(), pygame.SRCALPHA)
    output.fill((0, 0, 0, 0))

    processed: dict[
        tuple[int, int, int, int], tuple[tuple[int, int, int, int], tuple[int, int]]
    ] = {}
    for band in frames_payload["bands"]:
        for frame in band["frames"]:
            rect = pygame.Rect(*frame["rect"])
            rect_key = (rect.x, rect.y, rect.width, rect.height)
            if rect_key in processed:
                continue
            cleaned = key_cell(source, rect)
            output.blit(cleaned, rect.topleft)
            tight = tight_rect(cleaned)
            if tight.width <= 0 or tight.height <= 0:
                continue
            processed[rect_key] = (
                (rect.x + tight.x, rect.y + tight.y, tight.width, tight.height),
                (tight.centerx, tight.bottom),
            )

    generated = ROOT / "assets" / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    target = generated / f"{key}-sprites.png"
    pygame.image.save(output, str(target))

    for band in frames_payload["bands"]:
        for frame in band["frames"]:
            entry = processed.get(tuple(frame["rect"]))
            if entry is None:
                frame["src"] = list(frame["rect"])
                frame["anchor"] = [frame["rect"][2] // 2, frame["rect"][3]]
            else:
                frame["src"], frame["anchor"] = [list(entry[0]), list(entry[1])]
    frames_path.write_text(json.dumps(frames_payload, indent=1))
    print(f"{key}: {target} ({target.stat().st_size // 1024} KiB)")


def main() -> None:
    pygame.init()
    pygame.display.set_mode((1, 1))
    payload = json.loads((ROOT / "assets" / "animations.json").read_text())
    for key in payload["characters"]:
        process(key, payload)


if __name__ == "__main__":
    main()
