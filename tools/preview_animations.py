"""Render the authored animation table for visual verification.

Loads ``assets/animations.json`` and the generated frame metadata, then writes
one labelled sheet per character showing every animation's selected frames.  It
is the quickest way to confirm a hand-curated band mapping still points at the
intended poses.

Usage::

    python tools/preview_animations.py assets/animations.json build/preview
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame


def draw_text(surface: pygame.Surface, text: str, position: tuple[int, int]) -> None:
    font = pygame.font.Font(None, 18)
    surface.blit(font.render(text, False, (255, 255, 0)), position)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("animations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scale", type=float, default=0.6)
    args = parser.parse_args()

    pygame.init()
    pygame.display.set_mode((1, 1))
    payload = json.loads(args.animations.read_text())
    args.output.mkdir(parents=True, exist_ok=True)

    for key, character in payload["characters"].items():
        sheet = pygame.image.load(f"assets/generated/{key}-sprites.png")
        frames = {
            band["band"]: band["frames"]
            for band in json.loads(Path(character["frames"]).read_text())["bands"]
        }
        rows: list[tuple[str, list[pygame.Surface]]] = []
        for name, animation in character["animations"].items():
            thumbnails = []
            for piece in animation["bands"]:
                for frame_index in piece["frames"]:
                    entry = frames[piece["band"]][frame_index]
                    source = entry["src"]
                    crop = sheet.subsurface(pygame.Rect(*source)).copy()
                    scaled = (
                        crop
                        if args.scale == 1.0
                        else pygame.transform.scale(
                            crop,
                            (
                                max(1, int(crop.get_width() * args.scale)),
                                max(1, int(crop.get_height() * args.scale)),
                            ),
                        )
                    )
                    thumbnails.append(scaled)
            rows.append((name, thumbnails))

        width = 1100
        height = (
            sum(max(t.get_height() for t in thumbs) + 20 for _, thumbs in rows) + 10
        )
        canvas = pygame.Surface((width, height))
        canvas.fill((24, 24, 32))
        y = 4
        for name, thumbnails in rows:
            draw_text(canvas, name, (4, y))
            x = 130
            row_height = 0
            for thumbnail in thumbnails:
                canvas.blit(thumbnail, (x, y + 14))
                x += thumbnail.get_width() + 6
                row_height = max(row_height, thumbnail.get_height())
            y += row_height + 20
        output = args.output / f"animations-{key}.png"
        pygame.image.save(canvas, str(output))
        print(output)


if __name__ == "__main__":
    main()
