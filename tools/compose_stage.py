"""Compose the playable stage backdrop from the supplied layer rip.

The stage sheets are layer collections, not screenshots: a sky/sea backdrop, a
dock floor strip and props.  This tool stacks the two bands into the game's
384x224 logical canvas and writes a derived PNG under ``assets/generated/``.
Original assets are never modified.

Usage::

    python tools/compose_stage.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

WIDTH = 384
HEIGHT = 224
FLOOR_TOP = 140

SOURCE = Path("assets/sprites/18-kens-stage-sfii.png")
OUTPUT = Path("assets/generated/ken-stage.png")


def main() -> None:
    pygame.init()
    pygame.display.set_mode((1, 1))
    sheet = pygame.image.load(str(SOURCE))
    canvas = pygame.Surface((WIDTH, HEIGHT))

    backdrop = sheet.subsurface(pygame.Rect(56, 224, 724, 160))
    canvas.blit(pygame.transform.smoothscale(backdrop, (WIDTH, FLOOR_TOP)), (0, 0))

    floor = sheet.subsurface(pygame.Rect(0, 400, 912, 60))
    canvas.blit(
        pygame.transform.smoothscale(floor, (WIDTH, HEIGHT - FLOOR_TOP)),
        (0, FLOOR_TOP),
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(canvas, str(OUTPUT))
    print(OUTPUT, canvas.get_size())


if __name__ == "__main__":
    main()
