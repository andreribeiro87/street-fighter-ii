"""Author sprite-sheet inspection helper (grid-aware).

The rip sheets come with horizontal rules between animation bands and a thin
border, so connected-component merging over-merges whole rows.  This tool:

1. builds cheap row/column content profiles (via ``smoothscale`` sampling);
2. splits the sheet at full-width horizontal rules;
3. splits each band into frames at empty columns;
4. writes per-band contact sheets (readable crops, not one 10k-pixel image).

Usage::

    python tools/inspect_sheet.py assets/sprites/08-ryu.png build/sheets \
        --bands 0 12 --cell-width 220
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

SAMPLE = 8


def _rgb(colour: pygame.Color) -> tuple[int, int, int]:
    return (colour[0], colour[1], colour[2])


def _differs(
    color: tuple[int, int, int], background: tuple[int, int, int], threshold: int
) -> bool:
    return (
        abs(color[0] - background[0]) > threshold
        or abs(color[1] - background[1]) > threshold
        or abs(color[2] - background[2]) > threshold
    )


def _row_profiles(
    surface: pygame.Surface, background: tuple[int, int, int], threshold: int
) -> tuple[list[bool], list[bool]]:
    height = surface.get_height()
    sampled = pygame.transform.smoothscale(surface, (SAMPLE, height))
    anything = []
    everything = []
    for y in range(height):
        values = [
            _differs(_rgb(sampled.get_at((x, y))), background, threshold)
            for x in range(SAMPLE)
        ]
        anything.append(any(values))
        everything.append(all(values))
    return anything, everything


def _column_profile(
    surface: pygame.Surface, background: tuple[int, int, int], threshold: int
) -> list[bool]:
    width = surface.get_width()
    sampled = pygame.transform.smoothscale(surface, (width, SAMPLE))
    return [
        any(
            _differs(_rgb(sampled.get_at((x, y))), background, threshold)
            for y in range(SAMPLE)
        )
        for x in range(width)
    ]


def bands_of(anything: list[bool], everything: list[bool]) -> list[tuple[int, int]]:
    """Split into (start, end) bands, treating full rows as separators."""
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for y, has_content in enumerate(anything):
        separator = everything[y] and has_content
        if separator:
            # A bare rule row is a generic separator; a filled row is content.
            if start is not None:
                bands.append((start, y))
                start = None
            continue
        if has_content and start is None:
            start = y
        elif not has_content and start is not None:
            bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, len(anything)))
    return [(a, b) for a, b in bands if b - a >= 4]


def frames_of(
    sheet: pygame.Surface,
    band: tuple[int, int],
    background: tuple[int, int, int],
    threshold: int,
    gap: int = 1,
    min_width: int = 8,
) -> list[pygame.Rect]:
    start, end = band
    crop = sheet.subsurface(pygame.Rect(0, start, sheet.get_width(), end - start))
    profile = _column_profile(crop, background, threshold)
    runs: list[list[int]] = []
    active: int | None = None
    for x, has_content in enumerate(profile):
        if has_content and active is None:
            active = x
        elif not has_content and active is not None:
            runs.append([active, x])
            active = None
    if active is not None:
        runs.append([active, len(profile)])

    # Merge runs separated by a couple of pixels (limb gap inside one frame).
    merged: list[list[int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= gap:
            merged[-1][1] = run[1]
        else:
            merged.append(list(run))
    frames = []
    for left, right in merged:
        if right - left < min_width:
            continue
        # Tighten vertically inside the band.
        frames.append(pygame.Rect(left, start, right - left, end - start))
    return frames


def write_band_sheet(
    sheet: pygame.Surface,
    bands: list[tuple[int, int]],
    output: Path,
    scale: float,
    cell_width: int = 260,
    max_columns: int = 5,
) -> None:
    font = pygame.font.Font(None, 18)
    cells: list[tuple[int, pygame.Surface, list[pygame.Rect]]] = []
    for index, band in enumerate(bands):
        height = band[1] - band[0]
        crop = sheet.subsurface(
            pygame.Rect(0, band[0], sheet.get_width(), height)
        ).copy()
        crop = pygame.transform.scale(
            crop, (max(1, int(crop.get_width() * scale)), max(1, int(height * scale)))
        )
        cells.append((index, crop, []))

    if not cells:
        return
    cell_height = max(cell[1].get_height() for cell in cells) + 22
    rows = (len(cells) + max_columns - 1) // max_columns
    width = max_columns * cell_width
    height = rows * cell_height
    canvas = pygame.Surface((width, height))
    canvas.fill((25, 25, 25))
    for position, (index, crop, _) in enumerate(cells):
        column = position % max_columns
        row = position // max_columns
        x = column * cell_width
        y = row * cell_height
        label = font.render(f"band {index}", False, (255, 255, 0))
        canvas.blit(label, (x + 2, y))
        canvas.blit(crop, (x + 2, y + 18))
    pygame.image.save(canvas, str(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=int, default=18)
    parser.add_argument("--band-gap", type=int, default=1)
    parser.add_argument("--bands", nargs="*", type=int, default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--cell-width", type=int, default=260)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    pygame.init()
    pygame.display.set_mode((1, 1))
    sheet = pygame.image.load(str(args.sheet))
    background = _rgb(sheet.get_at((0, 0)))
    anything, everything = _row_profiles(sheet, background, args.threshold)
    bands = bands_of(anything, everything)

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.sheet.stem

    payload = {"sheet": str(args.sheet), "background": list(background), "bands": []}
    for index, band in enumerate(bands):
        frames = frames_of(sheet, band, background, args.threshold, gap=args.band_gap)
        payload["bands"].append(
            {
                "band": index,
                "y": band[0],
                "height": band[1] - band[0],
                "frames": [list(frame) for frame in frames],
            }
        )

    (output_dir / f"{stem}-bands.json").write_text(json.dumps(payload, indent=1))

    selected = (
        [bands[index] for index in args.bands if 0 <= index < len(bands)]
        if args.bands
        else bands
    )
    sheet_name = (
        f"{stem}-bands{args.suffix}-{args.bands[0] if args.bands else 'all'}.png"
    )
    write_band_sheet(
        sheet, selected, output_dir / sheet_name, args.scale, cell_width=args.cell_width
    )
    print(
        f"{stem}: {len(bands)} bands, {sum(1 for b in payload['bands'] for _ in b['frames'])} frames"
    )
    for index, band in enumerate(bands[:40]):
        count = len(payload["bands"][index]["frames"])
        print(
            f"  band {index:>3}: y={band[0]:>5} h={band[1] - band[0]:>4} frames={count}"
        )


if __name__ == "__main__":
    main()


def write_strips(
    sheet: pygame.Surface,
    bands: list[tuple[int, int]],
    output: Path,
    scale: float = 0.6,
    max_width: int = 1500,
    per_image: int = 14,
) -> list[Path]:
    """Render readable band strips (frames side by side) in labelled chunks."""
    font = pygame.font.Font(None, 20)
    content = [
        (index, band) for index, band in enumerate(bands) if band[1] - band[0] >= 40
    ]
    paths: list[Path] = []
    for chunk_start in range(0, len(content), per_image):
        chunk = content[chunk_start : chunk_start + per_image]
        heights = []
        crops = []
        for index, (start, end) in chunk:
            strip = sheet.subsurface(
                pygame.Rect(0, start, sheet.get_width(), end - start)
            ).copy()
            scaled = pygame.transform.scale(
                strip,
                (
                    max(1, int(strip.get_width() * scale)),
                    max(1, int(strip.get_height() * scale)),
                ),
            )
            crops.append((index, scaled))
            heights.append(scaled.get_height() + 16)
        canvas = pygame.Surface((max_width, sum(heights)))
        canvas.fill((20, 20, 20))
        y = 0
        for index, crop in crops:
            label = font.render(
                f"band {index}  ({crop.get_width()}px)", False, (255, 255, 0)
            )
            canvas.blit(label, (2, y))
            canvas.blit(crop, (2, y + 14))
            y += crop.get_height() + 16
        path = output / f"strips-{chunk_start // per_image:02d}.png"
        pygame.image.save(canvas, str(path))
        paths.append(path)
    return paths
