"""Cut the downloaded Street Fighter II OST into its individual tracks.

The source is one continuous rip whose chapter list is known only from the
YouTube description, so the timings live here as data.  Applying them blind
shaves a fraction of a second off the tail of each track, because the published
``mm:ss`` values truncate; where the audio actually contains a silence gap the
cut is therefore moved to that gap's midpoint, while seamless transitions (the
character themes run into each other) are cut exactly at the listed time.

Output: ``assets/sounds/background/NN-<slug>.mp3`` (stream copy, no re-encode).

Usage::

    python tools/cut_soundtrack.py
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = (
    ROOT
    / "assets"
    / "sounds"
    / "background"
    / "Street Fighter II 2 Complete Soundtrack OST.mp3"
)
OUT = SOURCE.parent

# (start, title) exactly as published for the rip.
CHAPTERS = [
    ("00:00", "Capcom Sound"),
    ("00:02", "The World Warrior"),
    ("00:31", "Player Select"),
    ("01:16", "Start Battle"),
    ("01:20", "Ryu"),
    ("03:07", "E. Honda"),
    ("05:12", "Blanka"),
    ("07:12", "Guile"),
    ("09:34", "Ken"),
    ("11:47", "Chun Li"),
    ("13:40", "Zangief"),
    ("15:27", "Dhalsim"),
    ("16:57", "End Battle"),
    ("17:02", "Continue..."),
    ("17:34", "Game Over!"),
    ("17:36", "Ranking"),
    ("17:38", "Here Comes A New Challanger!"),
    ("17:40", "Bonus Stage"),
    ("18:13", "Balrog"),
    ("20:03", "Vega"),
    ("21:53", "Sagat"),
    ("24:48", "M. Bison"),
    ("27:05", "Ryu's Ending"),
    ("28:05", "E. Honda's Ending"),
    ("29:01", "Blanka's Ending"),
    ("30:08", "Guile's Ending"),
    ("31:03", "Ken's Ending (1)"),
    ("32:04", "Ken's Ending (2)"),
    ("32:49", "Chun Li's Ending (1)"),
    ("34:21", "Chun Li's Ending (2)"),
    ("35:06", "Zangief's Ending"),
    ("35:41", "Dhalsim's Ending"),
    ("36:14", "Credits"),
]

SNAP_TOLERANCE = 2.0  # seconds; how far a listed time may be from a real gap


def _seconds(stamp: str) -> float:
    minutes, seconds = stamp.split(":")
    return int(minutes) * 60 + int(seconds)


def _slug(title: str) -> str:
    letters = re.sub(r"[^a-z0-9]+", "-", re.sub(r"['’]", "", title.lower()))
    return re.sub(r"-+", "-", letters).strip("-")


def _duration(path: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout.strip())


def _silence_gaps(path: Path) -> list[tuple[float, float]]:
    """Silence intervals, from ffmpeg's silencedetect filter."""
    out = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "silencedetect=noise=-40dB:d=0.30",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    starts = [float(m) for m in re.findall(r"silence_start: ([\d.]+)", out.stderr)]
    ends = [float(m) for m in re.findall(r"silence_end: ([\d.]+)", out.stderr)]
    return list(zip(starts, ends))


def _snap(boundary: float, gaps: list[tuple[float, float]]) -> float:
    best: tuple[float, float] | None = None
    for start, end in gaps:
        midpoint = (start + end) / 2
        distance = abs(midpoint - boundary)
        if distance <= SNAP_TOLERANCE and (best is None or distance < best[0]):
            best = (distance, midpoint)
    return boundary if best is None else best[1]


def main() -> None:
    total = _duration(SOURCE)
    gaps = _silence_gaps(SOURCE)
    starts = [_seconds(stamp) for stamp, _ in CHAPTERS]
    # Internal boundaries: the listed start of every track after the first.
    cuts = [0.0] + [_snap(start, gaps) for start in starts[1:]] + [total]

    for index, ((_, title), start) in enumerate(zip(CHAPTERS, cuts), start=1):
        end = cuts[index]
        target = OUT / f"{index:02d}-{_slug(title)}.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start:.3f}",
                "-i",
                str(SOURCE),
                "-t",
                f"{end - start:.3f}",
                "-c",
                "copy",
                "-metadata",
                f"track={index}/{len(CHAPTERS)}",
                "-metadata",
                f"title={title}",
                "-metadata",
                "album=Street Fighter II",
                str(target),
            ],
            check=True,
        )
        shifted = start - starts[index - 1]
        print(
            f"{index:02d}/{len(CHAPTERS)} {target.name:38s} "
            f"{start:7.2f}–{end:7.2f} ({end - start:6.2f}s, cut {shifted:+5.2f}s)"
        )

    print(f"\n{len(CHAPTERS)} tracks from {total:.2f}s of audio")


if __name__ == "__main__":
    main()
