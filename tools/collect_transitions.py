"""Generate world-model training data from the real simulation.

Each worker plays whole matches with the scripted CPU (and a share of random
legal inputs, so rare states stay reachable) and records
``(frame stack, action pair, next frame stack)`` triples.

Why whole matches and not sampled ticks
---------------------------------------
Adjacent ticks are near-duplicates, so a random tick split would leak the answer
into the test set.  Shards are split by *match seed* instead: a held-out shard
contains matches the model has never seen.

Why a random-action share
-------------------------
CPU-vs-CPU play covers 266 distinct coarse state cells per 1,000 ticks, random
play 218, and the two together reach states neither reaches alone.  A 70/30 mix
keeps the data mostly realistic without starving the tail.

Usage::

    python tools/collect_transitions.py --matches 400 --out data/world-model
    python tools/collect_transitions.py --matches 40 --out data/smoke --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from street_fighter_ii.ai.actions import N_ACTIONS, to_action
from street_fighter_ii.ai.observation import OBS_DIM, STACK, encode, stack
from street_fighter_ii.controllers.cpu import CpuController
from street_fighter_ii.core.input import InputFrame, sanitize_mask
from street_fighter_ii.game.app import observe
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match, Phase

#: Legal input masks, precomputed once per worker.
LEGAL_MASKS: tuple[int, ...] = tuple(
    mask for mask in range(1 << 10) if sanitize_mask(mask) == mask
)

#: Fraction of ticks driven by random legal inputs instead of the CPU.
RANDOM_SHARE = 0.3

#: Hard cap on a single match, so a stalled round cannot hang a worker.
MAX_TICKS = 60 * 60 * 4


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover
        return "unknown"


def play_match(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Play one match and return its transitions.

    Returns ``(frames, actions, next_frames)`` where ``frames`` and
    ``next_frames`` are ``(N, STACK, OBS_DIM)`` float16 and ``actions`` is
    ``(N, 2)`` int8.
    """
    characters = load_characters()
    match = Match(characters["ryu"], characters["ken"])
    first = CpuController("dificil", seed=seed)
    second = CpuController("dificil", seed=seed + 100_000)
    rng = random.Random(seed)

    history: list[list[float]] = [encode(match)]
    frames: list[list[float]] = []
    actions: list[tuple[int, int]] = []
    next_frames: list[list[float]] = []

    for _ in range(MAX_TICKS):
        if match.phase is Phase.MATCH_OVER:
            break
        if rng.random() < RANDOM_SHARE:
            first_frame = InputFrame(rng.choice(LEGAL_MASKS))
            second_frame = InputFrame(rng.choice(LEGAL_MASKS))
        else:
            first_frame = first.choose_input(observe(match, 0))
            second_frame = second.choose_input(observe(match, 1))

        match.step(first_frame, second_frame)
        current = encode(match)

        frames.append(stack(history))
        actions.append((to_action(first_frame.mask), to_action(second_frame.mask)))
        next_frames.append(stack(history + [current]))

        history.append(current)
        if len(history) > STACK:
            del history[0]

    return (
        np.asarray(frames, dtype=np.float16).reshape(-1, STACK, OBS_DIM),
        np.asarray(actions, dtype=np.int8).reshape(-1, 2),
        np.asarray(next_frames, dtype=np.float16).reshape(-1, STACK, OBS_DIM),
    )


def _worker(seed: int) -> tuple[int, int]:
    """Play one match and write it to its own shard.  Returns (seed, ticks)."""
    frames, actions, next_frames = play_match(seed)
    path = Path(_SHARD_DIR) / f"match-{seed:05d}.npz"
    np.savez_compressed(path, frames=frames, actions=actions, next_frames=next_frames)
    return seed, len(actions)


_SHARD_DIR = ""


def _init(shard_dir: str) -> None:
    global _SHARD_DIR
    _SHARD_DIR = shard_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=400)
    parser.add_argument("--out", default="data/world-model")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=0, help="first match seed")
    parser.add_argument("--force", action="store_true", help="overwrite existing shards")
    args = parser.parse_args()

    root = Path(args.out)
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(args.seed, args.seed + args.matches))
    if not args.force:
        seeds = [s for s in seeds if not (shard_dir / f"match-{s:05d}.npz").exists()]
    if not seeds:
        print(f"nothing to do: {args.matches} shards already present in {shard_dir}")
        return 0

    print(f"collecting {len(seeds)} matches with {args.workers} workers -> {shard_dir}")
    started = time.perf_counter()
    ticks = 0
    with Pool(args.workers, initializer=_init, initargs=(str(shard_dir),)) as pool:
        for done, (_, count) in enumerate(pool.imap_unordered(_worker, seeds), start=1):
            ticks += count
            if done % 25 == 0 or done == len(seeds):
                elapsed = time.perf_counter() - started
                rate = ticks / elapsed if elapsed else 0.0
                print(
                    f"  {done}/{len(seeds)} matches, {ticks:,} transitions, "
                    f"{rate:,.0f}/s, {elapsed:.0f}s"
                )

    manifest = {
        "git_sha": _git_sha(),
        "obs_dim": OBS_DIM,
        "stack": STACK,
        "n_actions": N_ACTIONS,
        "random_share": RANDOM_SHARE,
        "matches": len(seeds),
        "transitions": ticks,
        "seeds": [min(seeds), max(seeds)],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {root / 'manifest.json'}")
    print(f"total: {ticks:,} transitions in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
