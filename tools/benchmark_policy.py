"""Score a trained policy against a battery of human-like strategies.

This is the honest test: the agent plays the real game against opponents that
try the things a player tries, and the script counts how often the *human* wins.
Lower is better; zero means the agent never lost.

The strategies are deliberately not the ones used in training -- they are the
ones a person discovers: mashing, random bursts, turtling, block-and-punish,
throw spam, jump-ins and fireball zoning.

Usage::

    python tools/benchmark_policy.py --rounds 20
    python tools/benchmark_policy.py --rounds 40 --model models/policy.pt
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from street_fighter_ii.ai.controller import PolicyController
from street_fighter_ii.core.input import Button, InputFrame, sanitize_mask
from street_fighter_ii.game.app import observe
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match, Phase

LEGAL = tuple(mask for mask in range(1 << 10) if sanitize_mask(mask) == mask)

#: A round longer than this is a draw.
MAX_TICKS = 20_000


class Mash:
    """A+D+Z+X pressed and released rapidly."""

    def __init__(self, seed: int = 0) -> None:
        self.t = 0

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        self.t += 1
        return InputFrame(int(Button.LP | Button.MP)) if self.t % 2 == 0 else InputFrame(0)


class MashWalk:
    """Mash while holding forward."""

    def __init__(self, seed: int = 0) -> None:
        self.t = 0

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        self.t += 1
        fwd = Button.RIGHT if obs.own.facing > 0 else Button.LEFT
        if self.t % 2 == 0:
            return InputFrame(int(fwd | Button.LP | Button.MP))
        return InputFrame(int(fwd))


class Random:
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        return InputFrame(self.rng.choice(LEGAL))


class RandomBurst:
    """Hold an input for several ticks, then change -- closer to a human."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.current = 0
        self.left = 0

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        if self.left <= 0:
            self.current = self.rng.choice(LEGAL)
            self.left = self.rng.randint(3, 12)
        self.left -= 1
        return InputFrame(self.current)


class Turtle:
    """Hold back forever."""

    def __init__(self, seed: int = 0) -> None:
        pass

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        back = Button.RIGHT if obs.own.facing < 0 else Button.LEFT
        return InputFrame(int(back))


class BlockPunish:
    """Block, then counter the moment the opponent is not attacking."""

    def __init__(self, seed: int = 0) -> None:
        self.cool = 0

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        back = Button.RIGHT if obs.own.facing < 0 else Button.LEFT
        fwd = Button.RIGHT if obs.own.facing > 0 else Button.LEFT
        if self.cool > 0:
            self.cool -= 1
            return InputFrame(int(fwd | Button.HP))
        if obs.opponent_is_attacking:
            return InputFrame(int(back))
        if obs.distance < 60:
            self.cool = 3
            return InputFrame(int(fwd | Button.HP))
        return InputFrame(int(fwd))


class ThrowSpam:
    def __init__(self, seed: int = 0) -> None:
        pass

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        fwd = Button.RIGHT if obs.own.facing > 0 else Button.LEFT
        if obs.distance > 38:
            return InputFrame(int(fwd))
        return InputFrame(int(fwd | Button.HP))


class JumpIn:
    def __init__(self, seed: int = 0) -> None:
        self.cool = 0

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        fwd = Button.RIGHT if obs.own.facing > 0 else Button.LEFT
        if self.cool > 0:
            self.cool -= 1
            return InputFrame(int(fwd))
        if obs.distance > 50:
            self.cool = 20
            return InputFrame(int(Button.UP | fwd))
        return InputFrame(int(fwd | Button.HK))


class WalkBackFireball:
    """Zone: retreat and throw fireballs."""

    def __init__(self, seed: int = 0) -> None:
        self.sequence: list[int] = []
        self.cool = 0

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        fwd = Button.RIGHT if obs.own.facing > 0 else Button.LEFT
        back = Button.RIGHT if obs.own.facing < 0 else Button.LEFT
        if self.sequence:
            return InputFrame(self.sequence.pop(0))
        if self.cool > 0:
            self.cool -= 1
            return InputFrame(int(back))
        if obs.distance > 110:
            self.sequence = [Button.DOWN, Button.DOWN | fwd, fwd, fwd | Button.LP]
            self.cool = 30
            return InputFrame(int(self.sequence.pop(0)))
        return InputFrame(int(back))


STRATEGIES = [
    ("mash A+D+Z+X", Mash),
    ("mash + walk", MashWalk),
    ("random", Random),
    ("random bursts", RandomBurst),
    ("turtle", Turtle),
    ("block+punish", BlockPunish),
    ("throw spam", ThrowSpam),
    ("jump in", JumpIn),
    ("walkback+fireball", WalkBackFireball),
]


class _ArchetypeAdapter:
    """Wraps a scripted training opponent so it fits the strategy interface.

    The scripted opponents take the live ``Match``, while strategies only get an
    ``Observation``.  ``duel`` binds the match before the first tick.
    """

    def __init__(self, policy) -> None:
        self.policy = policy
        self.match = None

    def bind(self, match) -> None:
        self.match = match

    def choose(self, obs) -> InputFrame:
        return self.policy(self.match)


def duel(controller, strategy, seed: int) -> tuple[bool, int, int]:
    """One match.  Returns (human won, damage dealt by human, damage taken)."""
    characters = load_characters()
    match = Match(characters["ryu"], characters["ken"], seed=seed)
    controller.match = match
    if hasattr(controller, "reset"):
        controller.reset()

    if hasattr(strategy, "bind"):
        strategy.bind(match)

    ticks = 0
    dealt = taken = 0
    previous = (match.fighters[0].health.current, match.fighters[1].health.current)
    while match.phase is not Phase.MATCH_OVER and ticks < MAX_TICKS:
        human = strategy.choose(observe(match, 0))
        match.step(human, controller.choose_input(observe(match, 1)))
        current = (match.fighters[0].health.current, match.fighters[1].health.current)
        if current[1] <= previous[1]:
            dealt += previous[1] - current[1]
        if current[0] <= previous[0]:
            taken += previous[0] - current[0]
        previous = current
        ticks += 1
    return match.winner == 0, dealt, taken


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/policy.pt")
    parser.add_argument(
        "--pixel",
        action="store_true",
        help="score the pixel policy instead of the state policy",
    )
    parser.add_argument(
        "--archetypes",
        action="store_true",
        help="score the scripted training archetypes instead of the human strategies",
    )
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--out", default="models/benchmark.json")
    args = parser.parse_args()

    saved = torch.load(Path(args.model), map_location="cpu", weights_only=False)
    print(f"policy: {args.model} (iteration {saved.get('iteration')})")

    def make_controller(match):
        if args.pixel:
            from street_fighter_ii.ai.pixel_controller import PixelPolicyController

            return PixelPolicyController(match, player=1, checkpoint=args.model)
        return PolicyController(match, player=1)

    if args.archetypes:
        from street_fighter_ii.ai.env import scripted_opponent

        strategies = [
            (kind, (lambda seed, k=kind: _ArchetypeAdapter(scripted_opponent(k, seed))))
            for kind in ("aggr", "zone", "punish", "turtle", "jumper", "throw", "jump", "block", "random", "burst")
        ]
    else:
        strategies = STRATEGIES

    rows = []
    total_wins = 0
    print(f"\n{'strategy':22s} {'human wins':>11s} {'dealt':>7s} {'taken':>7s}")
    for name, Strategy in strategies:
        wins = dealt = taken = 0
        for index in range(args.rounds):
            seed = args.seed + index
            characters = load_characters()
            match = Match(characters["ryu"], characters["ken"], seed=seed)
            controller = make_controller(match)
            won, d, t = duel(controller, Strategy(seed), seed)
            if hasattr(controller, "close"):
                controller.close()
            wins += won
            dealt += d
            taken += t
        total_wins += wins
        rows.append(
            {
                "strategy": name,
                "human_wins": wins,
                "rounds": args.rounds,
                "human_win_rate": wins / args.rounds,
                "mean_damage_dealt": dealt / args.rounds,
                "mean_damage_taken": taken / args.rounds,
            }
        )
        print(f"{name:22s} {wins:5d}/{args.rounds:<5d} {dealt/args.rounds:7.0f} {taken/args.rounds:7.0f}")

    print(f"\ntotal human wins: {total_wins}/{args.rounds * len(STRATEGIES)}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {out}")
    return 0 if total_wins == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
