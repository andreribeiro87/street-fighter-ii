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
from typing import Any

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

    def __init__(self, _seed: int = 0) -> None:
        self.t = 0

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        self.t += 1
        return InputFrame(int(Button.LP | Button.MP)) if self.t % 2 == 0 else InputFrame(0)


class MashWalk:
    """Mash while holding forward."""

    def __init__(self, _seed: int = 0) -> None:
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

    def __init__(self, _seed: int = 0) -> None:
        pass

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        back = Button.RIGHT if obs.own.facing < 0 else Button.LEFT
        return InputFrame(int(back))


class BlockPunish:
    """Block, then counter the moment the opponent is not attacking."""

    def __init__(self, _seed: int = 0) -> None:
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
    def __init__(self, _seed: int = 0) -> None:
        pass

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        fwd = Button.RIGHT if obs.own.facing > 0 else Button.LEFT
        if obs.distance > 38:
            return InputFrame(int(fwd))
        return InputFrame(int(fwd | Button.HP))


class JumpIn:
    def __init__(self, _seed: int = 0) -> None:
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

    def __init__(self, _seed: int = 0) -> None:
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


class MiniSpam:
    """Dump F/H mini-fireballs constantly (the human-reported freeze case)."""

    def __init__(self, _seed: int = 0) -> None:
        self.t = 0

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        self.t += 1
        return InputFrame(int(Button.FIREBALL)) if self.t % 2 == 0 else InputFrame(0)


class MiniSpamWalkBack:
    """Walk back to space, then dump F/H (zoning version)."""

    def __init__(self, _seed: int = 0) -> None:
        self.t = 0

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        self.t += 1
        back = Button.RIGHT if obs.own.facing < 0 else Button.LEFT
        if self.t % 40 < 20:
            return InputFrame(int(Button.FIREBALL)) if self.t % 2 == 0 else InputFrame(0)
        return InputFrame(int(back))


class CrouchHold:
    """Hold DOWN forever (symptom-3 probe: fireballs pass over a croucher)."""

    def __init__(self, _seed: int = 0) -> None:
        pass

    def choose(self, obs) -> InputFrame:
        if obs.phase != "fighting":
            return InputFrame(0)
        return InputFrame(int(Button.DOWN))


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
    ("crouch hold", CrouchHold),
    ("mini spam", MiniSpam),
    ("mini spam walkback", MiniSpamWalkBack),
]

#: Centre-to-centre distance (px) inside which a grounded attack can connect:
#: longest hitbox reach (66px) plus both pushboxes (~20px each side).
ATTACK_RANGE_PX = 90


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

    def choose(self, _obs) -> InputFrame:
        return self.policy(self.match)


def duel(controller, strategy, seed: int) -> tuple[bool, int, int, dict]:
    """One match.

    Returns (human won, damage dealt by human, damage taken, behaviour) where
    ``behaviour`` holds the Gate-B counters measured on the AI fighter
    (index 1): walk/hold-back shares, attack initiations by range, far
    fireballs, whiffs, action-switch rate and time-to-close.  These exist
    because win rate alone cannot tell a human-like policy from a camper:
    the previous checkpoint won 180/180 while walking on 0.1% of ticks.
    """
    characters = load_characters()
    match = Match(characters["ryu"], characters["ken"], seed=seed)
    controller.match = match
    if hasattr(controller, "reset"):
        controller.reset()

    if hasattr(strategy, "bind"):
        strategy.bind(match)

    ticks = 0
    dealt = taken = 0
    ai = match.fighters[1]
    behaviour: dict[str, Any] = {
        "fighting_ticks": 0,
        "walk_ticks": 0,
        "holdback_ticks": 0,
        "walk_runs": [],
        "attack_initiations": 0,
        "far_attack_initiations": 0,
        "far_projectile_initiations": 0,
        "far_nonprojectile_initiations": 0,
        "far_fireball_initiations": 0,
        "fireball_initiations": 0,
        "jump_initiations": 0,
        "whiffs": 0,
        "action_switches": 0,
        "decisions": 0,
        "time_to_close_ticks": None,
    }
    walk_run = 0
    previous_mask = None
    in_attack = False
    move_dealt = 0
    previous = (match.fighters[0].health.current, match.fighters[1].health.current)
    while match.phase is not Phase.MATCH_OVER and ticks < MAX_TICKS:
        fighting = match.phase is Phase.FIGHTING
        distance_px = abs(ai.motion.x - match.fighters[0].motion.x) // 256
        was_attacking = in_attack
        human = strategy.choose(observe(match, 0))
        ai_input = controller.choose_input(observe(match, 1))
        if previous_mask is not None and ai_input.mask != previous_mask:
            behaviour["action_switches"] += 1
        if fighting:
            behaviour["decisions"] += 1
        previous_mask = ai_input.mask
        match.step(human, ai_input)
        current = (match.fighters[0].health.current, match.fighters[1].health.current)
        round_taken = max(0, previous[0] - current[0])  # damage AI dealt this tick
        if current[1] <= previous[1]:
            dealt += previous[1] - current[1]
        if current[0] <= previous[0]:
            taken += previous[0] - current[0]
        previous = current
        ticks += 1
        if not fighting:
            continue
        behaviour["fighting_ticks"] += 1
        if ai.holding_back:
            behaviour["holdback_ticks"] += 1
        if ai.anim.animation.name in ("walk_forward", "walk_backward"):
            behaviour["walk_ticks"] += 1
            walk_run += 1
        elif walk_run:
            behaviour["walk_runs"].append(walk_run)
            walk_run = 0
        if behaviour["time_to_close_ticks"] is None and distance_px < ATTACK_RANGE_PX:
            behaviour["time_to_close_ticks"] = behaviour["fighting_ticks"]
        now_attacking = ai.fsm.is_in("attack")
        if now_attacking and not was_attacking:
            move_id = ai.move.id if ai.move else ""
            is_projectile = ai.move is not None and ai.move.projectile is not None
            behaviour["attack_initiations"] += 1
            if ai.airborne:
                behaviour["jump_initiations"] += 1
            elif distance_px > ATTACK_RANGE_PX:
                behaviour["far_attack_initiations"] += 1
                if is_projectile:
                    behaviour["far_projectile_initiations"] += 1
                else:
                    behaviour["far_nonprojectile_initiations"] += 1
            if move_id == "mini_hadouken":
                behaviour["fireball_initiations"] += 1
                if distance_px > ATTACK_RANGE_PX:
                    behaviour["far_fireball_initiations"] += 1
            move_dealt = round_taken
        elif now_attacking:
            move_dealt += round_taken
        elif was_attacking and move_dealt == 0 and not ai.airborne:
            behaviour["whiffs"] += 1
        in_attack = now_attacking
    if walk_run:
        behaviour["walk_runs"].append(walk_run)
    return match.winner == 0, dealt, taken, behaviour


def _rates(behaviour: dict) -> dict:
    """Per-match behaviour shares, so rounds of different lengths weigh equally."""
    ticks = max(1, behaviour["fighting_ticks"])
    attacks = behaviour["attack_initiations"]
    runs = sorted(behaviour["walk_runs"])
    return {
        "walk_share": behaviour["walk_ticks"] / ticks,
        "holdback_share": behaviour["holdback_ticks"] / ticks,
        "far_attack_share": behaviour["far_attack_initiations"] / attacks if attacks else 0.0,
        "far_nonprojectile_share": behaviour["far_nonprojectile_initiations"] / attacks
        if attacks
        else 0.0,
        "far_projectile_share": behaviour["far_projectile_initiations"] / attacks
        if attacks
        else 0.0,
        "far_fireball_share": behaviour["far_fireball_initiations"] / attacks if attacks else 0.0,
        "fireball_share": behaviour["fireball_initiations"] / attacks if attacks else 0.0,
        "whiff_share": behaviour["whiffs"] / attacks if attacks else 0.0,
        "switch_rate": (
            behaviour["action_switches"] / behaviour["decisions"]
            if behaviour["decisions"]
            else 0.0
        ),
        "median_walk_run": runs[len(runs) // 2] if runs else 0,
        "time_to_close_s": (
            behaviour["time_to_close_ticks"] / 60.0
            if behaviour["time_to_close_ticks"] is not None
            else -1.0
        ),
    }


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
    parser.add_argument(
        "--difficulty",
        choices=("easy", "medium", "hard"),
        default="hard",
        help="AI inference handicap (default hard = checkpoint as trained)",
    )
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--out", default="models/benchmark.json")
    args = parser.parse_args()

    saved = torch.load(Path(args.model), map_location="cpu", weights_only=False)
    print(f"policy: {args.model} (iteration {saved.get('iteration')})")

    def make_controller(match):
        if args.pixel:
            from street_fighter_ii.ai.pixel_controller import PixelPolicyController

            return PixelPolicyController(
                match, player=1, checkpoint=args.model, difficulty=args.difficulty
            )
        return PolicyController(
            match, player=1, checkpoint=args.model, difficulty=args.difficulty
        )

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
    print(
        f"\n{'strategy':22s} {'human wins':>11s} {'dealt':>7s} {'taken':>7s} "
        f"{'walk%':>6s} {'far%':>5s} {'fb%':>5s} {'whiff%':>7s} {'hold%':>6s} {'close':>6s}"
    )
    for name, Strategy in strategies:
        wins = dealt = taken = 0
        all_rates: list[dict] = []
        for index in range(args.rounds):
            seed = args.seed + index
            characters = load_characters()
            match = Match(characters["ryu"], characters["ken"], seed=seed)
            controller = make_controller(match)
            won, d, t, behaviour = duel(controller, Strategy(seed), seed)
            close = getattr(controller, "close", None)
            if close is not None:
                close()
            wins += won
            dealt += d
            taken += t
            all_rates.append(_rates(behaviour))
        total_wins += wins
        mean = (
            {
                key: sum(rate[key] for rate in all_rates) / max(1, len(all_rates))
                for key in all_rates[0]
            }
            if all_rates
            else {}
        )
        rows.append(
            {
                "strategy": name,
                "human_wins": wins,
                "rounds": args.rounds,
                "human_win_rate": wins / args.rounds,
                "mean_damage_dealt": dealt / args.rounds,
                "mean_damage_taken": taken / args.rounds,
                **{f"mean_{key}": value for key, value in mean.items()},
            }
        )
        print(
            f"{name:22s} {wins:5d}/{args.rounds:<5d} {dealt/args.rounds:7.0f} {taken/args.rounds:7.0f} "
            f"{mean.get('walk_share', 0):6.0%} {mean.get('far_attack_share', 0):5.0%} "
            f"{mean.get('fireball_share', 0):5.0%} {mean.get('whiff_share', 0):7.0%} "
            f"{mean.get('holdback_share', 0):6.0%} {mean.get('time_to_close_s', -1):6.1f}"
        )

    print(f"\ntotal human wins: {total_wins}/{args.rounds * len(strategies)}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {out}")
    return 0 if total_wins == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
