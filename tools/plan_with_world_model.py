"""Score the world-model planner in the real game.

The planner picks actions by imagining futures; this script then *plays* those
actions in the actual simulation and counts rounds won.  That is the only number
that cannot be gamed by a model that merely predicts well in latent space.

The opponent matters more than it looks
---------------------------------------
The scripted CPU is a weak bar: it only blocks on ~10% of ticks, because its
guard branch needs the opponent to be mid-attack *and* within 70px *and* to win
a roll, and its 5-tick decision cadence makes it react late.  Measured over 20
rounds, uniform random inputs beat it 20/20.  A planner that beats the CPU has
therefore proved almost nothing.

:class:`GuardBot` is the honest bar: it blocks whenever the opponent is
attacking in range, walks in otherwise, and pokes up close.  Against it, random
and neutral both score 0/20, so any win is earned.

Usage::

    python tools/plan_with_world_model.py --rounds 40
    python tools/plan_with_world_model.py --rounds 100 --opponent guard
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from street_fighter_ii.ai.actions import to_action
from street_fighter_ii.ai.planner import PlanConfig, Planner, StateProbe
from street_fighter_ii.ai.world_model import ModelConfig, WorldModel
from street_fighter_ii.controllers.base import Observation
from street_fighter_ii.controllers.cpu import CpuController
from street_fighter_ii.core.input import Button, InputFrame, sanitize_mask
from street_fighter_ii.game.app import observe
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match, Phase

LEGAL_MASKS = tuple(mask for mask in range(1 << 10) if sanitize_mask(mask) == mask)

#: A round that runs this long without a KO is scored on remaining health.
MAX_TICKS = 60 * 60 * 2


class GuardBot:
    """A blocking-aware opponent: the bar the planner has to clear.

    Blocks when the opponent attacks in range, closes the distance otherwise,
    and pokes up close.  It is deliberately simple -- the point is that it
    defends, which the scripted CPU barely does.
    """

    def __init__(self, seed: int = 0) -> None:
        self.random = random.Random(seed)

    def choose_input(self, observation: Observation) -> InputFrame:
        # The simulation ignores input outside the fighting phase, and pressing
        # attack during the victory pose raises an illegal transition.
        if observation.phase != "fighting":
            return InputFrame(0)
        own = observation.own
        back = Button.RIGHT if own.facing < 0 else Button.LEFT
        forward = Button.RIGHT if own.facing > 0 else Button.LEFT
        if observation.opponent_is_attacking and observation.distance < 80:
            return InputFrame(int(back))
        if observation.distance > 60:
            return InputFrame(int(forward))
        return InputFrame(int(self.random.choice([Button.LP, Button.MK, Button.HP])))


def make_opponent(kind: str, difficulty: str, seed: int):
    if kind == "guard":
        return GuardBot(seed)
    return CpuController(difficulty, seed=seed)


def load_model(path: Path, device: str) -> WorldModel:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = WorldModel(ModelConfig.from_dict(checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def fit_probe(model: WorldModel, data_root: Path, device: str) -> StateProbe:
    """Fit the read-out on real transitions from the collected dataset."""
    shards = sorted((data_root / "shards").glob("match-*.npz"))[:8]
    if not shards:
        raise SystemExit(f"no shards under {data_root}; run collect_transitions.py first")
    frames = [np.load(path)["frames"] for path in shards]
    batch = torch.from_numpy(np.concatenate(frames)[:60_000]).float()
    probe = StateProbe(model, device)
    loss = probe.fit(batch)
    print(f"state probe fitted, training MSE {loss:.5f}")
    return probe


def play_round(
    planner: Planner | None,
    opponent,
    characters,
    seed: int,
    policy: str,
) -> tuple[int, int, int]:
    """Play one round.  Returns (winner, ticks, health_difference)."""
    match = Match(characters["ryu"], characters["ken"], seed=seed)
    rng = random.Random(seed)
    if planner is not None:
        planner.reset()

    ticks = 0
    while match.phase is not Phase.MATCH_OVER and ticks < MAX_TICKS:
        if policy == "planner":
            assert planner is not None
            first = planner.choose(match)
        elif policy == "random":
            first = InputFrame(rng.choice(LEGAL_MASKS))
        else:
            first = InputFrame(0)
        second = opponent.choose_input(observe(match, 1))
        if planner is not None:
            planner.observe_opponent(to_action(second.mask))
        match.step(first, second)
        ticks += 1

    difference = match.fighters[0].health.current - match.fighters[1].health.current
    return match.winner, ticks, difference


def evaluate(
    policy: str,
    rounds: int,
    opponent_kind: str,
    difficulty: str,
    planner: Planner | None,
    characters,
    seed0: int = 0,
) -> dict[str, str | int | float]:
    wins = 0
    health = 0
    ticks = 0
    started = time.perf_counter()
    for index in range(rounds):
        opponent = make_opponent(opponent_kind, difficulty, seed0 + index + 500)
        winner, count, difference = play_round(
            planner, opponent, characters, seed0 + index, policy
        )
        if winner == 0:
            wins += 1
        health += difference
        ticks += count
    elapsed = time.perf_counter() - started
    return {
        "policy": policy,
        "opponent": opponent_kind,
        "rounds": rounds,
        "wins": wins,
        "win_rate": wins / rounds,
        "mean_health_difference": health / rounds,
        "mean_ticks": ticks / rounds,
        "seconds": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/world-model.pt")
    parser.add_argument("--data", default="data/world-model")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--opponent", default="guard", choices=("guard", "cpu"))
    parser.add_argument("--difficulty", default="hard")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="models/planning-eval.json")
    parser.add_argument(
        "--policies",
        default="planner,random,neutral",
        help="comma-separated subset of planner,random,neutral",
    )
    args = parser.parse_args()

    characters = load_characters()
    model = load_model(Path(args.model), args.device)
    checkpoint = torch.load(Path(args.model), map_location="cpu", weights_only=False)
    print(
        f"model: {model.inference_parameters():,} inference params, "
        f"checkpoint epoch {checkpoint['epoch']}, "
        f"ratio {checkpoint['persistence_ratio']:.3f}"
    )
    probe = fit_probe(model, Path(args.data), args.device)
    planner = Planner(model, probe, PlanConfig(), device=args.device, seed=args.seed)

    results = []
    for policy in args.policies.split(","):
        policy = policy.strip()
        if not policy:
            continue
        result = evaluate(
            policy,
            args.rounds,
            args.opponent,
            args.difficulty,
            planner if policy == "planner" else None,
            characters,
            args.seed,
        )
        results.append(result)
        print(
            f"{policy:8s} win rate {result['win_rate']:.1%} "
            f"({result['wins']}/{result['rounds']}) "
            f"health {result['mean_health_difference']:+.1f} "
            f"ticks {result['mean_ticks']:.0f} "
            f"| {result['seconds']:.0f}s"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {out}")

    planner_result = next((r for r in results if r["policy"] == "planner"), None)
    random_result = next((r for r in results if r["policy"] == "random"), None)
    if planner_result and random_result:
        beats_random = float(planner_result["win_rate"]) > float(
            random_result["win_rate"]
        )
        print(
            f"planner {planner_result['win_rate']:.1%} vs random "
            f"{random_result['win_rate']:.1%} -> "
            f"{'PASS' if beats_random else 'FAIL'}"
        )
        return 0 if beats_random else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
