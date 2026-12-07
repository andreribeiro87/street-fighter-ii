"""Score a trained policy against every baseline, in the real game.

This is the only number that matters.  It steps the real :class:`Match`, so the
policy is playing the same game the player does -- no learned model in the loop.

The opponents are the scripted strategies that were measured to matter:

* ``aggr``  -- walks in and pokes. Beat jump-in, throw-spam and blocking 8/8 in
               isolation, and only loses to itself, so this is the real bar.
* ``throw`` -- closes to range 40 and throws (unblockable, 22 damage).
* ``jump``  -- jumps in with a heavy kick, which beats blocking.
* ``block`` -- holds back forever.
* ``random``-- uniform legal inputs.
* ``cpu``   -- the game's own scripted controller.

Usage::

    python tools/eval_policy.py --rounds 20
    python tools/eval_policy.py --rounds 40 --opponents aggr,throw,jump
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from street_fighter_ii.ai.env import DuelEnv, scripted_opponent
from street_fighter_ii.ai.policy import Policy, PolicyConfig


def load_policy(path: Path, device: str) -> Policy:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    policy = Policy(PolicyConfig.from_dict(checkpoint["config"]))
    policy.load_state_dict(checkpoint["state_dict"])
    return policy.to(device).eval()


def play(policy: Policy, opponent, seed: int, greedy: bool = False) -> dict[str, float]:
    """One episode.  Returns the outcome and the damage exchange."""
    env = DuelEnv(seed=seed, opponent=opponent)
    observation = env.observe()
    done = False
    ticks = 0
    while not done:
        action = policy.act(observation, greedy=greedy)
        step = env.step(action)
        observation = step.observation
        done = step.done
        ticks += 1

    match = env.match
    assert match is not None
    health = (match.fighters[0].health.current, match.fighters[1].health.current)
    return {
        "won": float(match.winner == 0),
        "ko": float(match.wins[0] > 0),
        "health_difference": float(health[0] - health[1]),
        "ticks": float(ticks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/policy.pt")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument(
        "--opponents", default="aggr,throw,jump,block,random"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--out", default="models/policy-eval.json")
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="take the argmax action instead of sampling (usually much worse)",
    )
    args = parser.parse_args()

    policy = load_policy(Path(args.model), args.device)
    print(f"policy: {policy.parameters_count():,} parameters")

    results = []
    for kind in args.opponents.split(","):
        kind = kind.strip()
        if not kind:
            continue
        rows = []
        for index in range(args.rounds):
            opponent = scripted_opponent(kind, seed=args.seed + index)
            rows.append(play(policy, opponent, args.seed + index, greedy=args.greedy))
        wins = sum(row["won"] for row in rows) / args.rounds
        kos = sum(row["ko"] for row in rows) / args.rounds
        health = sum(row["health_difference"] for row in rows) / args.rounds
        ticks = sum(row["ticks"] for row in rows) / args.rounds
        results.append(
            {
                "opponent": kind,
                "win_rate": wins,
                "ko_rate": kos,
                "mean_health_difference": health,
                "mean_ticks": ticks,
                "rounds": args.rounds,
            }
        )
        print(
            f"{kind:8s} win {wins:5.0%}  KO {kos:5.0%}  "
            f"health {health:+6.0f}  ticks {ticks:5.0f}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {out}")

    worst = min(results, key=lambda row: row["win_rate"])
    print(f"worst matchup: {worst['opponent']} at {worst['win_rate']:.0%}")
    return 0 if worst["win_rate"] >= 0.5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
