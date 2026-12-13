"""Train a playing policy with PPO and self-play.

Why self-play and not a world model
-----------------------------------
The world-model route failed for a measurable reason: damage is a 0.8% event, so
a mean-squared-error objective learns to predict "no damage", which is right 99%
of the time; a 200k-parameter probe only reached 2.9% precision at detecting a
hit.  PPO optimises the thing we actually want -- winning -- so it never has to
predict damage explicitly.  It just gets punished for not dealing it.

Curriculum
----------
A fresh agent cannot learn from a strong opponent, and cannot learn from a
random one for long.  The opponent is therefore a snapshot of the learner from a
previous iteration, plus a share of the scripted baselines so the agent cannot
overfit to its own habits.

Usage::

    python tools/train_policy.py --iterations 200
    python tools/train_policy.py --smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from street_fighter_ii.ai.policy import Policy, PolicyConfig
from street_fighter_ii.ai.ppo import generalized_advantages, ppo_losses
from street_fighter_ii.ai.rollout import make_pool
from street_fighter_ii.ai.training import average, ppo_epochs, save_checkpoint

#: Fraction of episodes against each opponent kind.  Mostly self-play, with
#: scripted baselines kept in so the agent does not learn only its own habits.
#: Opponent mix.  The first version was all aggressive melee, and the resulting
#: agent lost 20/20 to zoning, 18/20 to block-and-punish and 9/20 to random --
#: all things a human finds immediately.  The mix now covers the archetypes a
#: player actually uses, with self-play still the largest single share.
OPPONENT_MIX = [
    ("self", 0.22),
    ("aggr", 0.13),
    ("zone", 0.13),
    ("punish", 0.10),
    ("turtle", 0.08),
    ("jumper", 0.10),
    ("burst", 0.08),
    ("random", 0.06),
    ("throw", 0.04),
    ("jump", 0.04),
    ("minispam", 0.08),
    ("minizone", 0.08),
    ("block", 0.02),
]


def pick_opponent_kind(rng: torch.Generator) -> str:
    draw = float(torch.rand(1, generator=rng))
    cumulative = 0.0
    for kind, share in OPPONENT_MIX:
        cumulative += share
        if draw <= cumulative:
            return kind
    return OPPONENT_MIX[-1][0]


def collect(
    pool,
    policy: Policy,
    episodes: int,
    device: torch.device,
    seed0: int,
    workers: int,
) -> dict:
    """Play episodes in parallel and stack the transitions."""
    import random as _random

    from street_fighter_ii.ai.rollout import collect_parallel, make_tasks

    tasks = make_tasks(episodes, OPPONENT_MIX, seed0, _random.Random(seed0))
    results = collect_parallel(pool, tasks)

    observations: list[torch.Tensor] = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[bool] = []
    old_log_probs: list[float] = []
    wins_by_kind: dict[str, int] = {}
    episodes_by_kind: dict[str, int] = {}

    for result in results:
        observations.extend(result.observations)
        actions.extend(result.actions)
        rewards.extend(result.rewards)
        dones.extend(result.dones)
        old_log_probs.extend(result.log_probs)
        episodes_by_kind[result.kind] = episodes_by_kind.get(result.kind, 0) + 1
        if result.won:
            wins_by_kind[result.kind] = wins_by_kind.get(result.kind, 0) + 1

    return {
        "observations": torch.tensor(observations, dtype=torch.float32, device=device),
        "actions": torch.tensor(actions, device=device),
        "rewards": torch.tensor(rewards, dtype=torch.float32),
        "dones": torch.tensor(dones, dtype=torch.bool),
        "old_log_probs": torch.tensor(old_log_probs, dtype=torch.float32, device=device),
        "wins_by_kind": wins_by_kind,
        "episodes_by_kind": episodes_by_kind,
    }


def make_update(
    policy,
    optimiser,
    observations,
    actions,
    old_log_probs,
    advantages,
    returns,
):
    """Bind one iteration's tensors into a minibatch update.

    A factory rather than a closure defined inside the loop: capturing the loop
    variables directly is the classic late-binding bug, and binding them here
    makes the lifetime explicit.
    """

    def update(index):
        logits, values = policy(observations[index])
        loss, parts = ppo_losses(
            logits,
            values,
            actions[index],
            old_log_probs[index],
            advantages[index],
            returns[index],
        )
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimiser.step()
        return parts

    return update


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--episodes", type=int, default=12, help="episodes per iteration")
    parser.add_argument("--epochs", type=int, default=4, help="PPO epochs per iteration")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="torch device; defaults to the GPU when one is available",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", default="models/policy.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--init",
        default=None,
        help="checkpoint to warm-start from (short tuning passes after a reward change)",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.iterations = 2
        args.episodes = 2
        args.epochs = 1
        # Never write a smoke run over the real checkpoint: it silently
        # replaced a 400-iteration model with a 2-iteration one.
        args.out = "/tmp/smoke-policy.pt"

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    config = PolicyConfig(hidden=args.hidden, layers=args.layers)
    policy = Policy(config).to(device)
    if args.init:
        # The checkpoint's own config wins: the shipped policy is 3x384 while
        # the CLI defaults are 2x256, and loading one into the other fails.
        saved = torch.load(Path(args.init), map_location=device, weights_only=False)
        config = PolicyConfig.from_dict(saved["config"])
        policy = Policy(config).to(device)
        policy.load_state_dict(saved["state_dict"])
        print(f"warm-started from {args.init} (iteration {saved.get('iteration')})")
    optimiser = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    print(f"policy: {policy.parameters_count():,} parameters, device {device}")

    # The self-play opponent starts as a frozen copy and is refreshed whenever
    # the learner improves, so the opponent is always roughly as good as it is.
    self_opponent = Policy(config).to(device)
    self_opponent.load_state_dict(policy.state_dict())
    self_opponent.eval()

    history: list[dict[str, float]] = []
    best_win_rate = -1e9
    started = time.perf_counter()

    for iteration in range(args.iterations):
        policy.train()
        # The pool is rebuilt each iteration so every worker gets the newest
        # weights; shipping weights to live workers was slower and buggier.
        pool = make_pool(args.workers, policy)
        try:
            batch = collect(
                pool,
                policy,
                args.episodes,
                device,
                seed0=args.seed + iteration * 1000,
                workers=args.workers,
            )
        finally:
            pool.close()
            pool.join()
        observations = batch["observations"]
        actions = batch["actions"]
        old_log_probs = batch["old_log_probs"]
        episode_rewards = batch["rewards"].to(device)
        episode_dones = batch["dones"].to(device)

        if len(observations) < 8:
            continue

        # Normalise advantages so the actor gradient does not depend on the
        # absolute reward scale, which changes as the opponent improves.
        with torch.no_grad():
            _, values = policy(observations)
        advantages, returns = generalized_advantages(
            episode_rewards, values, episode_dones
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        epoch_losses = ppo_epochs(
            args.epochs,
            len(observations),
            args.batch,
            make_update(
                policy,
                optimiser,
                observations,
                actions,
                old_log_probs,
                advantages,
                returns,
            ),
            device,
        )

        # The mixed win rate is dominated by weak opponents (random, block), so
        # it saturates at 100% immediately and is useless as a progress signal.
        # The honest metric is the win rate against the strongest scripted
        # opponent, which is what the checkpoint is selected on.
        wins_by_kind = batch["wins_by_kind"]
        episodes_by_kind = batch["episodes_by_kind"]
        # Score on the *worst* archetype, not one favourite.  Selecting on
        # "aggr" alone is what let the first agent look perfect while losing
        # 20/20 to zoning.
        rates = {
            kind: wins_by_kind.get(kind, 0) / episodes_by_kind[kind]
            for kind in episodes_by_kind
            if episodes_by_kind[kind] and kind != "self"
        }
        worst_kind = min(rates, key=rates.get) if rates else "-"
        hard_win_rate = rates[worst_kind] if rates else 0.0
        total_wins = sum(wins_by_kind.values())
        total_episodes = sum(episodes_by_kind.values())
        win_rate = total_wins / max(total_episodes, 1)

        # Refresh the self-play opponent when the learner starts to dominate it.
        self_wins = wins_by_kind.get("self", 0)
        self_episodes = episodes_by_kind.get("self", 0)
        if self_episodes and self_wins / self_episodes > 0.75:
            self_opponent.load_state_dict(policy.state_dict())


        record = {
            "iteration": iteration,
            "steps": len(observations),
            "win_rate": win_rate,
            "hard_win_rate": hard_win_rate,
            "mean_loss": average(epoch_losses, "loss"),
            "entropy": average(epoch_losses, "entropy"),
            # PPO health
            "actor_loss": average(epoch_losses, "actor"),
            "critic_loss": average(epoch_losses, "critic"),
            "approx_kl": average(epoch_losses, "approx_kl"),
            "clip_fraction": average(epoch_losses, "clip_fraction"),
            "explained_variance": average(epoch_losses, "explained_variance"),
            "ratio": average(epoch_losses, "ratio"),
            # reward shape
            "reward_mean": float(episode_rewards.mean()),
            "reward_std": float(episode_rewards.std()),
            "episode_length": len(observations) / max(sum(episodes_by_kind.values()), 1),
        }
        # Per-archetype win rate, so a regression in one matchup is visible
        # instead of hidden inside the average.
        for kind, count in sorted(episodes_by_kind.items()):
            if count:
                record[f"win_{kind}"] = wins_by_kind.get(kind, 0) / count
        history.append(record)
        print(
            f"it {iteration:3d} steps {len(observations):6d} "
            f"win {win_rate:.0%} worst[{worst_kind}] {hard_win_rate:.0%} "
            f"loss {record['mean_loss']:+.3f} "
            f"ent {record['entropy']:.2f} | {time.perf_counter() - started:.0f}s",
            flush=True,
        )

        # Save on the best *evaluation-style* score, not the raw training win
        # rate: the training rate saturates at 100% against the scripted
        # opponents and then never improves, which froze the checkpoint at
        # iteration 1.  Score = hard win rate, tie-broken by the mean reward
        # proxy (negative loss), so later, better iterations still win.
        score = hard_win_rate - 0.001 * abs(record["mean_loss"])
        if score > best_win_rate:
            best_win_rate = score
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(
                out,
                config=config.as_dict(),
                state_dict=policy.state_dict(),
                iteration=iteration,
                metrics={"win_rate": win_rate, "hard_win_rate": hard_win_rate},
            )

    out = Path(args.out)
    summary = {
        "iterations": args.iterations,
        "best_win_rate": best_win_rate,
        "parameters": policy.parameters_count(),
        "history": history,
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nbest score: {best_win_rate:.4f}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
