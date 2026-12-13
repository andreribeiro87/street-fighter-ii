"""Train the pixel policy with PPO and self-play.

Identical algorithm to ``tools/train_policy.py``; the difference is the
observation.  This agent sees the last four rendered frames and has to find the
fighters, read the health bars and spot an incoming attack from the image alone.

The environment is slower than the state-vector one because every tick renders
(~153 us), so iterations use fewer episodes and take longer.

Usage::

    python tools/train_pixel_policy.py --iterations 200
    python tools/train_pixel_policy.py --smoke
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

from street_fighter_ii.ai.pixel_policy import PixelPolicyConfig, PixelPolicyWithState
from street_fighter_ii.ai.actions import ACTION_REPEAT
from street_fighter_ii.ai.pixel_rollout import collect_parallel, make_pool, make_tasks
from street_fighter_ii.ai.pixels import CHANNELS, FRAME_SIZE, HEIGHT, STACK, WIDTH
from street_fighter_ii.ai.ppo import generalized_advantages, ppo_losses
from street_fighter_ii.ai.training import average, ppo_epochs

#: Opponent mix.  Mostly self-play, with the scripted baselines kept in so the
#: agent cannot overfit to its own habits.  ``aggr`` is the strongest fixed
#: strategy and is deliberately the largest share.
OPPONENT_MIX = [
    ("self", 0.2),
    ("aggr", 0.15),
    ("punish", 0.12),
    ("zone", 0.1),
    ("turtle", 0.08),
    ("burst", 0.08),
    ("random", 0.08),
    ("throw", 0.05),
    ("jump", 0.05),
    ("minispam", 0.06),
    ("minizone", 0.05),
    ("block", 0.02),
]


def build_stacks(frames: np.ndarray, stride: int = 1, count: int | None = None) -> np.ndarray:
    """(T, FRAME_SIZE) uint8 -> (N, STACK, 3, H, W) uint8 at decision stride.

    Decision ``i`` starts after tick ``i*stride - 1`` (the rollout records
    the reset frame as tick 0, then one frame per substep), so it sees the
    per-tick frames ``start-1, start-2, ...`` ending at that tick --
    consecutive ticks, exactly as deployed (the controller stacks the last
    four *ticks*, acting every fourth).  Early frames are zero-padded,
    matching the environment's stack padding.
    """
    ticks = len(frames)
    if count is None:
        count = ticks // stride
    padded = np.concatenate(
        [np.zeros((STACK - 1, FRAME_SIZE), dtype=np.uint8), frames], axis=0
    )
    # `frames[0]` is the reset frame (tick 0); decision i starts after
    # i*stride substeps, so its newest frame is frames[i*stride] -- index
    # i*stride + (STACK-1) in the zero-padded array.  Clamp to the stream
    # end for a final decision truncated by episode end.
    ends = np.minimum(np.arange(count) * stride + (STACK - 1), len(padded) - 1)
    stacks = np.stack([padded[end - STACK + 1 : end + 1] for end in ends])
    # Kept as uint8: a 52k-step batch is 3.4 GB this way and 13.4 GB as float32,
    # which is what made the first training run crawl.  The conversion happens
    # per mini-batch, where it costs 16 MB.
    return stacks.reshape(count, STACK, CHANNELS, HEIGHT, WIDTH)


def batch_from_episodes(episodes: list) -> dict:
    """Concatenate episodes into training tensors."""
    observations, actions, rewards, dones, log_probs = [], [], [], [], []
    states = []
    wins_by_kind: dict[str, int] = {}
    episodes_by_kind: dict[str, int] = {}

    for episode in episodes:
        observations.append(
            build_stacks(episode.frames, stride=ACTION_REPEAT, count=len(episode.actions))
        )
        states.append(episode.decision_states)
        actions.extend(episode.actions)
        rewards.extend(episode.rewards)
        dones.extend(episode.dones)
        log_probs.extend(episode.log_probs)
        episodes_by_kind[episode.kind] = episodes_by_kind.get(episode.kind, 0) + 1
        if episode.won:
            wins_by_kind[episode.kind] = wins_by_kind.get(episode.kind, 0) + 1

    return {
        "observations": torch.from_numpy(np.concatenate(observations)),  # uint8
        "actions": torch.tensor(actions, dtype=torch.long),
        "rewards": torch.tensor(rewards, dtype=torch.float32),
        "dones": torch.tensor(dones, dtype=torch.bool),
        "old_log_probs": torch.tensor(log_probs, dtype=torch.float32),
        "states": torch.from_numpy(np.concatenate(states)),
        "wins_by_kind": wins_by_kind,
        "episodes_by_kind": episodes_by_kind,
    }


def _to_input(frames: torch.Tensor, device, config: PixelPolicyConfig) -> torch.Tensor:
    """uint8 (N, STACK, 3, H, W) -> float32 (N, STACK*3, H, W) on ``device``."""
    return (
        frames.to(device, non_blocking=True)
        .float()
        .div_(255.0)
        .reshape(-1, config.in_channels, config.height, config.width)
    )


def make_update(
    policy,
    optimiser,
    observations,
    states,
    actions,
    old_log_probs,
    advantages,
    returns,
    config,
    device,
    aux_weight,
):
    """Bind one iteration's tensors into a minibatch update.

    The observations stay ``uint8`` on the host and are converted per minibatch:
    a 50k-step batch is 3.4 GB that way and 13.4 GB as float32.
    """

    def update(index):
        inputs = (
            observations[index]
            .float()
            .div_(255.0)
            .reshape(-1, config.in_channels, config.height, config.width)
        )
        logits, values, predicted_state = policy.forward_with_state(inputs)
        loss, parts = ppo_losses(
            logits,
            values,
            actions[index],
            old_log_probs[index],
            advantages[index],
            returns[index],
        )
        # Auxiliary supervision: the image must be enough to recover the game
        # state.  Privileged at training time only -- see PixelPolicyWithState.
        aux = torch.nn.functional.mse_loss(predicted_state, states[index])
        loss = loss + aux_weight * aux
        parts["aux"] = aux.item()
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimiser.step()
        return parts

    return update


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument(
        "--aux-weight",
        type=float,
        default=1.0,
        help="weight on the training-only state-prediction loss",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", default="models/pixel-policy.pt")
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
        args.workers = 2
        # Never write a smoke run over the real checkpoint.
        args.out = "/tmp/smoke-pixel-policy.pt"

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = PixelPolicyConfig(hidden=args.hidden)
    policy = PixelPolicyWithState(config).to(device)
    if args.init:
        # The checkpoint's own config wins over CLI defaults (see train_policy).
        saved = torch.load(Path(args.init), map_location=device, weights_only=False)
        config = PixelPolicyConfig.from_dict(saved["config"])
        policy = PixelPolicyWithState(config).to(device)
        policy.load_state_dict(saved["state_dict"])
        print(f"warm-started from {args.init} (iteration {saved.get('iteration')})")
    optimiser = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    print(
        f"pixel policy: {policy.inference_parameters():,} inference parameters "
        f"({policy.parameters_count():,} training), "
        f"input {config.in_channels}x{config.height}x{config.width}, device {device}"
    )

    history: list[dict[str, float]] = []
    best_score = -1e9
    started = time.perf_counter()

    for iteration in range(args.iterations):
        tasks = make_tasks(
            args.episodes, OPPONENT_MIX, args.seed + iteration * 1000, random.Random(args.seed)
        )
        pool = make_pool(args.workers, policy)
        try:
            episodes = collect_parallel(pool, tasks)
        finally:
            pool.close()
            pool.join()

        batch = batch_from_episodes(episodes)
        # Move the whole batch to the GPU once, still as uint8.  Gathering rows
        # from a 3.4 GB CPU tensor and converting them per mini-batch was the
        # real bottleneck: the main process sat at 196% CPU with the GPU idle.
        observations = batch["observations"].to(device)
        actions = batch["actions"].to(device)
        states = batch["states"].to(device)
        old_log_probs = batch["old_log_probs"].to(device)
        rewards = batch["rewards"].to(device)
        dones = batch["dones"].to(device)

        if len(observations) < 16:
            continue

        wins_by_kind = batch["wins_by_kind"]
        episodes_by_kind = batch["episodes_by_kind"]
        hard_wins = wins_by_kind.get("aggr", 0)
        hard_episodes = episodes_by_kind.get("aggr", 0)
        hard_win_rate = hard_wins / hard_episodes if hard_episodes else 0.0
        total_wins = sum(wins_by_kind.values())
        total_episodes = sum(episodes_by_kind.values())
        win_rate = total_wins / max(total_episodes, 1)

        policy.train()
        # Values for the advantage estimate, computed in chunks so the whole
        # batch never has to be materialised as float32 on the GPU.
        value_chunks = []
        with torch.no_grad():
            for start in range(0, len(observations), 512):
                chunk = _to_input(observations[start : start + 512], device, config)
                _, chunk_values = policy(chunk)
                value_chunks.append(chunk_values.cpu())
        values = torch.cat(value_chunks).to(device)
        advantages, returns = generalized_advantages(rewards, values, dones)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        epoch_losses = ppo_epochs(
            args.epochs,
            len(observations),
            args.batch,
            make_update(
                policy,
                optimiser,
                observations,
                states,
                actions,
                old_log_probs,
                advantages,
                returns,
                config,
                device,
                args.aux_weight,
            ),
            device,
        )

        record = {
            "iteration": iteration,
            "steps": len(observations),
            "win_rate": win_rate,
            "hard_win_rate": hard_win_rate,
            "loss": average(epoch_losses, "loss"),
            "entropy": average(epoch_losses, "entropy"),
            "aux": average(epoch_losses, "aux"),
            # Same PPO-health diagnostics the state trainer records, so the
            # two training plots carry the same panels.
            "actor_loss": average(epoch_losses, "actor"),
            "critic_loss": average(epoch_losses, "critic"),
            "approx_kl": average(epoch_losses, "approx_kl"),
            "clip_fraction": average(epoch_losses, "clip_fraction"),
            "explained_variance": average(epoch_losses, "explained_variance"),
            "ratio": average(epoch_losses, "ratio"),
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std()),
            "episode_length": len(observations) / max(sum(episodes_by_kind.values()), 1),
        }
        # Per-archetype win rate, so one regressed matchup stays visible.
        for kind, count in sorted(episodes_by_kind.items()):
            if count:
                record[f"win_{kind}"] = wins_by_kind.get(kind, 0) / count
        history.append(record)
        print(
            f"it {iteration:3d} steps {len(observations):6d} "
            f"win {win_rate:.0%} aggr {hard_win_rate:.0%} "
            f"loss {record['loss']:+.3f} aux {record.get('aux', 0):.3f} "
            f"ent {record['entropy']:.2f} "
            f"| {time.perf_counter() - started:.0f}s",
            flush=True,
        )

        score = hard_win_rate - 0.001 * abs(record["loss"])
        if score > best_score:
            best_score = score
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": config.as_dict(),
                    "state_dict": policy.state_dict(),
                    "iteration": iteration,
                    "win_rate": win_rate,
                    "hard_win_rate": hard_win_rate,
                },
                out,
            )

    out = Path(args.out)
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "iterations": args.iterations,
                "parameters": policy.parameters_count(),
                "best_score": best_score,
                "history": history,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nbest score: {best_score:.4f}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
