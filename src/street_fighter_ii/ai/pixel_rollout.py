"""Parallel rollout collection for the pixel policy.

Same structure as :mod:`street_fighter_ii.ai.rollout`, with two differences that
matter:

* each worker owns a :class:`FrameGrabber`, so it renders its own episodes;
* observations are 64,512 floats instead of 260.  Sending a full stack per step
  would be 4x redundant (consecutive stacks share three of their four frames)
  and cost 2.6 GB per iteration.  Instead each worker returns the *per-tick
  frames* as a ``uint8`` array -- 27 MB for a 1,700-tick episode -- and the
  trainer rebuilds the stacks by slicing.  uint8 is exact here because the
  frames come from an 8-bit image in the first place.

``torch.set_num_threads(1)`` is mandatory here for the same reason as in the
state-vector rollout: without it every worker spawns a BLAS thread per core and
the pool ends up slower than a single process.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from multiprocessing import Pool

import torch

from street_fighter_ii.ai.actions import to_frame
from street_fighter_ii.ai.env import DuelEnv, scripted_opponent
from street_fighter_ii.ai.pixel_policy import (
    PixelPolicy,
    PixelPolicyConfig,
    PixelPolicyWithState,
)
from street_fighter_ii.ai.pixels import STACK, PixelSource, stack_frames, to_tensor
from street_fighter_ii.core.input import InputFrame

_WORKER_POLICY: PixelPolicy | None = None


@dataclass(slots=True)
class PixelEpisode:
    """One finished episode, as plain data so it pickles cheaply.

    ``frames`` holds one frame per tick (not one stack per tick).  The trainer
    rebuilds stacks from it; storing them twice over was what pushed a single
    iteration past memory.
    """

    frames: object  # numpy uint8 array, shape (ticks, FRAME_SIZE)
    actions: list[int]
    rewards: list[float]
    dones: list[bool]
    log_probs: list[float]
    won: bool
    kind: str
    #: Privileged state labels for the auxiliary head; training only.
    states: object = None


def _init_worker(config_dict: dict, state_dict: dict) -> None:
    global _WORKER_POLICY
    torch.set_num_threads(1)
    # The class must match the checkpoint exactly: the trainer saves the
    # training-only state head, and loading that into a plain PixelPolicy fails
    # with unexpected keys.  A policy without the head is also accepted, so
    # callers can hand in either.
    config = PixelPolicyConfig.from_dict(config_dict)
    if "state_head.weight" in state_dict:
        policy = PixelPolicyWithState(
            config, state_dim=int(state_dict["state_head.weight"].shape[0])
        )
    else:
        policy = PixelPolicy(config)
    policy.load_state_dict(state_dict)
    _WORKER_POLICY = policy.eval()


def _make_opponent(kind: str, seed: int):
    if kind == "self":
        policy = _WORKER_POLICY
        history: list[list[float]] = []
        grabber = None

        def opponent(match):
            nonlocal grabber
            if grabber is None:
                from street_fighter_ii.ai.pixels import FrameGrabber

                grabber = FrameGrabber()
            history.append(grabber.grab(match))
            if len(history) > STACK:
                del history[0]
            if match.phase.value != "fighting":
                return InputFrame(0)
            return to_frame(policy.act(stack_frames(history), greedy=True))

        return opponent
    return scripted_opponent(kind, seed=seed)


def play_episode(task: tuple[str, int, int]) -> PixelEpisode:
    """Play one episode.  ``task`` is (opponent kind, seed, opponent seed)."""
    kind, seed, opponent_seed = task
    opponent = _make_opponent(kind, opponent_seed)
    env = DuelEnv(seed=seed, opponent=opponent, source=PixelSource())
    observation = env.observe()

    import numpy as np

    from street_fighter_ii.ai.pixels import FRAME_SIZE

    frames: list = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[bool] = []
    log_probs: list[float] = []
    states: list = []

    done = False
    won = False
    try:
        while not done:
            with torch.no_grad():
                logits, _ = _WORKER_POLICY(to_tensor(observation))
                distribution = torch.distributions.Categorical(logits=logits)
                action = distribution.sample()
                log_prob = distribution.log_prob(action)
            step = env.step(int(action))
            # The newest frame is the tail of the stack the policy just saw.
            frames.append(observation[-FRAME_SIZE:].copy())
            actions.append(int(action))
            rewards.append(step.reward)
            dones.append(step.done)
            log_probs.append(float(log_prob))
            states.append(step.state)
            observation = step.observation
            done = step.done
            won = step.won
    finally:
        env.close()

    frame_array = np.stack(frames) if frames else np.zeros((0, FRAME_SIZE), dtype=np.uint8)
    return PixelEpisode(
        frames=frame_array,
        actions=actions,
        rewards=rewards,
        dones=dones,
        log_probs=log_probs,
        won=won,
        kind=kind,
        states=np.stack(states) if states else np.zeros((0, 65), dtype=np.float32),
    )


def make_pool(workers: int, policy: PixelPolicy) -> Pool:
    """Create a pool whose workers already hold the current policy."""
    return Pool(
        workers,
        initializer=_init_worker,
        initargs=(policy.config.as_dict(), policy.state_dict()),
    )


def collect_parallel(pool: Pool, tasks: list[tuple[str, int, int]]) -> list[PixelEpisode]:
    return pool.map(play_episode, tasks, chunksize=1)


def make_tasks(
    episodes: int,
    mix: list[tuple[str, float]],
    seed0: int,
    rng: random.Random,
) -> list[tuple[str, int, int]]:
    kinds: list[str] = []
    for kind, share in mix:
        kinds.extend([kind] * max(1, round(share * episodes)))
    while len(kinds) < episodes:
        kinds.append(mix[0][0])
    kinds = kinds[:episodes]
    rng.shuffle(kinds)
    return [(kind, seed0 + index, seed0 + index + 50_000) for index, kind in enumerate(kinds)]
