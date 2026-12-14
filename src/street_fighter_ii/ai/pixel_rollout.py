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
from multiprocessing.pool import Pool

import numpy as np
import torch

from street_fighter_ii.ai.actions import ACTION_REPEAT, mirror_mask, to_frame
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
    #: One per tick (``frames`` rows), aligned with the per-tick frame stream.
    states: object = None
    #: One per decision (``actions`` rows): the state the decision ended in.
    decision_states: object = None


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


def _make_opponent(kind: str, seed: int, player: int = 1):
    if kind == "self":
        policy = _WORKER_POLICY
        assert policy is not None
        history: list[np.ndarray] = []
        grabber = None
        held_frame: InputFrame | None = None
        held_left = 0

        def opponent(match):
            nonlocal grabber, held_frame, held_left
            if grabber is None:
                from street_fighter_ii.ai.pixels import FrameGrabber

                grabber = FrameGrabber()
            history.append(grabber.grab(match))
            if len(history) > STACK:
                del history[0]
            if match.phase.value != "fighting":
                held_frame = None
                held_left = 0
                return InputFrame(0)
            if held_frame is not None and held_left > 0:
                held_left -= 1
                return held_frame
            frame = to_frame(policy.act(stack_frames(history), greedy=True))
            if player == 1:
                frame = InputFrame(mirror_mask(frame.mask))
            held_frame = frame
            held_left = ACTION_REPEAT - 1
            return frame

        return opponent
    return scripted_opponent(kind, seed=seed, player=player)


def play_episode(task: tuple[str, int, int, int]) -> PixelEpisode:
    """Play one episode.  ``task`` is (kind, seed, opponent seed, player)."""
    kind, seed, opponent_seed, player = task
    opponent = _make_opponent(kind, opponent_seed, player=1 - player)
    source = PixelSource()
    env = DuelEnv(seed=seed, opponent=opponent, player=player, source=source)
    observation = env.observe()

    import numpy as np

    from street_fighter_ii.ai.pixels import FRAME_SIZE

    actions: list[int] = []
    rewards: list[float] = []
    dones: list[bool] = []
    log_probs: list[float] = []
    states: list = []
    tick_states: list = []

    done = False
    won = False
    policy = _WORKER_POLICY
    assert policy is not None
    try:
        while not done:
            with torch.no_grad():
                logits, _ = policy(to_tensor(observation))
                distribution = torch.distributions.Categorical(logits=logits)
                action = distribution.sample()
                log_prob = distribution.log_prob(action)
            step = env.step(int(action))
            actions.append(int(action))
            rewards.append(step.reward)
            dones.append(step.done)
            log_probs.append(float(log_prob))
            states.append(step.state)
            tick_states.extend(step.tick_states)
            observation = step.observation
            done = step.done
            won = step.won
    finally:
        env.close()

    # Per-tick frames from the source (one per substep, matching tick_states);
    # trainer slices decision stacks out of this stream at 4-tick stride.
    frames = list(source.tick_frames)
    frame_array = np.stack(frames) if frames else np.zeros((0, FRAME_SIZE), dtype=np.uint8)
    return PixelEpisode(
        frames=frame_array,
        actions=actions,
        rewards=rewards,
        dones=dones,
        log_probs=log_probs,
        won=won,
        kind=kind,
        states=np.stack(tick_states[: len(frames)])
        if tick_states
        else np.zeros((0, 65), dtype=np.float32),
        decision_states=np.stack(states) if states else np.zeros((0, 65), dtype=np.float32),
    )


def make_pool(workers: int, policy: PixelPolicy) -> Pool:
    """Create a pool whose workers already hold the current policy."""
    return Pool(
        workers,
        initializer=_init_worker,
        initargs=(policy.config.as_dict(), policy.state_dict()),
    )


def collect_parallel(pool: Pool, tasks: list[tuple[str, int, int, int]]) -> list[PixelEpisode]:
    return pool.map(play_episode, tasks, chunksize=1)


def make_tasks(
    episodes: int,
    mix: list[tuple[str, float]],
    seed0: int,
    rng: random.Random,
) -> list[tuple[str, int, int, int]]:
    kinds: list[str] = []
    for kind, share in mix:
        kinds.extend([kind] * max(1, round(share * episodes)))
    while len(kinds) < episodes:
        kinds.append(mix[0][0])
    kinds = kinds[:episodes]
    rng.shuffle(kinds)
    # Alternate the seat like the state rollout, now that actions are
    # facing-relative and mirrored on send: the pixel env used to train only
    # as player 0, so its deployed seat-1 play inverted every direction.
    return [
        (kind, seed0 + index, seed0 + index + 50_000, index % 2)
        for index, kind in enumerate(kinds)
    ]
