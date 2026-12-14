"""Parallel rollout collection.

The simulation is pure Python, so it cannot be vectorised on the GPU; the only
way to get throughput is to run episodes in worker processes.  Measured: 8.3k
steps/s on one core, 62k steps/s across 12.

Each worker owns its own :class:`DuelEnv` and plays whole episodes.  The policy
is shipped to the workers as a state dict once per iteration, so the workers
never need the optimiser or the GPU.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from multiprocessing.pool import Pool

import torch

from street_fighter_ii.ai.actions import ACTION_REPEAT, mirror_mask, to_frame
from street_fighter_ii.ai.env import DuelEnv, scripted_opponent
from street_fighter_ii.ai.observation import STACK, encode, stack
from street_fighter_ii.ai.policy import Policy, PolicyConfig
from street_fighter_ii.core.input import InputFrame

#: Worker-local policy, rebuilt from the state dict each iteration.
_WORKER_POLICY: Policy | None = None
_WORKER_CONFIG: PolicyConfig | None = None


@dataclass(slots=True)
class EpisodeResult:
    """One finished episode, as plain Python so it pickles cheaply."""

    observations: list[list[float]]
    actions: list[int]
    rewards: list[float]
    dones: list[bool]
    log_probs: list[float]
    won: bool
    kind: str


def _init_worker(config_dict: dict, state_dict: dict) -> None:
    global _WORKER_POLICY, _WORKER_CONFIG
    # Each worker runs a tiny network on a single observation.  Left alone,
    # torch spawns one BLAS thread per core in every worker, so N workers fight
    # over N*cores threads and the pool ends up 7x slower than a single process
    # (measured: 2702 steps/s with 1 worker, 313 with 4).  Pinning to one thread
    # per worker is what makes the pool scale.
    torch.set_num_threads(1)
    _WORKER_CONFIG = PolicyConfig.from_dict(config_dict)
    _WORKER_POLICY = Policy(_WORKER_CONFIG)
    _WORKER_POLICY.load_state_dict(state_dict)
    _WORKER_POLICY.eval()


def _make_opponent(kind: str, seed: int, player: int = 1):
    """Opponent callable for one episode."""
    if kind == "self":
        policy = _WORKER_POLICY
        assert policy is not None
        history: list[list[float]] = []
        held_frame: InputFrame | None = None
        held_left = 0

        def opponent(match):
            nonlocal held_frame, held_left
            # Same semantics as the learner: encode from this seat (the old
            # code always encoded player 0's view), mirror the mask back to
            # absolute bits, and hold each decision ACTION_REPEAT ticks.
            history.append(encode(match, player=player))
            if len(history) > STACK:
                del history[0]
            if match.phase.value != "fighting":
                held_frame = None
                held_left = 0
                return InputFrame(0)
            if held_frame is not None and held_left > 0:
                held_left -= 1
                return held_frame
            action = policy.act(stack(history), greedy=True)
            frame = to_frame(action)
            if player == 1:
                frame = InputFrame(mirror_mask(frame.mask))
            held_frame = frame
            held_left = ACTION_REPEAT - 1
            return frame

        return opponent
    return scripted_opponent(kind, seed=seed, player=player)


def play_episode(task: tuple[str, int, int, int]) -> EpisodeResult:
    """Play one episode.  ``task`` is (kind, seed, opponent seed, player)."""
    kind, seed, opponent_seed, player = task
    opponent = _make_opponent(kind, opponent_seed, player=1 - player)
    env = DuelEnv(seed=seed, opponent=opponent, player=player)
    observation = env.observe()

    observations: list[list[float]] = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[bool] = []
    log_probs: list[float] = []

    done = False
    won = False
    policy = _WORKER_POLICY
    assert policy is not None
    while not done:
        with torch.no_grad():
            tensor = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
            logits, _ = policy(tensor)
            distribution = torch.distributions.Categorical(logits=logits)
            action = distribution.sample()
            log_prob = distribution.log_prob(action)
        step = env.step(int(action))
        observations.append(observation)
        actions.append(int(action))
        rewards.append(step.reward)
        dones.append(step.done)
        log_probs.append(float(log_prob))
        observation = step.observation
        done = step.done
        won = step.won

    return EpisodeResult(
        observations=observations,
        actions=actions,
        rewards=rewards,
        dones=dones,
        log_probs=log_probs,
        won=won,
        kind=kind,
    )


def make_pool(workers: int, policy: Policy) -> Pool:
    """Create a pool whose workers already hold the current policy.

    ``pool.apply`` would only reach one worker, so the policy is installed
    through the pool initializer instead.
    """
    return Pool(
        workers,
        initializer=_init_worker,
        initargs=(policy.config.as_dict(), policy.state_dict()),
    )


def collect_parallel(
    pool: Pool,
    tasks: list[tuple[str, int, int, int]],
) -> list[EpisodeResult]:
    """Play the tasks on the pool."""
    return pool.map(play_episode, tasks, chunksize=1)


def make_tasks(
    episodes: int,
    mix: list[tuple[str, float]],
    seed0: int,
    rng: random.Random,
) -> list[tuple[str, int, int, int]]:
    """Build the episode list from the opponent mix."""
    kinds: list[str] = []
    for kind, share in mix:
        kinds.extend([kind] * max(1, round(share * episodes)))
    while len(kinds) < episodes:
        kinds.append(mix[0][0])
    kinds = kinds[:episodes]
    rng.shuffle(kinds)
    # Alternate the seat so the policy learns both perspectives.  Training only
    # as player 0 produced an agent that won 10/10 in that seat and 0/10 in the
    # other, even with a mirrored observation, because it had never seen one.
    return [
        (kind, seed0 + index, seed0 + index + 50_000, index % 2)
        for index, kind in enumerate(kinds)
    ]
