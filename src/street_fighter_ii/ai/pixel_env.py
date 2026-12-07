"""Self-play environment where the observation is rendered pixels.

Same rules, same rewards, same opponents as :mod:`street_fighter_ii.ai.env`; the
only difference is that the agent sees the last four rendered frames instead of
the 65-float state vector.  That difference is the point: this agent has to
learn to find the fighters, read the health bars and notice an incoming attack
from the image alone.

Rendering costs ~153 us per tick, so an episode is roughly 2.5x slower than the
state-vector environment.  That is the price of the pixel input and it is why
this model is trained for fewer iterations.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from street_fighter_ii.ai.actions import to_frame
from street_fighter_ii.ai.observation import encode
from street_fighter_ii.ai.pixels import STACK, FrameGrabber, stack_frames
from street_fighter_ii.core.input import InputFrame, sanitize_mask
from street_fighter_ii.game.match import Match, Phase

#: Legal raw masks, for the random opponent.
LEGAL_MASKS: tuple[int, ...] = tuple(
    mask for mask in range(1 << 10) if sanitize_mask(mask) == mask
)

#: Hard cap on an episode.  A best-of-three can need 18,720 ticks; a smaller cap
#: truncates real matches and shows up as "won rounds but lost the match".
MAX_TICKS = 20_000

#: Cost per tick, so stalling is worse than engaging.
TIME_PENALTY = 0.0002

#: Multiplier on the damage term, so one clean hit outweighs the time penalty.
DAMAGE_SCALE = 10.0

#: Terminal reward.  Winning must be worth more than any amount of trading.
WIN_BONUS = 5.0

#: Reward for a successful block: makes guarding discoverable, not dominant.
BLOCK_REWARD = 0.02


@dataclass(slots=True)
class PixelStep:
    observation: np.ndarray
    reward: float
    done: bool
    won: bool
    #: The 65-float state vector, used only as an auxiliary training target.
    #: Never an input; see ``PixelPolicyWithState``.
    state: np.ndarray | None = None


class PixelDuelEnv:
    """Player 0 is the learner; player 1 is an opponent policy."""

    def __init__(self, seed: int = 0, opponent=None, grabber: FrameGrabber | None = None) -> None:
        self.grabber = grabber or FrameGrabber()
        self.characters = self.grabber.characters
        self.seed = seed
        self.random = random.Random(seed)
        self.opponent = opponent
        self.match: Match | None = None
        self.history: list = []
        self.ticks = 0
        self._previous_health = (0, 0)
        self.reset()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed = seed
            self.random = random.Random(seed)
        self.match = Match(self.characters["ryu"], self.characters["ken"], seed=self.seed)
        self.history = [self.grabber.grab(self.match)]
        self.ticks = 0
        self._previous_health = (
            self.match.fighters[0].health.current,
            self.match.fighters[1].health.current,
        )
        return stack_frames(self.history)

    def observe(self) -> np.ndarray:
        return stack_frames(self.history)

    def step(self, action: int) -> PixelStep:
        match = self.match
        assert match is not None

        first = to_frame(action) if match.phase is Phase.FIGHTING else InputFrame(0)
        second = self._opponent_input()
        match.step(first, second)
        self.ticks += 1

        current = self.grabber.grab(match)
        self.history.append(current)
        if len(self.history) > STACK:
            del self.history[0]

        reward, done, won = self._reward()
        state = np.asarray(encode(match), dtype=np.float32)
        return PixelStep(stack_frames(self.history), reward, done, won, state)

    def _opponent_input(self) -> InputFrame:
        if self.opponent is None:
            return InputFrame(self.random.choice(LEGAL_MASKS))
        return self.opponent(self.match)

    def _reward(self) -> tuple[float, bool, bool]:
        match = self.match
        assert match is not None
        health = (match.fighters[0].health.current, match.fighters[1].health.current)
        dealt = max(0, self._previous_health[1] - health[1])
        taken = max(0, self._previous_health[0] - health[0])
        self._previous_health = health

        blocked = 0.0
        if match.fighters[0].last_blocked and taken == 0:
            blocked = BLOCK_REWARD
        reward = DAMAGE_SCALE * (dealt - 0.8 * taken) / 160.0 + blocked - TIME_PENALTY

        done = match.phase is Phase.MATCH_OVER or self.ticks >= MAX_TICKS
        won = match.winner == 0
        if done:
            reward += WIN_BONUS if won else -WIN_BONUS
        return reward, done, won

    def close(self) -> None:
        self.grabber.close()
