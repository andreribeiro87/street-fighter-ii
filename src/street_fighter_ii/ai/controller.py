"""The trained policy as a game controller.

Implements the same :class:`Controller` protocol as the keyboard and the scripted
CPU, so it drops into ``LocalDriver`` unchanged and the game cannot tell the
difference.  It only ever emits an :class:`InputFrame`; it cannot read the
opponent's future input, change damage, or touch the simulation.

Cost per tick is ~91 us (encode + stack + inference + sample), which is 0.5% of
the 16.6 ms frame budget.
"""

from __future__ import annotations

from pathlib import Path

import torch

import random

from street_fighter_ii.ai.actions import mirror_mask, to_frame
from street_fighter_ii.ai.difficulty import get as difficulty_level
from street_fighter_ii.ai.observation import STACK, encode, stack
from street_fighter_ii.ai.policy import Policy, PolicyConfig
from street_fighter_ii.controllers.base import Observation
from street_fighter_ii.core.input import InputFrame
from street_fighter_ii.game.match import Match, Phase

#: Default checkpoint location, relative to the project root.
DEFAULT_CHECKPOINT = Path("models/policy.pt")


class PolicyController:
    """Plays using the trained policy.

    The controller needs the live :class:`Match` to build its observation stack,
    which the plain :class:`Controller` protocol does not provide.  It therefore
    accepts the match at construction and reads it each tick; the ``Observation``
    argument is ignored, because the policy was trained on the richer encoding.
    """

    def __init__(
        self,
        match: Match,
        player: int = 1,
        checkpoint: Path | str = DEFAULT_CHECKPOINT,
        *,
        greedy: bool = False,
        seed: int | None = None,
        difficulty: str = "medium",
    ) -> None:
        self.level = difficulty_level(difficulty)
        self._rng = random.Random(seed)
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(
                f"no policy checkpoint at {path}; run tools/train_policy.py first"
            )
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.policy = Policy(PolicyConfig.from_dict(saved["config"]))
        self.policy.load_state_dict(saved["state_dict"])
        self.policy.eval()
        self.match = match
        self.player = player
        self.greedy = greedy
        if seed is not None:
            torch.manual_seed(seed)
        self.history: list[list[float]] = []
        self._held: InputFrame | None = None
        self._hold_left = 0

    def choose_input(self, observation: Observation) -> InputFrame:
        """Next input frame.  ``observation`` is unused; see the class docstring."""
        match = self.match
        if match.phase is not Phase.FIGHTING:
            # Outside the fighting phase the simulation ignores input, and an
            # attack during the victory pose raises an illegal transition.
            self.history.clear()
            self._held = None
            self._hold_left = 0
            return InputFrame(0)

        # Pass the player index: the policy was trained with the learner at
        # index 0, so playing as player 1 needs a mirrored view.
        self.history.append(encode(match, player=self.player))
        if len(self.history) > STACK:
            del self.history[0]
        # Hold each decision for the level's cadence (trained ACTION_REPEAT
        # on hard, longer on easy); resampling every tick is what made the
        # deployed agent flicker and restart its walk animation.
        if self._held is not None and self._hold_left > 0:
            self._hold_left -= 1
            return self._held
        if self.level.pause and self._rng.random() < self.level.pause:
            frame = InputFrame(0)  # hesitation: a beat of doing nothing
        else:
            action = self.policy.act(
                stack(self.history), greedy=self.greedy, temperature=self.level.temperature
            )
            frame = to_frame(action)
            if self.player == 1:
                frame = InputFrame(mirror_mask(frame.mask))
        self._held = frame
        self._hold_left = self.level.repeat - 1
        return frame

    def reset(self) -> None:
        self.history.clear()
        self._held = None
        self._hold_left = 0
