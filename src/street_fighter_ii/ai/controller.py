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

from street_fighter_ii.ai.actions import to_frame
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
    ) -> None:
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

    def choose_input(self, observation: Observation) -> InputFrame:
        """Next input frame.  ``observation`` is unused; see the class docstring."""
        match = self.match
        if match.phase is not Phase.FIGHTING:
            # Outside the fighting phase the simulation ignores input, and an
            # attack during the victory pose raises an illegal transition.
            self.history.clear()
            return InputFrame(0)

        # Pass the player index: the policy was trained with the learner at
        # index 0, so playing as player 1 needs a mirrored view.
        self.history.append(encode(match, player=self.player))
        if len(self.history) > STACK:
            del self.history[0]
        action = self.policy.act(stack(self.history), greedy=self.greedy)
        return to_frame(action)

    def reset(self) -> None:
        self.history.clear()
