"""The pixel policy as a game controller.

Implements the same :class:`Controller` protocol as the keyboard, the scripted
CPU and the state-vector policy.  The only difference is what it looks at: it
renders the match and feeds the resulting frames to the CNN.

This is the same path the human player's eyes take -- no simulation state is
read.  ``MatchRenderer`` draws into a headless surface, that surface is
downscaled, and the last four frames go to the network.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from street_fighter_ii.ai.actions import to_frame
from street_fighter_ii.ai.pixel_policy import PixelPolicyConfig, PixelPolicyWithState
from street_fighter_ii.ai.pixels import STACK, FrameGrabber, stack_frames
from street_fighter_ii.controllers.base import Observation
from street_fighter_ii.core.input import InputFrame
from street_fighter_ii.game.match import Match, Phase

#: Default checkpoint location, relative to the project root.
DEFAULT_CHECKPOINT = Path("models/pixel-policy.pt")


class PixelPolicyController:
    """Plays from rendered frames.

    Like :class:`PolicyController`, it needs the live match to render, so the
    match is passed at construction and the ``Observation`` argument is unused.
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
                f"no pixel checkpoint at {path}; run tools/train_pixel_policy.py first"
            )
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.policy = PixelPolicyWithState(
            PixelPolicyConfig.from_dict(saved["config"])
        )
        self.policy.load_state_dict(saved["state_dict"])
        # The state head is a training aid; drop it from the deployed model.
        self.policy.eval()
        self.match = match
        self.player = player
        self.greedy = greedy
        if seed is not None:
            torch.manual_seed(seed)
        self.grabber = FrameGrabber()
        self.history: list[np.ndarray] = []

    def choose_input(self, observation: Observation) -> InputFrame:
        """Next input frame, computed from rendered pixels only."""
        match = self.match
        if match.phase is not Phase.FIGHTING:
            self.history.clear()
            return InputFrame(0)

        self.history.append(self.grabber.grab(match))
        if len(self.history) > STACK:
            del self.history[0]
        action = self.policy.act(stack_frames(self.history), greedy=self.greedy)
        return to_frame(action)

    def reset(self) -> None:
        self.history.clear()

    def close(self) -> None:
        self.grabber.close()
