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

import random

from street_fighter_ii.ai.actions import mirror_mask, to_frame
from street_fighter_ii.ai.difficulty import get as difficulty_level
from street_fighter_ii.ai.pixel_policy import load_pixel_policy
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
        difficulty: str = "medium",
    ) -> None:
        self.level = difficulty_level(difficulty)
        self._rng = random.Random(seed)
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(
                f"no pixel checkpoint at {path}; run tools/train_pixel_policy.py first"
            )
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.policy = load_pixel_policy(saved)
        # The state head is a training aid; drop it from the deployed model.
        self.policy.eval()
        self.match = match
        self.player = player
        self.greedy = greedy
        if seed is not None:
            torch.manual_seed(seed)
        self.grabber = FrameGrabber()
        self.history: list[np.ndarray] = []
        self._held: InputFrame | None = None
        self._hold_left = 0

    def choose_input(self, observation: Observation) -> InputFrame:
        """Next input frame, computed from rendered pixels only."""
        match = self.match
        if match.phase is not Phase.FIGHTING:
            self.history.clear()
            self._held = None
            self._hold_left = 0
            return InputFrame(0)

        # Grab every tick (training stacks consecutive ticks), but act only
        # every ACTION_REPEAT-th tick and mirror the mask for seat 1, exactly
        # as DuelEnv does -- the pixel env never alternated seats, so a
        # deployed seat-1 controller otherwise inverted every direction.
        self.history.append(self.grabber.grab(match))
        if len(self.history) > STACK:
            del self.history[0]
        if self._held is not None and self._hold_left > 0:
            self._hold_left -= 1
            return self._held
        if self.level.pause and self._rng.random() < self.level.pause:
            frame = InputFrame(0)
        else:
            action = self.policy.act(
                stack_frames(self.history),
                greedy=self.greedy,
                temperature=self.level.temperature,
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

    def close(self) -> None:
        self.grabber.close()
