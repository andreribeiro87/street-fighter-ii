"""Rendering the match to frames the pixel policy can see.

The pixel policy must not read the simulation.  It sees exactly what a player
sees: the last few rendered frames.  This module is the bridge -- it owns a
headless pygame engine, renders the real :class:`MatchRenderer` output into an
offscreen surface, and hands back a downscaled RGB frame.

Why downscale
-------------
The logical canvas is 384x224.  Four frames of that at 3 channels is 1,032,192
floats per observation, which is both slow to move between processes and far
more resolution than the game needs: the fighters are ~40x90 pixels and the
stage is static.  Halving twice (to 96x56) keeps the silhouettes readable and
cuts the payload 16x.  The scale is a constant so the model and the trainer
cannot disagree about it.

Why not read the match directly
-------------------------------
Because that is the whole point of this model.  Everything it knows must come
through the pixels, so a bug in the renderer is a bug the agent has to cope
with, exactly as a human would.
"""

from __future__ import annotations

import os

import numpy as np

#: Frames of history the policy consumes.
STACK = 4

#: Logical canvas size, matching ``game/rules.py``.
FRAME_WIDTH = 384
FRAME_HEIGHT = 224

#: Downscale factor applied to each axis.  4 gives 96x56.
DOWNSCALE = 4

#: Size of one frame as the policy sees it.
WIDTH = FRAME_WIDTH // DOWNSCALE
HEIGHT = FRAME_HEIGHT // DOWNSCALE

#: Channels per frame (RGB).
CHANNELS = 3

#: Floats in one frame.
FRAME_SIZE = WIDTH * HEIGHT * CHANNELS

#: Floats in a full observation stack.
OBS_SIZE = FRAME_SIZE * STACK


class FrameGrabber:
    """Renders a match to downscaled RGB frames.

    Owns a headless pygame engine.  ``SDL_VIDEODRIVER=dummy`` must be set before
    pygame initialises, so it is set here rather than left to the caller.
    """

    def __init__(self) -> None:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        from street_fighter_ii.engine.pygame_engine import PygameEngine
        from street_fighter_ii.game.assets import AssetCatalogue
        from street_fighter_ii.game.render import MatchRenderer

        self._pygame = pygame
        engine = PygameEngine()
        engine.open("pixel-policy", FRAME_WIDTH, FRAME_HEIGHT, 1)
        assets = AssetCatalogue(engine)
        self.characters = assets.load()
        self.engine = engine
        self.renderer = MatchRenderer(engine, assets)

    def grab(self, match) -> np.ndarray:
        """Render ``match`` and return one downscaled RGB frame as uint8.

        Returns a numpy array, not a Python list.  Converting 16,128 values to a
        list of floats costs 1,679 us per tick -- seven times the cost of the
        convolution itself -- and was the single largest cost in training.
        Keeping the frame as uint8 and normalising on the tensor side removes it.
        """
        pygame = self._pygame
        self.renderer.render(match)
        assert self.engine is not None
        buffer = self.engine._buffer
        assert buffer is not None
        small = pygame.transform.smoothscale(buffer, (WIDTH, HEIGHT))
        raw = pygame.image.tobytes(small, "RGB")
        return np.frombuffer(raw, dtype=np.uint8)

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None


def stack_frames(frames: list[np.ndarray]) -> np.ndarray:
    """Flatten the most recent :data:`STACK` frames, oldest first.

    Short input is left-padded with black frames, so the policy always sees a
    fixed-width window -- including on the first tick of a round.  Returns a
    uint8 array of length :data:`OBS_SIZE`.
    """
    window = frames[-STACK:]
    padding = [np.zeros(FRAME_SIZE, dtype=np.uint8) for _ in range(STACK - len(window))]
    return np.concatenate(padding + window)


def to_tensor(observation: np.ndarray):
    """uint8 frame stack -> (1, channels*stack, height, width) float tensor."""
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(observation)).float().div_(255.0)
    return tensor.reshape(1, CHANNELS * STACK, HEIGHT, WIDTH)


class PixelSource:
    """The last :data:`STACK` rendered frames, as the learner's observation.

    Implements the same ``ObservationSource`` protocol as ``StateSource`` in
    ``env.py``, so ``DuelEnv`` serves both policies.  There is no circular
    import because this module never imports the environment -- the protocol is
    structural.
    """

    def __init__(self, grabber: FrameGrabber | None = None) -> None:
        self.grabber = grabber or FrameGrabber()
        self.history: list = []
        #: Every frame grabbed since reset, one per tick.  Rollouts need the
        #: per-tick stream to rebuild decision stacks after action repeat:
        #: one decision now spans ACTION_REPEAT ticks, so recording one frame
        #: per decision would make training stacks 4 ticks apart while
        #: deployment stacks consecutive ticks.
        self.tick_frames: list = []

    def reset(self, match) -> None:
        first = self.grabber.grab(match)
        self.history = [first]
        self.tick_frames = [first]

    def advance(self, match) -> None:
        frame = self.grabber.grab(match)
        self.history.append(frame)
        del self.history[:-STACK]
        self.tick_frames.append(frame)

    def current(self):
        return stack_frames(self.history)

    def close(self) -> None:
        self.grabber.close()
