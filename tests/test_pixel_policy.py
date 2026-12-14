"""Pixel-policy contract checks.

These cover the parts that must not drift: the frame layout, the CNN's input
shape, and the fact that the deployed model does not depend on the training-only
state head.  The rendering tests need pygame and skip cleanly without it.
"""

from __future__ import annotations

import unittest
from typing import Any

from street_fighter_ii.ai.actions import N_ACTIONS

# Bound unconditionally so type checkers see past the skip guard below; the
# tests only run when HAS_TORCH.
np: Any = None
torch: Any = None
PixelPolicy: Any = None
PixelPolicyConfig: Any = None
PixelPolicyWithState: Any = None
CHANNELS: Any = None
FRAME_SIZE: Any = None
HEIGHT: Any = None
OBS_SIZE: Any = None
STACK: Any = None
WIDTH: Any = None
stack_frames: Any = None
to_tensor: Any = None

try:
    import numpy as np
    import torch

    from street_fighter_ii.ai.pixel_policy import (
        PixelPolicy,
        PixelPolicyConfig,
        PixelPolicyWithState,
    )
    from street_fighter_ii.ai.pixels import (
        CHANNELS,
        FRAME_SIZE,
        HEIGHT,
        OBS_SIZE,
        STACK,
        WIDTH,
        stack_frames,
        to_tensor,
    )

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class FrameLayoutTestCase(unittest.TestCase):
    def test_layout_constants(self) -> None:
        self.assertEqual((WIDTH, HEIGHT), (96, 56))
        self.assertEqual(CHANNELS, 3)
        self.assertEqual(STACK, 4)
        self.assertEqual(FRAME_SIZE, WIDTH * HEIGHT * CHANNELS)
        self.assertEqual(OBS_SIZE, FRAME_SIZE * STACK)

    def test_stack_pads_short_history(self) -> None:
        frame = np.zeros(FRAME_SIZE, dtype=np.uint8)
        flat = stack_frames([frame])
        self.assertEqual(flat.shape, (OBS_SIZE,))
        self.assertEqual(flat.dtype, np.uint8)

    def test_stack_keeps_newest_frames(self) -> None:
        frames = [np.full(FRAME_SIZE, index, dtype=np.uint8) for index in range(6)]
        flat = stack_frames(frames)
        self.assertEqual(flat[-FRAME_SIZE:].max(), 5)
        self.assertEqual(flat[:FRAME_SIZE].max(), 2)

    def test_to_tensor_shape_and_range(self) -> None:
        observation = np.full(OBS_SIZE, 255, dtype=np.uint8)
        tensor = to_tensor(observation)
        self.assertEqual(tuple(tensor.shape), (1, CHANNELS * STACK, HEIGHT, WIDTH))
        self.assertAlmostEqual(float(tensor.max()), 1.0, places=5)
        self.assertAlmostEqual(float(tensor.min()), 1.0, places=5)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class PixelPolicyTestCase(unittest.TestCase):
    def test_forward_shapes(self) -> None:
        policy = PixelPolicy()
        frames = torch.randn(2, 12, HEIGHT, WIDTH)
        logits, value = policy(frames)
        self.assertEqual(tuple(logits.shape), (2, N_ACTIONS))
        self.assertEqual(tuple(value.shape), (2,))

    def test_act_returns_a_valid_action(self) -> None:
        policy = PixelPolicy()
        observation = np.zeros(OBS_SIZE, dtype=np.uint8)
        for _ in range(20):
            self.assertIn(policy.act(observation), range(N_ACTIONS))

    def test_state_head_is_training_only(self) -> None:
        """The deployed model must not need the auxiliary head."""
        policy = PixelPolicyWithState()
        self.assertGreater(policy.parameters_count(), policy.inference_parameters())
        logits, _value, state = policy.forward_with_state(torch.randn(2, 12, HEIGHT, WIDTH))
        # The head predicts the *current* observation width; it used to be
        # hardcoded to 65 and silently broke retraining when the observation
        # grew to 67.
        from street_fighter_ii.ai.observation import OBS_DIM

        self.assertEqual(tuple(state.shape), (2, OBS_DIM))
        self.assertEqual(tuple(logits.shape), (2, N_ACTIONS))

    def test_features_respond_to_input(self) -> None:
        """The CNN must not collapse to a constant.

        An earlier version used global average pooling and produced a feature
        vector constant to within 0.0001 across different frames, which made the
        policy blind.  This guards against that regression.
        """
        policy = PixelPolicy()
        policy.eval()
        first = policy.features(torch.zeros(1, 12, HEIGHT, WIDTH))
        second = policy.features(torch.ones(1, 12, HEIGHT, WIDTH))
        self.assertGreater(float((first - second).abs().max()), 1e-4)

    def test_config_round_trips(self) -> None:
        config = PixelPolicyConfig(hidden=128)
        self.assertEqual(PixelPolicyConfig.from_dict(config.as_dict()), config)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class RenderTestCase(unittest.TestCase):
    def test_grabber_renders_a_frame(self) -> None:
        from street_fighter_ii.ai.pixels import FrameGrabber
        from street_fighter_ii.game.match import Match

        grabber = FrameGrabber()
        try:
            match = Match(grabber.characters["ryu"], grabber.characters["ken"], seed=0)
            frame = grabber.grab(match)
            self.assertEqual(frame.shape, (FRAME_SIZE,))
            self.assertEqual(frame.dtype, np.uint8)
            # A real frame is not blank: the stage and HUD have colour.
            self.assertGreater(int(frame.max()), 0)
        finally:
            grabber.close()


if __name__ == "__main__":
    unittest.main()
