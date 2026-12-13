"""A policy that plays from pixels.

Same actor-critic shape as :mod:`street_fighter_ii.ai.policy`, but the input is
the last four rendered frames rather than a hand-built state vector.  The trunk
is a small CNN instead of an MLP.

Why a CNN and not a transformer
-------------------------------
The observation is four 96x56 RGB frames.  The CNN below costs ~700 us per tick
end to end (render + encode + forward) and 463k inference parameters, which is
4% of the 16.6 ms frame budget; a transformer over image patches would need
positional encodings, far more parameters, and more data than this game can
generate.  The stage is static and the fighters are large, so translation
invariance is a help, not a limitation.

Why the frames are stacked in the channel dimension
---------------------------------------------------
Four frames x 3 channels = 12 input channels.  Stacking on the channel axis lets
the first convolution see motion directly (a fighter moving right produces a
different 12-channel pattern than one standing still), which is the whole reason
for keeping history.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from street_fighter_ii.ai.actions import N_ACTIONS
from street_fighter_ii.ai.pixels import CHANNELS, HEIGHT, STACK, WIDTH


@dataclass(frozen=True, slots=True)
class PixelPolicyConfig:
    width: int = WIDTH
    height: int = HEIGHT
    stack: int = STACK
    channels: int = CHANNELS
    hidden: int = 256
    n_actions: int = N_ACTIONS

    @property
    def in_channels(self) -> int:
        return self.channels * self.stack

    def as_dict(self) -> dict[str, int]:
        return {
            "width": self.width,
            "height": self.height,
            "stack": self.stack,
            "channels": self.channels,
            "hidden": self.hidden,
            "n_actions": self.n_actions,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PixelPolicyConfig:
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in fields})


class PixelPolicy(nn.Module):
    """CNN actor-critic over a stack of rendered frames."""

    def __init__(self, config: PixelPolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config or PixelPolicyConfig()
        width = self.config.hidden
        # BatchNorm after every convolution.  Without it the ReLU stack died:
        # measured on a trained checkpoint, only 10% of conv2 and 8% of conv3
        # units were active, and the pooled feature vector was constant to
        # within 0.0035 across completely different frames -- the policy was
        # blind and its entropy stayed at the uniform value.
        self.features = nn.Sequential(
            nn.Conv2d(self.config.in_channels, 32, 5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # Keep a coarse spatial grid instead of averaging the whole map.
            # Global average pooling discards *where* things are, which is the
            # one thing this task needs: the agent has to know whether the
            # opponent is on its left or its right.  Measured with pooling, the
            # feature vector was constant to within 0.0001 across different
            # frames.  A 4x6 grid keeps the layout at 1/4 the parameters of a
            # full flatten.
            nn.AdaptiveAvgPool2d((4, 6)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 6, width),
            nn.ReLU(inplace=True),
        )
        self.actor = nn.Linear(width, self.config.n_actions)
        self.critic = nn.Linear(width, 1)

    def _heads(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Actor and critic outputs from trunk features."""
        return self.actor(features), self.critic(features).squeeze(-1)

    def forward(self, frames: Tensor) -> tuple[Tensor, Tensor]:
        """frames: (B, stack*channels, height, width) -> (logits, value)."""
        return self._heads(self.features(frames))

    @torch.no_grad()
    def act(self, observation, *, greedy: bool = False, temperature: float = 1.0) -> int:
        """Single-observation action selection, for inference in the game.

        ``observation`` is the uint8 frame stack from
        :func:`street_fighter_ii.ai.pixels.stack_frames`.
        ``temperature`` > 1 flattens sampling (difficulty handicap).
        """
        from street_fighter_ii.ai.pixels import to_tensor

        device = next(self.parameters()).device
        logits, _ = self.forward(to_tensor(observation).to(device))
        if greedy:
            return int(logits.argmax(dim=-1))
        if temperature != 1.0:
            logits = logits / temperature
        return int(torch.distributions.Categorical(logits=logits).sample())

    def parameters_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class PixelPolicyWithState(PixelPolicy):
    """Pixel policy with a training-only head that predicts the game state.

    Why this exists
    ---------------
    Training the CNN from the RL signal alone was far too slow: after 20
    iterations the actor was still at the uniform distribution (entropy 2.75 of
    a possible 2.77) because the reward is sparse and the vision has to be
    learned at the same time.  The state-vector policy reached the same point in
    a fraction of the time, because its input already *was* the game state.

    This head supplies that signal as privileged information: during training it
    predicts the state vector from the image, which forces the CNN to learn to
    see the fighters, the health bars and the timer.  **It is dropped at
    inference**, so the deployed agent still sees nothing but pixels -- the state
    is a teacher, not a crutch.

    ``state_dim`` defaults to the *current* observation width.  It used to be
    hardcoded to 65, which silently broke retraining once the observation grew
    to 67: the environment emitted 67-float labels and the head predicted 65, so
    the auxiliary loss raised a shape error.  The shipped checkpoint still has a
    65-wide head (it was trained before the change) and loads fine, because the
    head is never used at inference.
    """

    def __init__(
        self, config: PixelPolicyConfig | None = None, state_dim: int | None = None
    ) -> None:
        from street_fighter_ii.ai.observation import OBS_DIM

        state_dim = OBS_DIM if state_dim is None else state_dim
        super().__init__(config)
        self.state_head = nn.Linear(self.config.hidden, state_dim)
        self.state_dim = state_dim

    def forward_with_state(self, frames: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """frames -> (logits, value, predicted state).

        Adds the auxiliary head on top of :meth:`forward` instead of repeating
        the convolution stack.
        """
        features = self.features(frames)
        logits, value = self._heads(features)
        return logits, value, self.state_head(features)

    def inference_parameters(self) -> int:
        """Parameter count with the training-only head removed."""
        return self.parameters_count() - sum(p.numel() for p in self.state_head.parameters())


def load_pixel_policy(checkpoint: dict) -> PixelPolicyWithState:
    """Rebuild a pixel policy from a saved checkpoint.

    The auxiliary head's width is read from the checkpoint rather than assumed:
    it is a training-only artifact, and checkpoints saved before the observation
    grew from 65 to 67 floats still carry a 65-wide head.  Constructing with the
    current default would fail to load them for no reason, since the head is
    never used at inference.
    """
    config = PixelPolicyConfig.from_dict(checkpoint["config"])
    state_dict = checkpoint["state_dict"]
    state_dim = int(state_dict["state_head.weight"].shape[0])
    policy = PixelPolicyWithState(config, state_dim=state_dim)
    policy.load_state_dict(state_dict)
    return policy
