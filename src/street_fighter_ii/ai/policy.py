"""The playing policy: a small actor-critic over the observation stack.

Deliberately small.  The game state is 65 numbers per frame and the action space
is 16; a large network would memorise the training opponents instead of learning
to fight.  The default is 138,001 parameters, and inference costs 47 us per tick
(91 us for the whole controller, including encoding and stacking) -- 0.5% of the
16.6 ms frame budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from street_fighter_ii.ai.actions import N_ACTIONS
from street_fighter_ii.ai.observation import OBS_DIM, STACK
from street_fighter_ii.ai.ppo import ppo_losses


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    frame_dim: int = OBS_DIM
    stack: int = STACK
    hidden: int = 256
    layers: int = 2
    n_actions: int = N_ACTIONS

    @property
    def obs_dim(self) -> int:
        return self.frame_dim * self.stack

    def as_dict(self) -> dict[str, int]:
        return {
            "frame_dim": self.frame_dim,
            "stack": self.stack,
            "hidden": self.hidden,
            "layers": self.layers,
            "n_actions": self.n_actions,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PolicyConfig:
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in fields})


class Policy(nn.Module):
    """Actor-critic with a shared trunk.

    The trunk is an MLP over the flattened frame stack.  A transformer was tried
    for the world model and was not worth the cost here: the stack is only four
    frames and the useful signal is in the newest one.

    The actor and critic share the trunk but have separate output heads.  The
    critic is one linear layer to a scalar; the actor is one linear layer to the
    action logits, so a policy needs no softmax at inference time beyond the
    sampling step.
    """

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config or PolicyConfig()
        width = self.config.hidden
        layers: list[nn.Module] = []
        size = self.config.obs_dim
        for _ in range(self.config.layers):
            layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.GELU()]
            size = width
        self.trunk = nn.Sequential(*layers)
        self.actor = nn.Linear(width, self.config.n_actions)
        self.critic = nn.Linear(width, 1)

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        """observations: (B, obs_dim) -> (action logits, state value)."""
        features = self.trunk(observations)
        return self.actor(features), self.critic(features).squeeze(-1)

    @torch.no_grad()
    def act(
        self, observation: list[float], *, greedy: bool = False, temperature: float = 1.0
    ) -> int:
        """Single-observation action selection, for inference in the game.

        ``temperature`` > 1 flattens the distribution (difficulty handicap);
        1.0 is exactly the trained sampling.
        """
        tensor = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
        logits, _ = self.forward(tensor)
        if greedy:
            return int(logits.argmax(dim=-1))
        if temperature != 1.0:
            logits = logits / temperature
        return int(torch.distributions.Categorical(logits=logits).sample())

    def parameters_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


__all__ = ["Policy", "PolicyConfig", "ppo_losses"]
