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
import torch.nn.functional as F
from torch import Tensor, nn

from street_fighter_ii.ai.actions import N_ACTIONS
from street_fighter_ii.ai.observation import OBS_DIM, STACK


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
    def act(self, observation: list[float], *, greedy: bool = False) -> int:
        """Single-observation action selection, for inference in the game."""
        tensor = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
        logits, _ = self.forward(tensor)
        if greedy:
            return int(logits.argmax(dim=-1))
        return int(torch.distributions.Categorical(logits=logits).sample())

    def parameters_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def ppo_losses(
    logits: Tensor,
    values: Tensor,
    actions: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    returns: Tensor,
    clip: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.02,
) -> tuple[Tensor, dict[str, float]]:
    """PPO actor + critic loss with an entropy bonus."""
    log_probs = F.log_softmax(logits, dim=-1)
    chosen = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp(chosen - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages
    actor_loss = -torch.min(unclipped, clipped).mean()
    critic_loss = F.mse_loss(values, returns)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
    total = actor_loss + value_coef * critic_loss - entropy_coef * entropy
    return total, {
        "loss": total.item(),
        "actor": actor_loss.item(),
        "critic": critic_loss.item(),
        "entropy": entropy.item(),
    }
