"""PPO loss and advantage estimation, shared by both policies.

These lived in two places and had drifted: the state trainer used Monte-Carlo
returns while the pixel trainer used GAE, and the two ``ppo_losses`` bodies were
not identical.  GAE is the better estimator -- MC returns here are dominated by
the +-5 terminal bonus, which leaves almost no per-action credit (measured std
1.14 with min/max exactly -5/+5) -- so it is the one kept.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def generalized_advantages(
    rewards: Tensor,
    values: Tensor,
    dones: Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[Tensor, Tensor]:
    """GAE(lambda) advantages and the returns they imply.

    Bootstraps from the critic at every step, so credit for an action is visible
    long before the episode ends -- unlike Monte-Carlo returns, which in this
    game are almost entirely the terminal bonus.
    """
    ticks = len(rewards)
    advantages = torch.zeros(ticks, device=rewards.device)
    running = 0.0
    for index in range(ticks - 1, -1, -1):
        if dones[index]:
            next_value = 0.0
            running = 0.0
        else:
            next_value = float(values[index + 1]) if index + 1 < ticks else 0.0
        delta = float(rewards[index]) + gamma * next_value - float(values[index])
        running = delta + gamma * lam * running
        advantages[index] = running
    return advantages, advantages + values


def ppo_losses(
    logits: Tensor,
    values: Tensor,
    actions: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    returns: Tensor,
    clip: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.004,
) -> tuple[Tensor, dict[str, float]]:
    """PPO actor + critic loss with an entropy bonus.

    The entropy coefficient is small because the action space is small: at 0.02
    the pixel actor stayed at the uniform distribution for 20 iterations
    (entropy 2.75 of a possible 2.77) while the critic learned normally.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    chosen = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp(chosen - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages
    actor_loss = -torch.min(unclipped, clipped).mean()
    critic_loss = F.mse_loss(values, returns)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
    total = actor_loss + value_coef * critic_loss - entropy_coef * entropy

    # Diagnostics that say whether the update was healthy rather than merely
    # large: a high KL means the step moved the policy too far, the clip
    # fraction says how often the guard bound, and explained variance says
    # whether the critic beats predicting the mean.
    with torch.no_grad():
        variance = returns.var()
        explained = (
            1.0 - F.mse_loss(values, returns) / variance
            if variance > 0
            else values.new(0)
        )
    return total, {
        "loss": total.item(),
        "actor": actor_loss.item(),
        "critic": critic_loss.item(),
        "entropy": entropy.item(),
        "approx_kl": (old_log_probs - chosen).mean().item(),
        "clip_fraction": ((ratio - 1.0).abs() > clip).float().mean().item(),
        "explained_variance": explained.item(),
        "ratio": ratio.mean().item(),
    }
