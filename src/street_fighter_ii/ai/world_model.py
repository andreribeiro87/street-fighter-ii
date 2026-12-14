"""The world model: an action-conditioned JEPA over fight state.

Architecture
------------
A small transformer encoder turns a stack of observation frames into a latent
``z_t``; a one-layer predictor consumes ``z_t`` plus both players' actions and
predicts ``z_{t+1}``.  Nothing is reconstructed -- the loss is in latent space.

Why an inverse-dynamics head
----------------------------
Pure JEPA on this data collapses to *slow features*: the encoder learns to
predict the next latent almost perfectly by ignoring everything that changes
quickly, and the prediction loss ends up barely better than "assume nothing
changed".  Measured on 102k transitions, a 517k-parameter pure-JEPA model
reached 0.84-0.91x the persistence baseline, and a linear probe could only
recover true state at MSE 0.0252 -- and that number never improved with more
epochs.

Adding a head that predicts the action from ``(z_t, z_{t+1})`` fixes it: the
latent must now retain whatever distinguishes one action's outcome from
another's, which is exactly the information planning needs.  The same probe
dropped to MSE 0.0078, a 3.2x improvement, for 16k extra parameters.  A decoder
head (0.0266) and a state-probe head (0.0265) were both tried and did not help,
so they are not here.

The inverse head is training-only.  It is dropped at inference, which is why the
inference parameter count is lower than the training count.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from street_fighter_ii.ai.actions import N_ACTIONS
from street_fighter_ii.ai.observation import OBS_DIM, STACK


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Everything needed to rebuild a checkpoint.

    ``frame_dim`` is one observation frame; ``stack`` is how many frames the
    encoder consumes.  The encoder embeds each frame separately, so the
    tokenizer is ``frame_dim -> d_model`` rather than ``stack * frame_dim``.
    """

    frame_dim: int = OBS_DIM
    stack: int = STACK
    d_model: int = 128
    n_heads: int = 4
    encoder_layers: int = 2
    encoder_ffn: int = 256
    predictor_layers: int = 1
    predictor_ffn: int = 256
    n_actions: int = N_ACTIONS
    sigreg_lambda: float = 1.0
    inverse_weight: float = 0.5

    @property
    def obs_dim(self) -> int:
        """Flattened width of one stacked observation."""
        return self.frame_dim * self.stack

    def as_dict(self) -> dict[str, int | float]:
        return {
            "frame_dim": self.frame_dim,
            "stack": self.stack,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "encoder_layers": self.encoder_layers,
            "encoder_ffn": self.encoder_ffn,
            "predictor_layers": self.predictor_layers,
            "predictor_ffn": self.predictor_ffn,
            "n_actions": self.n_actions,
            "sigreg_lambda": self.sigreg_lambda,
            "inverse_weight": self.inverse_weight,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in fields})


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regulariser (Balestriero & LeCun, 2025).

    Compares the empirical characteristic function of the latents against the
    characteristic function of N(0, I) over random 1-D projections.  This is the
    anti-collapse term from LeJEPA/LeWorldModel, and it is what keeps the latent
    spread out instead of collapsing to a constant.
    """

    t: Tensor
    phi: Tensor
    weights: Tensor

    def __init__(self, t_max: float = 3.0, n_points: int = 17, n_slices: int = 256):
        super().__init__()
        t = torch.linspace(0.0, t_max, n_points)
        step = t_max / (n_points - 1)
        weights = torch.full((n_points,), 2 * step)
        weights[[0, -1]] = step
        window = torch.exp(-t.square() / 2.0)
        self.n_slices = n_slices
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, z: Tensor) -> Tensor:
        """z: (B, D) -> scalar loss."""
        projection = torch.randn(z.size(-1), self.n_slices, device=z.device, dtype=z.dtype)
        projection = projection / projection.norm(p=2, dim=0, keepdim=True)
        projected = z @ projection  # (B, S)
        scaled = projected.unsqueeze(-1) * self.t  # (B, S, K)
        error = (scaled.cos().mean(0) - self.phi).square() + scaled.sin().mean(0).square()
        return ((error @ self.weights) * z.size(0)).mean()


class Encoder(nn.Module):
    """Frame stack -> latent.  One token per frame, read out at the last one."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        self.tokenizer = nn.Linear(config.frame_dim, d)
        self.position = nn.Parameter(torch.randn(1, config.stack, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.n_heads,
            dim_feedforward=config.encoder_ffn,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=config.encoder_layers, enable_nested_tensor=False
        )
        self.project = nn.Linear(d, d)

    def forward(self, frames: Tensor) -> Tensor:
        """frames: (B, stack, frame_dim) -> (B, d)."""
        tokens = self.tokenizer(frames) + self.position[:, : frames.size(1)]
        return self.project(self.transformer(tokens)[:, -1])


class Predictor(nn.Module):
    """(z_t, a_p1, a_p2) -> z_{t+1}."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        self.action_embedding = nn.Embedding(config.n_actions, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.n_heads,
            dim_feedforward=config.predictor_ffn,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=config.predictor_layers, enable_nested_tensor=False
        )
        self.project = nn.Linear(d, d)

    def forward(self, z: Tensor, actions: Tensor) -> Tensor:
        """z: (B, d); actions: (B, 2) -> (B, d)."""
        combined = z + self.action_embedding(actions).sum(dim=1)
        return self.project(self.transformer(combined.unsqueeze(1))[:, 0])


class InverseHead(nn.Module):
    """(z_t, z_{t+1}) -> the action that caused the transition.

    Training-only.  Its job is to stop the latent from discarding
    action-relevant state; see the module docstring.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Linear(2 * config.d_model, config.n_actions)

    def forward(self, z: Tensor, z_next: Tensor) -> Tensor:
        return self.net(torch.cat([z, z_next], dim=-1))


class WorldModel(nn.Module):
    """Encoder + predictor + training-only inverse head."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.encoder = Encoder(self.config)
        self.predictor = Predictor(self.config)
        self.inverse = InverseHead(self.config)
        self.sigreg = SIGReg()

    # -- inference -----------------------------------------------------------
    def encode(self, frames: Tensor) -> Tensor:
        return self.encoder(frames)

    def predict(self, z: Tensor, actions: Tensor) -> Tensor:
        return self.predictor(z, actions)

    @torch.no_grad()
    def rollout(self, z: Tensor, action_sequences: Tensor) -> Tensor:
        """Unroll the predictor over candidate action sequences.

        ``z``: (B, d) starting latents.
        ``action_sequences``: (B, H, 2) actions per step.
        Returns (B, H, d) predicted latents.
        """
        latents = []
        current = z
        for step in range(action_sequences.size(1)):
            current = self.predictor(current, action_sequences[:, step])
            latents.append(current)
        return torch.stack(latents, dim=1)

    # -- training ------------------------------------------------------------
    def training_step(
        self, frames: Tensor, actions: Tensor, next_frames: Tensor
    ) -> tuple[Tensor, dict[str, float]]:
        """One loss computation.  Returns the loss and its parts for logging."""
        z = self.encoder(frames)
        with torch.no_grad():
            z_next = self.encoder(next_frames)
        predicted = self.predictor(z, actions)

        prediction_loss = F.mse_loss(predicted, z_next)
        regulariser = self.sigreg(z)
        inverse_logits = self.inverse(z, z_next)
        inverse_loss = 0.5 * (
            F.cross_entropy(inverse_logits, actions[:, 0])
            + F.cross_entropy(inverse_logits, actions[:, 1])
        )
        loss = (
            prediction_loss
            + self.config.sigreg_lambda * regulariser
            + self.config.inverse_weight * inverse_loss
        )
        return loss, {
            "loss": loss.item(),
            "prediction": prediction_loss.item(),
            "sigreg": regulariser.item(),
            "inverse": inverse_loss.item(),
        }

    # -- persistence ---------------------------------------------------------
    def inference_parameters(self) -> int:
        """Parameter count with the training-only head removed."""
        return sum(p.numel() for p in self.encoder.parameters()) + sum(
            p.numel() for p in self.predictor.parameters()
        )

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
