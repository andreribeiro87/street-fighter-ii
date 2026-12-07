"""Planning over the learned world model.

The planner is a cross-entropy method (CEM) over action sequences.  It samples
candidate sequences, unrolls them through the predictor, decodes each imagined
latent back to game quantities with a linear probe, and scores the result on what
actually matters: their health down, mine up, and the gap closed.

Why decode instead of comparing latents
---------------------------------------
The obvious cost is "distance from the imagined latent to a goal latent".  It is
also fragile: the latent is free to encode anything, so two states that differ
only in health can sit far apart or close together for reasons unrelated to the
fight.  A probe trained on the model's own latents decodes health directly, and
it transfers to predicted latents (measured: 0.008 MSE on predictions versus
0.004 on real ones), so the cost is expressed in health points rather than in an
arbitrary metric.

Why this is scored in the real game
-----------------------------------
A planner can look good in latent space for reasons that do not transfer -- the
model may simply prefer actions it saw more often.  ``tools/plan_with_world_model.py``
therefore replays the chosen actions in the actual simulation and counts rounds
won.  A model that only flatters itself cannot pass that.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from street_fighter_ii.ai.actions import N_ACTIONS, to_frame
from street_fighter_ii.ai.observation import OBS_DIM, STACK, encode, stack
from street_fighter_ii.ai.world_model import WorldModel
from street_fighter_ii.core.input import InputFrame
from street_fighter_ii.game.match import Match, Phase

#: Action index for "no direction, no button".
NEUTRAL_ACTION = 0

#: Observation indices the cost reads.  Fighter 0 starts at 3, fighter 1 at 18,
#: and health is the sixth field of each block.
OWN_HEALTH = 3 + 5
OPPONENT_HEALTH = 18 + 5
OWN_X = 3 + 0
OPPONENT_X = 18 + 0


@dataclass(frozen=True, slots=True)
class PlanConfig:
    """Planning knobs, sized for a 60 Hz tick budget.

    ``strategy`` defaults to ``"greedy"`` because it measured better.  A
    multi-step CEM rollout compounds the model's one-step error: decoded health
    drifts by ~9 HP after one imagined tick and ~20 HP after eight, so a
    horizon-8 plan is scored mostly on noise.  Against a blocking opponent over
    20 rounds, greedy scored +3 mean health where CEM scored -33 and random -60.
    CEM is kept because it is the right tool once the model is accurate enough
    to roll out; it is not the right tool yet.
    """

    strategy: str = "greedy"  # "greedy" or "cem"
    horizon: int = 8
    samples: int = 192
    iterations: int = 3
    elite: int = 24
    smoothing: float = 0.6
    #: Re-plan every N ticks.  The first action barely changes over four ticks,
    #: and planning costs a forward pass per sample.
    replan_every: int = 4


@dataclass(frozen=True, slots=True)
class CostWeights:
    """How much each outcome matters.  Health is in normalised units (0..1).

    ``approach`` is deliberately large.  Without it the planner learns to
    retreat: "down-left" is the block input when facing right, blocks happen
    when the opponent attacks (72.5% of down-left ticks versus a 38.4%
    baseline), and the opponent's attack then lands on the blocker.  A model
    trained on that data concludes that retreating deals damage -- it imagines
    -42 HP for down-left.  Rewarding distance closed counteracts it, because
    retreating increases distance and the cost punishes that directly.
    """

    opponent_health: float = 1.0
    own_health: float = 0.6
    approach: float = 1.5


class StateProbe:
    """Linear read-out from latent to observation space.

    Trained once against the world model's own latents, then frozen.  It is the
    bridge that lets the planner score imagined futures in game units.
    """

    def __init__(self, model: WorldModel, device: str = "cpu") -> None:
        self.model = model
        self.device = torch.device(device)
        self.linear: torch.nn.Linear | None = None

    def fit(self, frames: Tensor, steps: int = 2500, lr: float = 3e-3) -> float:
        """Fit on a batch of real frame stacks.  Returns the final training MSE."""
        self.model.eval()
        with torch.no_grad():
            latents = self.model.encode(frames.to(self.device))
        targets = frames[:, -1, :].to(self.device)
        torch.manual_seed(0)
        self.linear = torch.nn.Linear(latents.size(-1), targets.size(-1)).to(self.device)
        optimiser = torch.optim.AdamW(self.linear.parameters(), lr=lr)
        loss = torch.tensor(float("nan"))
        for _ in range(steps):
            loss = torch.nn.functional.mse_loss(self.linear(latents), targets)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        return loss.item()

    def decode(self, latents: Tensor) -> Tensor:
        if self.linear is None:
            raise RuntimeError("StateProbe.fit() must run before decode()")
        return self.linear(latents)


class Planner:
    """CEM over action sequences, scored by decoded game state."""

    def __init__(
        self,
        model: WorldModel,
        probe: StateProbe,
        config: PlanConfig | None = None,
        weights: CostWeights | None = None,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        self.model = model.to(device).eval()
        self.probe = probe
        self.config = config or PlanConfig()
        self.weights = weights or CostWeights()
        self.device = torch.device(device)
        self._generator = torch.Generator(device="cpu").manual_seed(seed)
        self._history: list[list[float]] = []
        self._plan: list[int] = []
        self._age = 0
        #: The opponent's last action, assumed to persist.  Its future inputs
        #: cannot be observed, so this is the honest assumption.
        self._opponent_action = NEUTRAL_ACTION

    # -- public API ----------------------------------------------------------
    def choose(self, match: Match) -> InputFrame:
        """Next input frame for player 0 in ``match``."""
        # Outside the fighting phase the simulation ignores input anyway, and
        # pressing attack during the victory pose raises an illegal transition.
        if match.phase is not Phase.FIGHTING:
            self._plan.clear()
            self._age = 0
            return InputFrame(0)

        self._history.append(encode(match))
        if len(self._history) > STACK:
            del self._history[0]

        if not self._plan or self._age >= self.config.replan_every:
            self._plan = self._plan_actions()
            self._age = 0
        action = self._plan.pop(0) if self._plan else NEUTRAL_ACTION
        self._age += 1
        return to_frame(action)

    def observe_opponent(self, action: int) -> None:
        """Record what the opponent did, so rollouts use a realistic action."""
        self._opponent_action = action

    def reset(self) -> None:
        self._history.clear()
        self._plan.clear()
        self._age = 0

    # -- planning ------------------------------------------------------------
    def _plan_actions(self) -> list[int]:
        if self.config.strategy == "greedy":
            return [self._greedy_action()]
        return self._cem_actions()

    def _greedy_action(self) -> int:
        """Score every action by its imagined next state and take the best.

        One step only: the model's one-step outcome ranking is reliable
        (correlation 0.97 with the true next health), while its multi-step
        rollout is not.
        """
        with torch.no_grad():
            frames = torch.tensor(
                stack(self._history), dtype=torch.float32, device=self.device
            ).reshape(1, STACK, OBS_DIM)
            latent = self.model.encode(frames)
            actions = torch.arange(N_ACTIONS, device=self.device)
            sequences = torch.stack(
                [actions, torch.full_like(actions, self._opponent_action)], dim=-1
            ).unsqueeze(0)
            rolled = self.model.rollout(latent, sequences)  # (1, N_ACTIONS, d)
            costs = self._cost(self.probe.decode(rolled[0]))
        if not torch.isfinite(costs).all():
            return NEUTRAL_ACTION
        return int(costs.argmin())

    def _cem_actions(self) -> list[int]:
        with torch.no_grad():
            frames = torch.tensor(
                stack(self._history), dtype=torch.float32, device=self.device
            ).reshape(1, STACK, OBS_DIM)
            latent = self.model.encode(frames)

            horizon = self.config.horizon
            logits = torch.zeros(horizon, N_ACTIONS, device=self.device)
            for _ in range(self.config.iterations):
                sequences = self._sample(logits)
                costs = self._score(latent, sequences)
                elite = torch.argsort(costs)[: self.config.elite]
                logits = self._refit(sequences[elite], logits)

            return self._greedy_sequence(latent, logits)

    def _sample(self, logits: Tensor, count: int | None = None) -> Tensor:
        """Draw action sequences from per-step categorical distributions."""
        count = count or self.config.samples
        probabilities = torch.softmax(logits, dim=-1)
        # One draw per (sample, step): multinomial returns count values per row,
        # so ask for `count` from each of the `horizon` rows.
        drawn = torch.multinomial(
            probabilities.cpu(), count, replacement=True, generator=self._generator
        )  # (horizon, count)
        drawn = drawn.transpose(0, 1).to(self.device)  # (count, horizon)
        opponent = torch.full_like(drawn, self._opponent_action)
        return torch.stack([drawn, opponent], dim=-1)  # (count, horizon, 2)

    def _cost(self, decoded: Tensor) -> Tensor:
        """Cost of decoded states: lower is better."""
        opponent_health = decoded[:, OPPONENT_HEALTH]
        own_health = decoded[:, OWN_HEALTH]
        distance = (decoded[:, OPPONENT_X] - decoded[:, OWN_X]).abs()
        return (
            self.weights.opponent_health * opponent_health
            - self.weights.own_health * own_health
            + self.weights.approach * distance
        )

    def _score(self, latent: Tensor, sequences: Tensor) -> Tensor:
        """Cost of each candidate sequence, from its final imagined state."""
        rolled = self.model.rollout(latent.expand(sequences.size(0), -1), sequences)
        return self._cost(self.probe.decode(rolled[:, -1]))

    def _refit(self, elite_sequences: Tensor, logits: Tensor) -> Tensor:
        """Move the sampling distribution toward the elite sequences."""
        horizon = logits.size(0)
        actions = elite_sequences[:, :, 0]  # player 0 only
        updated = torch.zeros_like(logits)
        for step in range(horizon):
            counts = torch.bincount(actions[:, step], minlength=N_ACTIONS).float()
            updated[step] = torch.log(counts + 1e-3)
        return self.config.smoothing * logits + (1 - self.config.smoothing) * updated

    def _greedy_sequence(self, latent: Tensor, logits: Tensor) -> list[int]:
        """Greedy decode of the final distribution, checked for divergence."""
        greedy = torch.softmax(logits, dim=-1).argmax(dim=-1)
        opponent = torch.full_like(greedy, self._opponent_action)
        sequence = torch.stack([greedy, opponent], dim=-1).unsqueeze(0)
        cost = self._score(latent, sequence)
        if not torch.isfinite(cost).all():
            # The model is being asked to extrapolate past what it saw; a
            # neutral action is safer than an arbitrary one.
            return [NEUTRAL_ACTION] * self.config.horizon
        return [int(action) for action in greedy.tolist()]
