"""World-model contract checks.

These cover the parts that must not drift: the observation layout, the action
mapping, and the model's shape and parameter budget.  The torch-dependent tests
skip cleanly when torch is not installed, so the game's own suite still runs on
a machine without the deep-learning stack.
"""

from __future__ import annotations

import unittest
from typing import Any

from street_fighter_ii.ai.actions import (
    ACTION_REPEAT,
    ACTIONS,
    N_ACTIONS,
    action_name,
    is_canonical,
    legal_actions,
    mirror_mask,
    to_action,
    to_mask,
)
from street_fighter_ii.ai.observation import (
    OBS_DIM,
    STACK,
    STACK_DIM,
    blank_frame,
    encode,
    encode_snapshot,
    stack,
)
from street_fighter_ii.controllers.cpu import CpuController
from street_fighter_ii.core.input import Button, InputFrame, sanitize_mask
from street_fighter_ii.game.app import observe
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match, Phase

# Bound unconditionally so type checkers see past the skip guard below; the
# tests only run when HAS_TORCH.
torch: Any = None
ModelConfig: Any = None
WorldModel: Any = None

try:  # pragma: no cover - exercised by whichever branch the machine supports
    import torch

    from street_fighter_ii.ai.world_model import ModelConfig, WorldModel

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


class ObservationTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.characters = load_characters()

    def make_match(self) -> Match:
        return Match(self.characters["ryu"], self.characters["ken"])

    def test_layout_is_stable(self) -> None:
        self.assertEqual(OBS_DIM, 67)
        self.assertEqual(STACK, 4)
        self.assertEqual(STACK_DIM, OBS_DIM * STACK)

    def test_encode_has_fixed_width(self) -> None:
        match = self.make_match()
        frame = encode(match)
        self.assertEqual(len(frame), OBS_DIM)
        self.assertTrue(all(isinstance(value, float) for value in frame))

    def test_encode_is_deterministic(self) -> None:
        match = self.make_match()
        self.assertEqual(encode(match), encode(match))

    def test_encode_snapshot_matches_encode_without_gates(self) -> None:
        """The snapshot path cannot see the damage gates, so it reports zeros."""
        match = self.make_match()
        live = encode(match)
        stored = encode_snapshot(match.snapshot())
        self.assertEqual(live[:-6], stored[:-6])
        self.assertEqual(stored[-6:], [0.0] * 6)

    def test_values_stay_bounded(self) -> None:
        """A long random match must not produce runaway features."""
        match = self.make_match()
        cpu = CpuController("hard", seed=3)
        other = CpuController("hard", seed=4)
        worst = 0.0
        for _ in range(1200):
            match.step(cpu.choose_input(observe(match, 0)), other.choose_input(observe(match, 1)))
            worst = max(worst, max(abs(value) for value in encode(match)))
        self.assertLess(worst, 4.0, f"observation feature reached {worst}")

    def test_projectiles_fill_their_slots(self) -> None:
        match = self.make_match()
        for _ in range(200):
            match.step(InputFrame(0), InputFrame(0))
        # Fire a hadouken from player one by scripting the motion.  The
        # projectile only spawns once the move reaches its active frames, so
        # keep stepping after the punch.
        for frame in (
            InputFrame(int(Button.DOWN)),
            InputFrame(int(Button.DOWN | Button.RIGHT)),
            InputFrame(int(Button.RIGHT)),
            InputFrame(int(Button.RIGHT | Button.LP)),
        ):
            match.step(frame, InputFrame(0))
        for _ in range(20):
            match.step(InputFrame(0), InputFrame(0))
            if match.projectiles:
                break
        self.assertTrue(match.projectiles, "expected a projectile on screen")
        frame = encode(match)
        self.assertEqual(len(frame), OBS_DIM)
        # Slot 0 owner field sits right after the two fighters.
        owner_offset = 3 + 2 * 15
        self.assertEqual(frame[owner_offset], 0.0)

    def test_stack_pads_short_history(self) -> None:
        flat = stack([blank_frame()])
        self.assertEqual(len(flat), STACK_DIM)
        self.assertEqual(flat, [0.0] * STACK_DIM)

    def test_stack_keeps_the_newest_frames(self) -> None:
        frames = [[float(index)] * OBS_DIM for index in range(6)]
        flat = stack(frames)
        self.assertEqual(len(flat), STACK_DIM)
        # The last frame in the window must be frame 5.
        self.assertEqual(flat[-OBS_DIM:], frames[-1])
        self.assertEqual(flat[:OBS_DIM], frames[2])


class ActionTestCase(unittest.TestCase):
    def test_action_count(self) -> None:
        self.assertEqual(N_ACTIONS, len(ACTIONS))
        self.assertEqual(len(legal_actions()), N_ACTIONS)

    def test_round_trip_is_exact(self) -> None:
        for action in legal_actions():
            self.assertEqual(to_action(to_mask(action)), action)

    def test_every_legal_mask_maps_into_range(self) -> None:
        for mask in range(1 << 10):
            if sanitize_mask(mask) != mask:
                continue
            self.assertIn(to_action(mask), range(N_ACTIONS))

    def test_canonical_masks_round_trip(self) -> None:
        for action in legal_actions():
            self.assertTrue(is_canonical(to_mask(action)))

    def test_cpu_masks_map_into_the_reduced_space(self) -> None:
        """Every CPU mask must map to a valid action, even if not exactly."""
        characters = load_characters()
        match = Match(characters["ryu"], characters["ken"])
        cpu = CpuController("hard", seed=7)
        other = CpuController("hard", seed=8)
        for _ in range(1500):
            first = cpu.choose_input(observe(match, 0))
            second = other.choose_input(observe(match, 1))
            for frame in (first, second):
                action = to_action(frame.mask)
                self.assertIn(action, range(N_ACTIONS))
                self.assertTrue(is_canonical(to_mask(action)))
            match.step(first, second)

    def test_names_are_distinct(self) -> None:
        names = {action_name(action) for action in legal_actions()}
        self.assertEqual(len(names), N_ACTIONS)

    def test_out_of_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            to_mask(N_ACTIONS)
        with self.assertRaises(ValueError):
            to_mask(-1)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class WorldModelTestCase(unittest.TestCase):
    def test_parameter_budget(self) -> None:
        model = WorldModel()
        inference = model.inference_parameters()
        self.assertGreater(inference, 100_000)
        self.assertLess(inference, 500_000)
        # The training-only head must not be counted as inference cost.
        self.assertGreater(model.total_parameters(), inference)

    def test_forward_shapes(self) -> None:
        model = WorldModel()
        frames = torch.randn(4, STACK, OBS_DIM)
        actions = torch.randint(0, N_ACTIONS, (4, 2))
        latent = model.encode(frames)
        self.assertEqual(tuple(latent.shape), (4, ModelConfig().d_model))
        predicted = model.predict(latent, actions)
        self.assertEqual(tuple(predicted.shape), tuple(latent.shape))

    def test_rollout_shape(self) -> None:
        model = WorldModel()
        latent = model.encode(torch.randn(3, STACK, OBS_DIM))
        sequences = torch.randint(0, N_ACTIONS, (3, 6, 2))
        rolled = model.rollout(latent, sequences)
        self.assertEqual(tuple(rolled.shape), (3, 6, ModelConfig().d_model))

    def test_training_step_reduces_loss(self) -> None:
        """One optimisation step on a fixed batch must lower the loss."""
        torch.manual_seed(0)
        model = WorldModel()
        frames = torch.randn(16, STACK, OBS_DIM)
        next_frames = torch.randn(16, STACK, OBS_DIM)
        actions = torch.randint(0, N_ACTIONS, (16, 2))
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)

        before, _ = model.training_step(frames, actions, next_frames)
        for _ in range(3):
            loss, _ = model.training_step(frames, actions, next_frames)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        after, _ = model.training_step(frames, actions, next_frames)
        self.assertLess(after.item(), before.item())

    def test_rollout_stays_finite(self) -> None:
        """A long unroll must not blow up, even untrained."""
        model = WorldModel()
        model.eval()
        latent = model.encode(torch.randn(2, STACK, OBS_DIM))
        sequences = torch.randint(0, N_ACTIONS, (2, 32, 2))
        rolled = model.rollout(latent, sequences)
        self.assertTrue(torch.isfinite(rolled).all())

    def test_config_round_trips(self) -> None:
        config = ModelConfig(d_model=96, encoder_layers=1)
        restored = ModelConfig.from_dict(config.as_dict())
        self.assertEqual(restored, config)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class PlannerTestCase(unittest.TestCase):
    """The planner must be safe to run, whatever the model believes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.characters = load_characters()

    def make_planner(self, strategy: str = "greedy"):
        from street_fighter_ii.ai.planner import PlanConfig, Planner, StateProbe

        model = WorldModel()
        probe = StateProbe(model)
        frames = torch.randn(256, STACK, OBS_DIM)
        probe.fit(frames, steps=20)
        return Planner(model, probe, PlanConfig(strategy=strategy), seed=0)

    def test_choose_returns_a_legal_frame(self) -> None:
        planner = self.make_planner()
        match = Match(self.characters["ryu"], self.characters["ken"])
        for _ in range(200):
            match.step(InputFrame(0), InputFrame(0))
        frame = planner.choose(match)
        self.assertTrue(is_canonical(frame.mask))

    def test_choose_is_safe_outside_the_fighting_phase(self) -> None:
        """A round-over match must not produce an attack.

        Pressing attack during the victory pose used to raise an illegal
        transition; the planner now returns neutral outside ``fighting``.
        """
        planner = self.make_planner()
        match = Match(self.characters["ryu"], self.characters["ken"])
        self.assertEqual(match.phase, Phase.COUNTDOWN)
        self.assertEqual(planner.choose(match).mask, 0)

    def test_cem_strategy_also_returns_a_legal_frame(self) -> None:
        planner = self.make_planner(strategy="cem")
        match = Match(self.characters["ryu"], self.characters["ken"])
        for _ in range(200):
            match.step(InputFrame(0), InputFrame(0))
        frame = planner.choose(match)
        self.assertTrue(is_canonical(frame.mask))

    def test_planner_drives_a_whole_round_without_raising(self) -> None:
        """End-to-end: the planner must survive a full round against the CPU."""
        from street_fighter_ii.ai.planner import PlanConfig, Planner, StateProbe

        model = WorldModel()
        probe = StateProbe(model)
        probe.fit(torch.randn(256, STACK, OBS_DIM), steps=20)
        planner = Planner(model, probe, PlanConfig(), seed=0)
        match = Match(self.characters["ryu"], self.characters["ken"])
        cpu = CpuController("medium", seed=1)
        for _ in range(4000):
            if match.phase is Phase.MATCH_OVER:
                break
            match.step(planner.choose(match), cpu.choose_input(observe(match, 1)))
        self.assertIn(match.phase, (Phase.FIGHTING, Phase.ROUND_OVER, Phase.MATCH_OVER))


if __name__ == "__main__":
    unittest.main()


class PerspectiveTestCase(unittest.TestCase):
    """The policy must see the match from its own side.

    Regression: ``encode`` always wrote fighter 0 as "self".  The policy is
    trained with the learner at index 0, so a controller playing as player 1 saw
    the human as itself -- it walked the wrong way and attacked in the wrong
    direction.  Measured: the same policy won 10/10 as player 0 and 0/10 as
    player 1 against an identical opponent.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.characters = load_characters()

    def make_match(self) -> Match:
        match = Match(self.characters["ryu"], self.characters["ken"])
        match.fighters[0].health.current = 160
        match.fighters[1].health.current = 40
        return match

    def test_player_one_view_swaps_the_fighters(self) -> None:
        match = self.make_match()
        own = encode(match, player=0)
        other = encode(match, player=1)
        # Fighter 0's health is field 5 of its block; the blocks swap.
        self.assertAlmostEqual(own[3 + 5], 1.0, places=5)
        self.assertAlmostEqual(other[3 + 5], 0.25, places=5)

    def test_player_one_view_mirrors_position_and_facing(self) -> None:
        match = self.make_match()
        own = encode(match, player=0)
        other = encode(match, player=1)
        self.assertAlmostEqual(own[3] + other[3], 1.0, places=5)
        self.assertAlmostEqual(own[3 + 4], -other[3 + 4], places=5)

    def test_both_views_have_the_same_width(self) -> None:
        match = self.make_match()
        self.assertEqual(len(encode(match, player=0)), OBS_DIM)
        self.assertEqual(len(encode(match, player=1)), OBS_DIM)


class MirrorMaskTestCase(unittest.TestCase):
    """Facing-relative actions must mirror to absolute masks for seat 1.

    Regression: the observation was mirrored for player 1 but actions were
    sent unmirrored, so "forward" walked backward for the deployed agent
    while directionless spam (fireball) worked in both seats and took over.
    """

    def test_forward_becomes_left(self) -> None:
        self.assertEqual(mirror_mask(int(Button.RIGHT)), int(Button.LEFT))

    def test_back_becomes_right(self) -> None:
        self.assertEqual(mirror_mask(int(Button.LEFT)), int(Button.RIGHT))

    def test_attacks_and_crouch_pass_through(self) -> None:
        mask = int(Button.DOWN | Button.RIGHT | Button.HP)
        self.assertEqual(mirror_mask(mask), int(Button.DOWN | Button.LEFT | Button.HP))

    def test_mirror_is_an_involution(self) -> None:
        for _, mask in ACTIONS:
            self.assertEqual(mirror_mask(mirror_mask(mask)), mask)


class EnvSemanticsTestCase(unittest.TestCase):
    """DuelEnv must hold decisions and mirror them per seat, as deployed."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.characters = load_characters()

    def _fighting_env(self, player: int):
        from street_fighter_ii.ai.env import DuelEnv

        env = DuelEnv(seed=3, opponent=lambda _match: InputFrame(0), player=player)
        match = env.match
        assert match is not None
        # Skip the countdown so inputs are accepted.
        for _ in range(400):
            if match.phase is Phase.FIGHTING:
                break
            match.step(InputFrame(0), InputFrame(0))
            env.source.advance(match)
        self.assertIs(match.phase, Phase.FIGHTING)
        return env, match

    def test_forward_action_approaches_from_seat_one(self) -> None:
        # ACTIONS[1] is "forward" (facing-relative).  From seat 1 it must move
        # the learner towards player 0, not away.
        env, match = self._fighting_env(player=1)
        me, them = match.fighters[1], match.fighters[0]
        before = abs(them.motion.x - me.motion.x)
        for _ in range(10):
            env.step(1)
        after = abs(them.motion.x - me.motion.x)
        self.assertLess(after, before)

    def test_one_step_holds_the_action_for_action_repeat_ticks(self) -> None:
        from street_fighter_ii.game.rules import WALK_FORWARD_SPEED

        env, match = self._fighting_env(player=0)
        me = match.fighters[0]
        before = me.motion.x
        env.step(1)  # "forward"
        moved_px = (me.motion.x - before) / 256.0
        self.assertAlmostEqual(moved_px, WALK_FORWARD_SPEED * ACTION_REPEAT, places=1)


class RewardBalanceTestCase(unittest.TestCase):
    """The reward's terms must not make a degenerate policy optimal.

    Regression history: a per-tick penalty taught rushing; a positive term
    then paid for stalling while the approach term was ~0 by a double
    normalisation, so the agent won 180/180 by spamming fireballs from range
    and never walking.  Now duration is zero, approach is per-pixel, and
    far/whiffed attacks are charged.
    """

    def test_stalling_to_a_draw_is_net_negative(self) -> None:
        from street_fighter_ii.ai.env import DURATION_REWARD, MAX_TICKS, WIN_BONUS

        # A draw is not a win, so it pays -WIN_BONUS on top of the duration term.
        stalled = MAX_TICKS * DURATION_REWARD - WIN_BONUS
        self.assertLess(stalled, 0)

    def test_duration_reward_cannot_outweigh_the_win_bonus(self) -> None:
        from street_fighter_ii.ai.env import DURATION_REWARD, MAX_TICKS, WIN_BONUS

        if DURATION_REWARD > 0:
            self.assertLess(MAX_TICKS * DURATION_REWARD, WIN_BONUS)

    def test_winning_is_worth_more_than_the_longest_fight(self) -> None:
        from street_fighter_ii.ai.env import DURATION_REWARD, MAX_TICKS, WIN_BONUS

        # A win at the tick cap must still beat a full-length episode.
        self.assertGreater(WIN_BONUS, MAX_TICKS * DURATION_REWARD - WIN_BONUS)

    def test_approach_pays_less_than_one_heavy_hit_but_more_than_nothing(self) -> None:
        from street_fighter_ii.ai.env import (
            APPROACH_REWARD,
            DAMAGE_SCALE,
        )

        start_distance_px = 168.0  # STAGE_RIGHT - 90 - (STAGE_LEFT + 90)
        total_approach = APPROACH_REWARD * start_distance_px / 384.0
        one_heavy_hit = DAMAGE_SCALE * 16 / 160.0
        self.assertGreater(total_approach, 0.05)
        self.assertLess(total_approach, one_heavy_hit)

    def test_attack_penalties_are_positive_but_below_the_win_bonus(self) -> None:
        from street_fighter_ii.ai.env import (
            FAR_ATTACK_PENALTY,
            WHIFF_PENALTY,
            WIN_BONUS,
        )

        self.assertGreater(FAR_ATTACK_PENALTY, 0)
        self.assertGreater(WHIFF_PENALTY, 0)
        self.assertLess(FAR_ATTACK_PENALTY, WIN_BONUS)
        self.assertLess(WHIFF_PENALTY, WIN_BONUS)

    def test_far_penalty_exempts_projectile_moves_only(self) -> None:
        """Near-only rule: far normals are charged, Hadoukens are not.

        Drives DuelEnv from the start distance (>90px): a delegated normal
        (forward+hp, action 5) must incur FAR_ATTACK_PENALTY on initiation,
        while the fireball action (16, mini_hadouken) must not.
        """
        from street_fighter_ii.ai.env import FAR_ATTACK_PENALTY, DuelEnv

        def total_for(action: int) -> float:
            env = DuelEnv(seed=3, opponent=lambda _match: InputFrame(0), player=0)
            match = env.match
            assert match is not None
            for _ in range(400):
                if match.phase is Phase.FIGHTING:
                    break
                match.step(InputFrame(0), InputFrame(0))
                env.source.advance(match)
            # One decision (ACTION_REPEAT ticks); attack initiates on tick 1.
            return env.step(action).reward

        normal_total = total_for(5)  # forward+hp: grounded normal, far whiff
        fireball_total = total_for(16)  # mini_hadouken via F/H
        # The normal pays the far tax; the projectile does not (difference
        # approximates the penalty, modulo approach/damage terms).
        self.assertLess(normal_total, fireball_total - FAR_ATTACK_PENALTY * 0.5)
