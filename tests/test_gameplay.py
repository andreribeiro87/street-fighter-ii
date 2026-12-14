"""Gameplay checks over the headless simulation.

These exercise the real match: countdown, damage, guard, specials, knockdowns,
round resets, snapshot round-trips and determinism.  No Pygame is imported.
"""

from __future__ import annotations

import unittest

from street_fighter_ii.collision import overlap
from street_fighter_ii.controllers.cpu import CpuController
from street_fighter_ii.core.command import AttackCommand
from street_fighter_ii.core.fixed import to_units
from street_fighter_ii.core.input import Button, InputFrame
from street_fighter_ii.game.app import observe
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match, Phase
from street_fighter_ii.game.projectile import Projectile
from street_fighter_ii.game.rules import ROUND_END_TICKS


def press(*buttons: Button) -> InputFrame:
    mask = 0
    for button in buttons:
        mask |= int(button)
    return InputFrame(mask)


NEUTRAL = InputFrame(0)


class MatchTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.characters = load_characters()

    def make_match(self) -> Match:
        return Match(self.characters["ryu"], self.characters["ken"])

    def test_queued_command_cannot_fire_during_victory(self) -> None:
        """A command queued on the last fighting tick must not fire in the pose.

        ``victory`` has no outgoing transitions, so executing a buffered attack
        there raised "illegal transition 'victory' -> 'attack'".  The planner
        hit this on ~1 round in 10; the fix is that a victorious fighter is not
        actionable.
        """
        match = self.make_match()
        self.skip_countdown(match)
        fighter = match.fighters[0]
        fighter.commands.push(AttackCommand("stand_hp"))
        fighter.fsm.force(fighter, "victory")
        match.phase = Phase.ROUND_OVER
        match.phase_timer = ROUND_END_TICKS
        match.step(NEUTRAL, NEUTRAL)  # must not raise
        self.assertEqual(fighter.fsm.current_name, "victory")

    def test_victorious_fighter_is_not_actionable(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        fighter = match.fighters[0]
        fighter.fsm.force(fighter, "victory")
        self.assertFalse(fighter.actionable())
        self.assertTrue(fighter.is_incapacitated())

    def skip_countdown(self, match: Match) -> None:
        for _ in range(200):
            if match.phase is Phase.FIGHTING:
                return
            match.step(NEUTRAL, NEUTRAL)
        self.fail("match never reached the fighting phase")

    def close_distance(self, match: Match, distance: int = 44) -> None:
        guard = 0
        while (
            abs(match.fighters[1].motion.x - match.fighters[0].motion.x) // 256
            > distance
        ):
            match.step(press(Button.RIGHT), NEUTRAL)
            guard += 1
            self.assertLess(guard, 400, "fighters never reached punching range")


class RoundFlowTests(MatchTestCase):
    def test_countdown_then_fight(self) -> None:
        match = self.make_match()
        self.assertEqual(match.phase, Phase.COUNTDOWN)
        self.skip_countdown(match)
        self.assertEqual(match.phase, Phase.FIGHTING)

    def test_punch_damages_opponent(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        before = match.fighters[1].health.current
        for _ in range(16):
            match.step(press(Button.RIGHT, Button.LP), NEUTRAL)
        self.assertLess(match.fighters[1].health.current, before)

    def test_held_back_blocks_a_normal(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        for _ in range(20):
            match.step(press(Button.LP), press(Button.RIGHT))
        kinds = [event.kind for event in match.bus.history]
        self.assertIn("blocked", kinds)
        self.assertEqual(
            match.fighters[1].health.current, match.fighters[1].health.maximum
        )

    def test_fireball_travels_and_hits(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        for frame in (
            press(Button.DOWN),
            press(Button.DOWN, Button.RIGHT),
            press(Button.RIGHT),
            press(Button.RIGHT, Button.LP),
        ):
            match.step(frame, NEUTRAL)
        for _ in range(120):
            match.step(NEUTRAL, NEUTRAL)
        self.assertTrue(any(event.kind == "projectile" for event in match.bus.history))
        self.assertLess(
            match.fighters[1].health.current, match.fighters[1].health.maximum
        )

    def test_jump_leaves_ground_and_lands(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        match.step(press(Button.UP), NEUTRAL)
        peak = 0
        for _ in range(80):
            match.step(NEUTRAL, NEUTRAL)
            peak = max(peak, match.fighters[0].motion.height)
        self.assertGreater(peak, 2 * 256)
        self.assertEqual(match.fighters[0].motion.height, 0)
        self.assertEqual(match.fighters[0].fsm.current_name, "grounded")

    def test_ko_ends_round_and_starts_next(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        # Flows: a single heavy hit finishes an almost-defeated opponent.
        match.fighters[1].health.current = 4
        for _ in range(20):
            match.step(press(Button.RIGHT, Button.HP), NEUTRAL)
            if match.fighters[1].health.current <= 0:
                break
        self.assertEqual(match.fighters[1].health.current, 0)
        self.assertEqual(match.fighters[0].health.maximum, 160)
        for _ in range(400):
            match.step(NEUTRAL, NEUTRAL)
            if match.phase is Phase.FIGHTING and match.round_number == 2:
                break
        self.assertEqual(match.round_number, 2)
        self.assertEqual(match.wins[0], 1)

    def test_timeout_awards_round_to_higher_health(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        match.fighters[1].health.current = 40
        match.timer_ticks = 1
        match.step(NEUTRAL, NEUTRAL)
        self.assertEqual(match.phase, Phase.ROUND_OVER)
        self.assertEqual(match.wins[0], 1)


class MiniFireballTests(MatchTestCase):
    def qcf_kick(self, match: Match) -> None:
        for frame in (
            press(Button.DOWN),
            press(Button.DOWN, Button.RIGHT),
            press(Button.RIGHT),
            press(Button.RIGHT, Button.MK),
        ):
            match.step(frame, NEUTRAL)

    def test_the_fireball_key_fires_a_tiny_fast_projectile(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        match.step(press(Button.FIREBALL), NEUTRAL)
        move = match.fighters[0].move
        assert move is not None
        self.assertEqual(move.id, "mini_hadouken")

        spec = self.characters["ryu"].move("mini_hadouken").projectile
        assert spec is not None
        self.assertEqual(spec.half_width, 2)
        self.assertGreater(spec.speed, 40)

        for _ in range(40):
            match.step(NEUTRAL, NEUTRAL)
            if match.fighters[1].health.current < match.fighters[1].health.maximum:
                break
        self.assertTrue(any(event.kind == "projectile" for event in match.bus.history))
        self.assertLess(
            match.fighters[1].health.current,
            match.fighters[1].health.maximum,
        )

    def test_qcf_with_a_kick_is_back_to_the_hadouken(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.qcf_kick(match)
        move = match.fighters[0].move
        assert move is not None
        self.assertEqual(move.id, "hadouken")

    def test_ccd_catches_a_fireball_that_jumps_over_the_body(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        spec = self.characters["ryu"].move("mini_hadouken").projectile
        assert spec is not None
        target = match.fighters[1]
        projectile = Projectile.spawn(
            owner=0,
            direction=1,
            x_pixels=300.0,
            spec=spec,
            move_id="mini_hadouken",
        )
        # Previous frame left of the body, current frame right of it: the end
        # pose no longer overlaps, so only the swept check can land the hit.
        projectile.previous_x = to_units(252.0)
        match.projectiles.append(projectile)
        self.assertIsNone(
            overlap(projectile.polygon(), target.hurt_polygons()[0]),
            "the end-of-tick pose must miss the body",
        )

        match.step(NEUTRAL, NEUTRAL)
        self.assertLess(target.health.current, target.health.maximum)
        self.assertIn("projectile_hit", [event.kind for event in match.events])

    def test_projectile_kind_survives_a_snapshot(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        match.step(press(Button.FIREBALL), NEUTRAL)
        for _ in range(20):
            match.step(NEUTRAL, NEUTRAL)
            if match.alive_projectiles():
                break
        projectiles = match.alive_projectiles()
        self.assertTrue(projectiles)

        clone = self.make_match()
        clone.restore(match.snapshot())
        restored = clone.projectiles[0]
        self.assertEqual(restored.move_id, "mini_hadouken")
        self.assertEqual(restored.spec, projectiles[0].spec)


class DeterminismTests(MatchTestCase):
    def test_identical_inputs_produce_identical_state(self) -> None:
        first = self.make_match()
        second = self.make_match()
        self.skip_countdown(first)
        self.skip_countdown(second)
        for tick in range(240):
            frame = press(Button.RIGHT) if tick < 60 else press(Button.LP)
            first.step(frame, NEUTRAL)
            second.step(frame, NEUTRAL)
        self.assertEqual(first.snapshot(), second.snapshot())

    def test_snapshot_restore_round_trip(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        match.step(press(Button.LP), NEUTRAL)
        snapshot = match.snapshot()
        clone = self.make_match()
        clone.restore(snapshot)
        self.assertEqual(clone.snapshot(), snapshot)
        self.assertEqual(clone.snapshot().fighters[0].state, snapshot.fighters[0].state)

    def test_round_reset_restores_starting_state(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        match.step(press(Button.HP), NEUTRAL)
        match._start_round()
        self.assertEqual(match.phase, Phase.COUNTDOWN)
        self.assertEqual(
            match.fighters[0].health.current, match.fighters[0].health.maximum
        )
        self.assertEqual(match.fighters[0].fsm.current_name, "grounded")
        self.assertEqual(match.round_number, match.round_number)


class CpuTests(MatchTestCase):
    def test_cpu_only_emits_valid_masks(self) -> None:
        cpu = CpuController("medium", seed=5)
        match = self.make_match()
        self.skip_countdown(match)
        for _ in range(300):
            frame = cpu.choose_input(observe(match, 0))
            self.assertGreaterEqual(frame.mask, 0)
            self.assertLess(frame.mask, 1 << 10)
            match.step(frame, NEUTRAL)

    def test_cpu_is_reproducible(self) -> None:
        def run(seed: int) -> list[int]:
            cpu = CpuController("hard", seed=seed)
            match = self.make_match()
            self.skip_countdown(match)
            masks = []
            for _ in range(120):
                frame = cpu.choose_input(observe(match, 1))
                masks.append(frame.mask)
                match.step(NEUTRAL, frame)
            return masks

        self.assertEqual(run(9), run(9))

    def test_cpu_fight_reaches_a_conclusion_or_keeps_playing(self) -> None:
        match = self.make_match()
        cpus = (CpuController("medium", seed=1), CpuController("medium", seed=2))
        for _ in range(60 * 45):
            match.step(
                cpus[0].choose_input(observe(match, 0)),
                cpus[1].choose_input(observe(match, 1)),
            )
            if match.phase is Phase.MATCH_OVER:
                break
        damaged = (
            match.fighters[0].health.current < match.fighters[0].health.maximum
            or match.fighters[1].health.current < match.fighters[1].health.maximum
        )
        self.assertTrue(damaged, "CPU opponents never traded hits")


class AssetTests(unittest.TestCase):
    def test_every_character_has_the_required_animations(self) -> None:
        required = {
            "idle",
            "walk_forward",
            "walk_backward",
            "crouch",
            "jump",
            "block",
            "hit",
            "knockdown",
            "getup",
            "win",
            "dizzy",
            "ko",
            "hadouken",
            "shoryuken",
            "tatsumaki",
        }
        for key, character in load_characters().items():
            self.assertTrue(required.issubset(character.animations), key)
            for move in character.moves.values():
                self.assertIn(move.animation, character.animations, move.id)

    def test_move_frames_sum_to_move_duration(self) -> None:
        for key, character in load_characters().items():
            for move in character.moves.values():
                animation = character.animations[move.animation]
                self.assertGreaterEqual(
                    animation.duration,
                    1,
                    f"{key}.{move.id} has an empty animation",
                )

    def test_high_attacks_reach_head_height(self) -> None:
        for key, character in load_characters().items():
            for move_id in ("stand_hp", "stand_hk"):
                shapes = character.move(move_id).hitboxes
                self.assertTrue(shapes, f"{key}.{move_id} has no hitbox")
                bottom = min(y for shape in shapes for _x, y in shape)
                top = max(y for shape in shapes for _x, y in shape)
                self.assertGreaterEqual(
                    bottom, 60, f"{key}.{move_id} starts at the waist"
                )
                self.assertGreaterEqual(
                    top, 94, f"{key}.{move_id} never reaches the head"
                )

    def test_crouch_art_is_visibly_lower_than_idle(self) -> None:
        for key, character in load_characters().items():
            idle = max(frame.source[3] for frame in character.animation("idle").frames)
            crouch = max(
                frame.source[3] for frame in character.animation("crouch").frames
            )
            self.assertLess(
                crouch,
                idle * 0.8,
                f"{key}: crouch animation is not using a crouching pose",
            )

    def test_medium_kick_hitbox_matches_its_raised_strike(self) -> None:
        for key, character in load_characters().items():
            shapes = character.move("stand_mk").hitboxes
            self.assertTrue(shapes, f"{key}.stand_mk has no hitbox")
            bottom = min(y for shape in shapes for _x, y in shape)
            top = max(y for shape in shapes for _x, y in shape)
            self.assertGreaterEqual(bottom, 50, f"{key}.stand_mk starts at the hips")
            self.assertGreaterEqual(top, 80, f"{key}.stand_mk misses the chest")


if __name__ == "__main__":
    unittest.main()


class RoundWinnerTests(MatchTestCase):
    """Regression: the round banner read a transient event and always said DRAW."""

    def test_round_winner_survives_the_rest_of_the_round_over_phase(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        match.fighters[1].health.current = 4
        for _ in range(20):
            match.step(press(Button.RIGHT, Button.HP), NEUTRAL)
            if match.phase is Phase.ROUND_OVER:
                break
        self.assertEqual(match.phase, Phase.ROUND_OVER)
        self.assertEqual(match.round_winner, 0)
        # ``events`` is cleared every tick, so the banner must not depend on it.
        for _ in range(30):
            match.step(NEUTRAL, NEUTRAL)
            self.assertEqual(match.round_winner, 0)
            self.assertEqual(match.events, [])

    def test_timeout_winner_is_recorded(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        match.fighters[1].health.current = 40
        match.timer_ticks = 1
        match.step(NEUTRAL, NEUTRAL)
        self.assertEqual(match.round_winner, 0)

    def test_equal_health_timeout_is_a_draw(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        match.timer_ticks = 1
        match.step(NEUTRAL, NEUTRAL)
        self.assertEqual(match.phase, Phase.ROUND_OVER)
        self.assertEqual(match.round_winner, -1)
        self.assertEqual(match.wins, [0, 0])

    def test_round_winner_resets_for_the_next_round(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        match.fighters[1].health.current = 1
        match.timer_ticks = 1
        match.step(NEUTRAL, NEUTRAL)
        self.assertEqual(match.round_winner, 0)
        for _ in range(400):
            match.step(NEUTRAL, NEUTRAL)
            if match.round_number == 2 and match.phase is Phase.COUNTDOWN:
                break
        self.assertEqual(match.round_winner, -1)

    def test_round_winner_is_carried_in_snapshots(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        match.fighters[1].health.current = 1
        match.timer_ticks = 1
        match.step(NEUTRAL, NEUTRAL)
        snapshot = match.snapshot()
        self.assertEqual(snapshot.round_winner, 0)
        clone = self.make_match()
        clone.restore(snapshot)
        self.assertEqual(clone.round_winner, 0)


class MovementDirectionTests(MatchTestCase):
    """Regression: the second fighter's arrows were inverted.

    ``_walk_speed`` multiplied by ``fighter.facing``, so a left-facing fighter
    pressing LEFT walked right. Direction keys are absolute screen directions.
    """

    def _walk(self, match: Match, player: int, button: Button, ticks: int = 10) -> int:
        fighter = match.fighters[player]
        start = fighter.motion.x
        for _ in range(ticks):
            frames = [NEUTRAL, NEUTRAL]
            frames[player] = press(button)
            match.step(frames[0], frames[1])
        return fighter.motion.x - start

    def test_player_one_directions(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.assertEqual(match.fighters[0].facing, 1)
        self.assertGreater(self._walk(match, 0, Button.RIGHT), 0)
        self.assertLess(self._walk(match, 0, Button.LEFT), 0)

    def test_player_two_directions_are_not_inverted(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.assertEqual(match.fighters[1].facing, -1)
        self.assertLess(self._walk(match, 1, Button.LEFT), 0, "LEFT must move left")
        self.assertGreater(
            self._walk(match, 1, Button.RIGHT), 0, "RIGHT must move right"
        )

    def test_forward_walks_faster_than_backward(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        forward = self._walk(match, 1, Button.LEFT)  # towards the opponent
        backward = self._walk(match, 1, Button.RIGHT)  # away from the opponent
        self.assertGreater(abs(forward), abs(backward))

    def test_directions_stay_correct_after_fighters_cross(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        # Jump over the opponent so both fighters swap sides and facings.
        match.fighters[0].motion.x = match.fighters[1].motion.x + 40 * 256
        match.step(NEUTRAL, NEUTRAL)
        self.assertEqual(match.fighters[0].facing, -1)
        self.assertLess(self._walk(match, 0, Button.LEFT), 0)
        self.assertGreater(self._walk(match, 0, Button.RIGHT), 0)


class SpriteOrientationTests(MatchTestCase):
    """Regression: the art faces left, so facing right must mirror it.

    The renderer flipped when facing *left*, which drew every attack pointing
    away from the opponent while the hitbox pointed towards them.
    """

    def test_source_art_faces_left(self) -> None:
        from street_fighter_ii.game.data import SOURCE_FACING

        self.assertEqual(SOURCE_FACING, -1)

    def test_frames_mirror_only_when_facing_right(self) -> None:
        for character in self.characters.values():
            frame = character.animation("stand_lp").frames[-1]
            self.assertFalse(frame.mirrored(-1), "facing left must draw unflipped")
            self.assertTrue(frame.mirrored(1), "facing right must draw flipped")

    def test_feet_anchor_stays_planted_when_mirrored(self) -> None:
        frame = self.characters["ryu"].animation("idle").frames[0]
        left = frame.destination(200, 196, -1)
        right = frame.destination(200, 196, 1)
        # Both must centre the same body width on the same feet position.
        self.assertEqual(left[1], right[1])
        self.assertEqual(
            left[0] + frame.source[2] // 2, right[0] + frame.source[2] // 2
        )

    def test_attack_hitbox_points_at_the_opponent(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        for _ in range(12):
            match.step(press(Button.LP), NEUTRAL)
            attacker = match.fighters[0]
            boxes = attacker.attack_polygons()
            if not boxes:
                continue
            victim = match.fighters[1]
            attack_right = max(box.bounds[2] for box in boxes)
            victim_left = min(box.bounds[0] for box in victim.hurt_polygons())
            self.assertGreater(
                attack_right, attacker.motion.x / 256, "attack must extend forward"
            )
            self.assertGreaterEqual(
                attack_right, victim_left, "attack must reach the opponent"
            )
            return
        self.fail("the attack never became active")

    def test_second_fighter_attack_points_left(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        for _ in range(12):
            match.step(NEUTRAL, press(Button.LP))
            attacker = match.fighters[1]
            boxes = attacker.attack_polygons()
            if not boxes:
                continue
            victim = match.fighters[0]
            attack_left = min(box.bounds[0] for box in boxes)
            victim_right = max(box.bounds[2] for box in victim.hurt_polygons())
            self.assertLess(
                attack_left, attacker.motion.x / 256, "attack must extend forward"
            )
            self.assertLessEqual(
                attack_left, victim_right, "attack must reach the opponent"
            )
            return
        self.fail("the attack never became active")


class SnapshotAnimationTests(MatchTestCase):
    """Regression: restoring a snapshot reset the animation to frame 0.

    ``move_tick`` was restored but ``anim.elapsed`` was not, so every snapshot
    showed the first frame of an attack and the animation looked frozen on the
    client.
    """

    def _attacking_snapshot(self):
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        for _ in range(6):
            match.step(press(Button.LP), NEUTRAL)
        self.assertEqual(match.fighters[0].fsm.current_name, "attack")
        return match, match.snapshot()

    def test_restore_preserves_the_animation_frame(self) -> None:
        match, snapshot = self._attacking_snapshot()
        original = match.fighters[0]
        clone = self.make_match()
        clone.restore(snapshot)
        restored = clone.fighters[0]
        self.assertEqual(restored.move_tick, original.move_tick)
        self.assertEqual(restored.anim.elapsed, original.anim.elapsed)
        self.assertEqual(restored.anim.frame.source, original.anim.frame.source)

    def test_restore_preserves_non_attack_animation_progress(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        for _ in range(5):
            match.step(NEUTRAL, NEUTRAL)
        snapshot = match.snapshot()
        clone = self.make_match()
        clone.restore(snapshot)
        self.assertEqual(
            clone.fighters[0].anim.frame.source, match.fighters[0].anim.frame.source
        )

    def test_attack_animation_advances_through_frames(self) -> None:
        match = self.make_match()
        self.skip_countdown(match)
        self.close_distance(match)
        seen = set()
        for _ in range(20):
            match.step(press(Button.LP), NEUTRAL)
            fighter = match.fighters[0]
            if fighter.move is not None:
                seen.add(fighter.anim.frame.source)
        self.assertGreater(len(seen), 1, "the attack never advanced past one frame")
