"""Checks for the collision pipeline.

These are deliberately small and dependency-free: hull normalisation, SAT as the
overlap decision, GJK distance cross-checked against an independent polygon
distance, swept SAT catching tunnelling, and the broad phase against brute force.
"""

from __future__ import annotations

import random
import unittest

from street_fighter_ii.collision import (
    CollisionWorld,
    Polygon,
    convex_hull,
    gjk_distance,
    overlap,
    polygon_distance_reference,
    sweep_and_prune,
    time_of_impact,
)
from street_fighter_ii.collision.world import Collider


class HullTests(unittest.TestCase):
    def test_hull_orders_points_counter_clockwise(self) -> None:
        hull = convex_hull([(0, 0), (2, 0), (2, 2), (0, 2), (1, 1)])
        self.assertEqual(len(hull), 4)
        self.assertNotIn((1.0, 1.0), hull)
        area = 0.0
        for index, point in enumerate(hull):
            nxt = hull[(index + 1) % len(hull)]
            area += point[0] * nxt[1] - nxt[0] * point[1]
        self.assertGreater(area, 0.0, "hull must be counter-clockwise")

    def test_collinear_points_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            convex_hull([(0, 0), (1, 1), (2, 2)])

    def test_duplicate_points_are_collapsed(self) -> None:
        hull = convex_hull([(0, 0), (0, 0), (3, 0), (3, 2), (0, 2)])
        self.assertEqual(len(hull), 4)


class SeparatingAxisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.left = Polygon.box(0, 0, 10, 10)
        self.right = Polygon.box(5, 0, 10, 10)

    def test_overlap_reports_normal_and_penetration(self) -> None:
        contact = overlap(self.left, self.right)
        self.assertIsNotNone(contact)
        assert contact is not None
        self.assertAlmostEqual(contact.penetration, 5.0, places=5)
        self.assertGreater(contact.normal[0], 0.0)

    def test_contact_normal_points_from_first_to_second(self) -> None:
        contact = overlap(self.right, self.left)
        assert contact is not None
        self.assertLess(contact.normal[0], 0.0)

    def test_separated_boxes_have_no_contact(self) -> None:
        far = Polygon.box(50, 0, 10, 10)
        self.assertIsNone(overlap(self.left, far))

    def test_touching_boxes_count_as_contact_with_zero_penetration(self) -> None:
        touching = Polygon.box(10, 0, 10, 10)
        contact = overlap(self.left, touching)
        assert contact is not None
        self.assertLessEqual(contact.penetration, 1e-6)

    def test_containment_is_detected(self) -> None:
        outer = Polygon.box(0, 0, 20, 20)
        inner = Polygon.box(8, 8, 4, 4)
        contact = overlap(outer, inner)
        assert contact is not None
        self.assertGreater(contact.penetration, 3.0)


class GjkTests(unittest.TestCase):
    def test_known_separation(self) -> None:
        first = Polygon.box(0, 0, 2, 2)
        second = Polygon.box(5, 0, 2, 2)
        result = gjk_distance(first, second)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.distance, 3.0, places=4)

    def test_distance_is_symmetric(self) -> None:
        first = Polygon.box(0, 0, 4, 2)
        second = Polygon.box(9, 3, 3, 3)
        forward = gjk_distance(first, second).distance
        backward = gjk_distance(second, first).distance
        self.assertAlmostEqual(forward, backward, places=4)

    def test_witness_points_bracket_the_gap(self) -> None:
        first = Polygon.box(0, 0, 2, 2)
        second = Polygon.box(6, 0, 2, 2)
        result = gjk_distance(first, second)
        self.assertAlmostEqual(result.point_a[0], 2.0, places=4)
        self.assertAlmostEqual(result.point_b[0], 6.0, places=4)

    def test_matches_independent_reference_on_random_convex_pairs(self) -> None:
        rng = random.Random(7)
        for _ in range(60):
            first = self._random_polygon(rng)
            second = self._random_polygon(rng)
            expected = polygon_distance_reference(first.points, second.points)
            actual = gjk_distance(first, second).distance
            self.assertAlmostEqual(
                actual, expected, places=3, msg=f"{first.points} vs {second.points}"
            )

    def test_overlapping_shapes_report_zero_distance(self) -> None:
        first = Polygon.box(0, 0, 10, 10)
        second = Polygon.box(4, 4, 10, 10)
        self.assertAlmostEqual(gjk_distance(first, second).distance, 0.0, places=3)

    @staticmethod
    def _random_polygon(generator: random.Random) -> Polygon:
        x = generator.uniform(-40, 40)
        y = generator.uniform(-40, 40)
        width = generator.uniform(2, 10)
        height = generator.uniform(2, 10)
        return Polygon.from_points(
            [
                (x, y),
                (x + width, y + height * 0.2),
                (x + width, y + height),
                (x, y + height * 0.8),
            ]
        )


class ContinuousCollisionTests(unittest.TestCase):
    def test_fast_object_is_caught_crossing_a_target(self) -> None:
        attacker = Polygon.box(0, 0, 2, 2)
        target = Polygon.box(8, 0, 2, 2)
        toi = time_of_impact(attacker, (10.0, 0.0), target)
        assert toi is not None
        self.assertAlmostEqual(toi, 0.6, places=5)

    def test_receding_object_never_hits(self) -> None:
        attacker = Polygon.box(0, 0, 2, 2)
        target = Polygon.box(8, 0, 2, 2)
        self.assertIsNone(time_of_impact(attacker, (-10.0, 0.0), target))

    def test_parallel_motion_misses(self) -> None:
        attacker = Polygon.box(0, 0, 2, 2)
        target = Polygon.box(0, 20, 2, 2)
        self.assertIsNone(time_of_impact(attacker, (10.0, 0.0), target))

    def test_already_overlapping_reports_zero(self) -> None:
        first = Polygon.box(0, 0, 5, 5)
        second = Polygon.box(1, 1, 5, 5)
        self.assertEqual(time_of_impact(first, (1.0, 0.0), second), 0.0)

    def test_moving_target_relative_translation(self) -> None:
        attacker = Polygon.box(0, 0, 2, 2)
        target = Polygon.box(10, 0, 2, 2)
        # Attacker moves +6 and target moves -6; closing speed 12, gap 8.
        toi = time_of_impact(attacker, (6.0, 0.0), target, (-6.0, 0.0))
        assert toi is not None
        self.assertAlmostEqual(toi, 8.0 / 12.0, places=5)


class BroadPhaseTests(unittest.TestCase):
    def test_candidates_match_brute_force(self) -> None:
        random.seed(11)
        boxes = []
        for index in range(40):
            x = random.uniform(0, 100)
            y = random.uniform(0, 100)
            boxes.append(
                (index, (x, y, x + random.uniform(1, 12), y + random.uniform(1, 12)))
            )
        found = {candidate.key() for candidate in sweep_and_prune(boxes)}
        expected = set()
        for i, first in enumerate(boxes):
            for j in range(i + 1, len(boxes)):
                second = boxes[j]
                if (
                    first[1][2] >= second[1][0]
                    and second[1][2] >= first[1][0]
                    and first[1][3] >= second[1][1]
                    and second[1][3] >= first[1][1]
                ):
                    expected.add((min(first[0], second[0]), max(first[0], second[0])))
        self.assertEqual(found, expected)


class CollisionWorldTests(unittest.TestCase):
    def test_roles_filter_pairs(self) -> None:
        world = CollisionWorld()
        hurt = Polygon.box(0, 0, 20, 40)
        attack = Polygon.box(5, 10, 10, 10)
        world.add(Collider(owner=0, kind="hurt", shape=hurt))
        world.add(Collider(owner=1, kind="hurt", shape=hurt.translated(2, 0)))
        self.assertEqual(world.collide(), [], "two hurtboxes must not collide")
        world.clear()
        world.add(Collider(owner=0, kind="hurt", shape=hurt))
        world.add(Collider(owner=1, kind="attack", shape=attack))
        hits = world.collide()
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0].hit)

    def test_swept_pair_is_reported(self) -> None:
        world = CollisionWorld()
        previous = Polygon.box(0, 0, 2, 2)
        current = Polygon.box(20, 0, 2, 2)
        world.add(Collider(0, "attack", current, previous))
        world.add(Collider(1, "hurt", Polygon.box(10, 0, 4, 4)))
        hits = world.collide()
        self.assertEqual(len(hits), 1)
        self.assertIsNotNone(hits[0].toi)

    def test_tiny_fast_projectile_is_caught_by_the_sweep(self) -> None:
        # A 4 px fireball covering 54 px in one tick: both end poses leave the
        # body free, so only the swept projectile/hurt pair can report a hit.
        world = CollisionWorld()
        previous = Polygon.box(4, 70, 4, 4)
        current = Polygon.box(58, 70, 4, 4)
        hurt = Polygon.box(20, 40, 36, 56)
        self.assertIsNone(overlap(current, hurt), "the end pose must miss")
        world.add(Collider(0, "projectile", current, previous))
        world.add(Collider(1, "hurt", hurt))
        hits = world.collide()
        self.assertEqual(len(hits), 1)
        self.assertIsNotNone(hits[0].toi)


if __name__ == "__main__":
    unittest.main()
