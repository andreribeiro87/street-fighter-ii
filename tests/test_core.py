"""Core pattern checks: input, motion recognition, FSM and observer."""

from __future__ import annotations

import unittest

from street_fighter_ii.core.command import CommandBuffer, MoveCommand
from street_fighter_ii.core.input import (
    Button,
    InputFrame,
    relative_numpad,
    sanitize_mask,
)
from street_fighter_ii.core.motion import detect_special
from street_fighter_ii.core.observer import EventBus, MatchEvent
from street_fighter_ii.core.state import State, StateMachine


class InputTests(unittest.TestCase):
    def test_conflicting_directions_are_neutralised(self) -> None:
        mask = sanitize_mask(int(Button.LEFT | Button.RIGHT | Button.UP | Button.DOWN))
        self.assertEqual(mask, 0)

    def test_edges_are_computed_from_consecutive_frames(self) -> None:
        previous = InputFrame(0)
        current = InputFrame(int(Button.LP))
        self.assertTrue(current.pressed(previous, Button.LP))
        self.assertFalse(current.pressed(current, Button.LP))
        self.assertFalse(current.released(previous, Button.LP))
        self.assertTrue(previous.released(current, Button.LP))

    def test_relative_direction_mirrors_with_facing(self) -> None:
        self.assertEqual(relative_numpad(6, True), 6)
        self.assertEqual(relative_numpad(6, False), 4)
        self.assertEqual(relative_numpad(3, False), 1)
        self.assertEqual(relative_numpad(5, False), 5)


class MotionTests(unittest.TestCase):
    def test_hadouken_motion(self) -> None:
        directions = [5, 2, 3, 6, 6]
        self.assertEqual(detect_special(directions, True), "hadouken")

    def test_hadouken_motion_mirrored(self) -> None:
        directions = [5, 2, 1, 4, 4]
        self.assertEqual(detect_special(directions, False), "hadouken")

    def test_shoryuken_wins_over_fireball(self) -> None:
        # forward, down, down-forward also contains the fireball's tail.
        directions = [6, 2, 3]
        self.assertEqual(detect_special(directions, True), "shoryuken")

    def test_fireball_branches_on_the_button_family(self) -> None:
        directions = [5, 2, 3, 6, 6]
        self.assertEqual(
            detect_special(directions, True, pressed=int(Button.MK)),
            "mini_hadouken",
        )
        self.assertEqual(
            detect_special([5, 2, 1, 4, 4], False, pressed=int(Button.LK)),
            "mini_hadouken",
        )
        self.assertEqual(
            detect_special(directions, True, pressed=int(Button.LP)),
            "hadouken",
        )
        self.assertEqual(
            detect_special(directions, True, pressed=int(Button.LP | Button.MK)),
            "hadouken",
        )

    def test_holding_a_direction_does_not_create_a_motion(self) -> None:
        self.assertIsNone(detect_special([6, 6, 6, 6], True))

    def test_random_inputs_do_not_fire_specials(self) -> None:
        self.assertIsNone(detect_special([5, 5, 5, 4, 5, 5], True))


class _Counter(State["FakeOwner"]):
    name = "idle"

    def enter(self, owner: FakeOwner) -> None:
        owner.entered.append(self.name)

    def exit(self, owner: FakeOwner) -> None:
        owner.exited.append(self.name)


class _Walk(_Counter):
    name = "walk"


class FakeOwner:
    def __init__(self) -> None:
        self.entered: list[str] = []
        self.exited: list[str] = []


class StateMachineTests(unittest.TestCase):
    def test_transitions_follow_the_table(self) -> None:
        owner = FakeOwner()
        machine = StateMachine(
            [_Counter(), _Walk()],
            "idle",
            {"idle": frozenset({"walk"}), "walk": frozenset()},
        )
        machine.start(owner)
        machine.transition(owner, "walk")
        self.assertEqual(owner.entered, ["idle", "walk"])
        with self.assertRaises(ValueError):
            machine.transition(owner, "idle")

    def test_unknown_initial_state_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            StateMachine([_Counter()], "missing")


class ObserverTests(unittest.TestCase):
    def test_subscribers_receive_matching_kinds(self) -> None:
        bus = EventBus()
        received: list[str] = []
        bus.subscribe("hit", lambda event: received.append(event.kind))
        bus.subscribe(None, lambda event: received.append("all:" + event.kind))
        bus.publish(MatchEvent(kind="hit", value=5))
        bus.publish(MatchEvent(kind="blocked"))
        self.assertEqual(set(received), {"hit", "all:hit", "all:blocked"})

    def test_history_is_bounded(self) -> None:
        bus = EventBus()
        for index in range(300):
            bus.publish(MatchEvent(kind="tick", value=index))
        self.assertLessEqual(len(bus.history), 256)


class CommandTests(unittest.TestCase):
    def test_buffer_keeps_only_the_newest_commands(self) -> None:
        buffer = CommandBuffer(capacity=2)
        for direction in range(4):
            buffer.push(MoveCommand(direction))
        self.assertEqual(len(buffer), 2)
        self.assertEqual(buffer.pop().direction, 2)
        self.assertEqual(buffer.pop().direction, 3)
        self.assertIsNone(buffer.pop())


if __name__ == "__main__":
    unittest.main()
