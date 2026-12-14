"""Bevy backend checks that never open a window.

The real render path needs a GPU/window, so these cover the two places where a
regression would be silent: the logical-key table the game relies on, and the
``hosts_loop`` hand-off that keeps the shared while-loop from fighting winit.
"""

from __future__ import annotations

import unittest
from typing import Any, cast

from pybevy.input import KeyCode

from street_fighter_ii.engine import keys as logical
from street_fighter_ii.engine.bevy_engine import _KEY_MAP, BevyEngine
from street_fighter_ii.engine.headless import HeadlessEngine
from street_fighter_ii.game.app import App, AppConfig, TitleScene
from street_fighter_ii.game.assets import AssetCatalogue
from street_fighter_ii.game.rules import LOGICAL_HEIGHT, LOGICAL_WIDTH, TICKS_PER_SECOND

TICK = 1.0 / TICKS_PER_SECOND


class BevyKeyMapTests(unittest.TestCase):
    def test_every_logical_key_the_game_uses_is_reachable(self) -> None:
        # The pygame backend maps SDL constants; this one maps KeyCode.  A
        # missing entry silently swallows input, so check the whole surface
        # the engine's keys module defines.
        produced = set(_KEY_MAP.values())
        for name in (
            "left",
            "right",
            "up",
            "down",
            "enter",
            "escape",
            "space",
            "backspace",
            "tab",
            "f1",
        ):
            logical_name = getattr(logical, f"KEY_{name.upper()}")
            self.assertIn(logical_name, produced, f"{logical_name} unmapped")

    def test_player_one_letters_are_mapped(self) -> None:
        self.assertTrue(set(logical.P1_KEYS.values()) <= set(_KEY_MAP.values()))

    def test_collect_input_turns_pressed_keycodes_into_engine_events(self) -> None:
        # Mirrors the Bevy `Update` system's input pump without a window.
        class FakeKeys:
            def get_just_pressed(self):
                return [KeyCode.KeyA, KeyCode.ArrowLeft]

            def get_just_released(self):
                return [KeyCode.Enter]

        engine = BevyEngine()
        engine.collect_input(cast("Any", FakeKeys()))
        self.assertEqual(
            [(event.kind, event.key) for event in engine.poll_events()],
            [
                ("key_down", "a"),
                ("key_down", logical.KEY_LEFT),
                ("key_up", logical.KEY_ENTER),
            ],
        )


class HostedLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = HeadlessEngine()
        self.engine.open("test", LOGICAL_WIDTH, LOGICAL_HEIGHT)
        self.assets = AssetCatalogue(self.engine)
        self.assets.load()
        self.app = App(self.engine, self.assets, AppConfig(mode="cpu"))
        self.app.set_scene(TitleScene(self.app))
        self.app._apply_pending()

    def test_bevy_engine_opts_out_of_the_shared_loop(self) -> None:
        # App.run() branches on this flag.  If it flipped, App.run would call
        # GameLoop.run and compete with winit for the event loop.
        self.assertTrue(BevyEngine.hosts_loop)
        self.assertFalse(HeadlessEngine().hosts_loop)

    def test_one_hosted_frame_runs_one_simulated_tick_and_draws(self) -> None:
        frames_before = self.engine.frames
        self.assertTrue(self.app._host_frame(TICK))
        self.assertEqual(self.app.loop.ticks_this_frame, 1)
        self.assertEqual(self.engine.frames, frames_before + 1)

    def test_hosted_frame_stops_after_quit(self) -> None:
        self.app.running = False
        self.assertFalse(self.app._host_frame(TICK))


if __name__ == "__main__":
    unittest.main()
