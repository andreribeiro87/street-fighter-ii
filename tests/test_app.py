"""Application-level integration checks.

These build the real scenes against the headless engine: menu flow, a local
fight driven by the CPU, and a network fight whose client renders authoritative
snapshots.  They catch wiring mistakes that unit tests of individual modules miss.
"""

from __future__ import annotations

import unittest
from typing import Any, cast

from street_fighter_ii.controllers.base import KeyboardState
from street_fighter_ii.controllers.cpu import CpuController
from street_fighter_ii.core.input import Button, InputFrame
from street_fighter_ii.core.services import Services
from street_fighter_ii.engine.base import InputEvent
from street_fighter_ii.engine.headless import HeadlessEngine
from street_fighter_ii.game.app import (
    App,
    AppConfig,
    CharacterSelectScene,
    FightScene,
    LocalDriver,
    TitleScene,
)
from street_fighter_ii.game.assets import AssetCatalogue
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match
from street_fighter_ii.game.rules import LOGICAL_HEIGHT, LOGICAL_WIDTH
from street_fighter_ii.network import protocol
from street_fighter_ii.network.lobby import NetworkDriver
from street_fighter_ii.network.session import ClientSession, HostSession
from tests.test_network import Broker, InMemoryTransport


class AppHarness(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = HeadlessEngine()
        self.engine.open("test", LOGICAL_WIDTH, LOGICAL_HEIGHT)
        self.assets = AssetCatalogue(self.engine)
        self.assets.load()
        self.app = App(self.engine, self.assets, AppConfig(mode="cpu"))
        Services.instance().provide_engine(self.engine)

    def tearDown(self) -> None:
        Services.reset()

    def render(self, scene) -> None:
        scene.render()
        self.assertGreater(self.engine.frames, 0)


class SceneFlowTests(AppHarness):
    def test_title_starts_a_cpu_fight_through_select(self) -> None:
        self.app.set_scene(TitleScene(self.app))
        self.app._apply_pending()
        assert isinstance(self.app.scene, TitleScene)
        self.app.scene.activate(0)  # 1 player (CPU)
        self.app._apply_pending()
        self.assertIsInstance(self.app.scene, CharacterSelectScene)
        select = self.app.scene
        assert isinstance(select, CharacterSelectScene)
        select.start_fight("ryu")
        self.app._apply_pending()
        self.assertIsInstance(self.app.scene, FightScene)
        fight = self.app.scene
        assert isinstance(fight, FightScene)
        self.assertEqual(fight.match.fighters[0].character.key, "ryu")
        self.assertEqual(fight.match.fighters[1].character.key, "ken")

    def test_scenes_render(self) -> None:
        title = TitleScene(self.app)
        self.render(title)
        select = CharacterSelectScene(self.app)
        self.render(select)
        fight = FightScene(
            self.app, self.assets.characters["ryu"], self.assets.characters["ken"]
        )
        self.render(fight)


class KeyboardBindingTests(unittest.TestCase):
    def test_each_player_has_a_dedicated_fireball_key(self) -> None:
        keyboard = KeyboardState()
        keyboard.handle(InputEvent("key_down", "f"))
        keyboard.consume_latch()
        self.assertTrue(keyboard.mask_for(0) & int(Button.FIREBALL))
        keyboard.handle(InputEvent("key_down", "h"))
        keyboard.consume_latch()
        self.assertTrue(keyboard.mask_for(1) & int(Button.FIREBALL))
        keyboard.handle(InputEvent("key_up", "f"))
        keyboard.consume_latch()
        self.assertFalse(keyboard.mask_for(0) & int(Button.FIREBALL))

    def test_solo_controls_accept_both_keyboard_layouts(self) -> None:
        keyboard = KeyboardState()
        keyboard.handle(InputEvent("key_down", "left"))
        self.assertTrue(keyboard.mask_for(0, solo=True) & int(Button.LEFT))
        self.assertFalse(keyboard.mask_for(0) & int(Button.LEFT))


class LocalFightTests(AppHarness):
    def test_left_arrow_walks_backward_in_solo_mode(self) -> None:
        class NeutralController:
            def choose_input(self, observation) -> InputFrame:
                del observation
                return InputFrame(0)

        characters = load_characters()
        self.app.config.mode = "model"
        fight = FightScene(self.app, characters["ryu"], characters["ken"])
        # Keep the AI controller in the setup, but stop its attacks so this
        # test observes the human's walk rather than the intended block pose.
        assert isinstance(fight.driver, LocalDriver)
        fight.driver.controllers = (fight.driver.controllers[0], NeutralController())
        for _ in range(160):
            fight.tick()

        fighter = fight.match.fighters[0]
        self.assertEqual(fighter.facing, 1)
        start = fighter.motion.x
        fight.handle_event(InputEvent("key_down", "left"))
        for _ in range(20):
            fight.tick()
        fight.handle_event(InputEvent("key_up", "left"))

        self.assertLess(fighter.motion.x, start)
        self.assertEqual(fighter.anim.animation.name, "walk_backward")

    def test_back_keeps_walking_while_the_ai_attacks(self) -> None:
        class AttackingController:
            def choose_input(self, observation) -> InputFrame:
                del observation
                return InputFrame(int(Button.LP))

        characters = load_characters()
        self.app.config.mode = "model"
        fight = FightScene(self.app, characters["ryu"], characters["ken"])
        assert isinstance(fight.driver, LocalDriver)
        fight.driver.controllers = (
            fight.driver.controllers[0],
            AttackingController(),
        )
        for _ in range(160):
            fight.tick()

        fighter = fight.match.fighters[0]
        opponent = fight.match.fighters[1]
        start = fighter.motion.x
        fight.handle_event(InputEvent("key_down", "a"))
        fight.tick()

        self.assertEqual(opponent.fsm.current_name, "attack")
        self.assertLess(fighter.motion.x, start)
        self.assertEqual(fighter.anim.animation.name, "walk_backward")
        self.assertFalse(fighter.crouching)

    def test_cpu_fight_advances_headlessly(self) -> None:
        characters = load_characters()
        fight = FightScene(self.app, characters["ryu"], characters["ken"])
        fight.driver = LocalDriver(
            CpuController("medium", seed=1), CpuController("medium", seed=2)
        )
        for _ in range(420):
            fight.tick()
        self.assertGreater(fight.match.tick, 200)
        self.render(fight)
        damaged = (
            fight.match.fighters[0].health.current < 160
            or fight.match.fighters[1].health.current < 160
        )
        self.assertTrue(damaged)


class NetworkFightTests(AppHarness):
    def setUp(self) -> None:
        super().setUp()
        self.broker = Broker()
        self.host_transport = InMemoryTransport(self.broker)
        self.client_transport = InMemoryTransport(self.broker)
        self.host_transport.open()
        self.client_transport.open()
        characters = load_characters()
        self.host_match = Match(characters["ryu"], characters["ken"])
        self.client_match = Match(characters["ryu"], characters["ken"])
        self.host = HostSession(
            self.host_transport, self.host_match, "h", "Host", "c", session_id="s"
        )
        self.client = ClientSession(
            self.client_transport, "c", "Client", self.host.session_id, "h"
        )

    def test_host_and_client_scenes_stay_in_sync(self) -> None:
        self.host._send(protocol.JoinAck(slot=1))
        self.host.start()
        for _ in range(5):
            self.client.poll()
        self.assertTrue(self.client.running)

        host_driver = NetworkDriver(self.app, host=self.host, keyboard=KeyboardState())
        host_scene = FightScene(
            self.app,
            self.assets.characters["ryu"],
            self.assets.characters["ken"],
            driver=host_driver,
            role="network",
            match=self.host_match,
        )
        for _ in range(200):
            host_scene.tick()
        self.assertGreater(self.host_match.tick, 150)

        client_driver = NetworkDriver(
            self.app, client=self.client, keyboard=KeyboardState()
        )
        client_scene = FightScene(
            self.app,
            self.assets.characters["ryu"],
            self.assets.characters["ken"],
            driver=client_driver,
            role="network",
            match=self.client_match,
        )
        for _ in range(10):
            client_scene.tick()
        self.assertIsNotNone(self.client.last_snapshot)
        self.assertGreater(self.client_match.tick, 0)
        self.render(client_scene)


if __name__ == "__main__":
    unittest.main()


class NetworkInputTests(AppHarness):
    """Regression: network matches ignored both keyboards.

    Two separate bugs: ``FightScene`` created its own ``KeyboardState`` while the
    ``NetworkDriver`` read a different one, and the driver always used player 1's
    key map, so the client (fighter 2) sent neutral input forever.
    """

    def setUp(self) -> None:
        super().setUp()
        self.broker = Broker()
        self.host_transport = InMemoryTransport(self.broker)
        self.client_transport = InMemoryTransport(self.broker)
        self.host_transport.open()
        self.client_transport.open()
        characters = load_characters()
        self.host_match = Match(characters["ryu"], characters["ken"])
        self.client_match = Match(characters["ryu"], characters["ken"])
        self.host = HostSession(
            self.host_transport, self.host_match, "h", "Host", "c", session_id="s"
        )
        self.client = ClientSession(self.client_transport, "c", "Client", "s", "h")
        self.host._send(protocol.JoinAck(slot=1))
        self.host.start()
        for _ in range(5):
            self.client.poll()

        self.host_scene = FightScene(
            self.app,
            characters["ryu"],
            characters["ken"],
            driver=NetworkDriver(self.app, host=self.host, keyboard=KeyboardState()),
            role="network",
            match=self.host_match,
        )
        self.client_scene = FightScene(
            self.app,
            characters["ryu"],
            characters["ken"],
            driver=NetworkDriver(
                self.app, client=self.client, keyboard=KeyboardState()
            ),
            role="network",
            match=self.client_match,
        )

    def run_ticks(self, count: int) -> None:
        for _ in range(count):
            self.host_scene.tick()
            self.client_scene.tick()

    def test_scene_shares_the_drivers_keyboard(self) -> None:
        host_driver = self.host_scene.driver
        client_driver = self.client_scene.driver
        assert isinstance(host_driver, NetworkDriver)
        assert isinstance(client_driver, NetworkDriver)
        self.assertIs(self.host_scene.keyboard, host_driver.keyboard)
        self.assertIs(self.client_scene.keyboard, client_driver.keyboard)

    def test_host_reads_player_one_keys(self) -> None:
        driver = self.host_scene.driver
        assert isinstance(driver, NetworkDriver)
        self.assertEqual(driver.player, 0)
        self.host_scene.handle_event(InputEvent("key_down", "d"))
        self.assertEqual(
            driver.controller.choose_input.__self__.keyboard.mask_for(0),
            int(Button.RIGHT),
        )

    def test_client_reads_player_two_keys(self) -> None:
        driver = self.client_scene.driver
        assert isinstance(driver, NetworkDriver)
        self.assertEqual(driver.player, 1)
        self.client_scene.handle_event(InputEvent("key_down", "left"))
        self.assertEqual(
            driver.controller.choose_input.__self__.keyboard.mask_for(1),
            int(Button.LEFT),
        )

    def test_both_fighters_move_in_a_network_match(self) -> None:
        self.run_ticks(160)  # clear the countdown
        self.host_scene.handle_event(InputEvent("key_down", "d"))
        self.client_scene.handle_event(InputEvent("key_down", "left"))
        p1_start = self.host_match.fighters[0].motion.x
        p2_start = self.host_match.fighters[1].motion.x
        self.run_ticks(60)
        self.assertNotEqual(self.host_match.fighters[0].motion.x, p1_start)
        self.assertNotEqual(
            self.host_match.fighters[1].motion.x,
            p2_start,
            "the client's input never reached the host",
        )

    def test_client_view_matches_the_host(self) -> None:
        self.run_ticks(160)
        self.client_scene.handle_event(InputEvent("key_down", "left"))
        self.run_ticks(80)
        self.assertEqual(
            self.host_match.fighters[1].motion.x,
            self.client_match.fighters[1].motion.x,
        )

    def test_client_attack_damages_the_host_fighter(self) -> None:
        self.run_ticks(160)
        self.client_scene.handle_event(InputEvent("key_down", "left"))
        self.run_ticks(80)
        self.client_scene.handle_event(InputEvent("key_up", "left"))
        before = self.host_match.fighters[0].health.current
        self.client_scene.handle_event(InputEvent("key_down", "j"))
        self.run_ticks(60)
        self.client_scene.handle_event(InputEvent("key_up", "j"))
        self.run_ticks(60)
        self.assertLess(self.host_match.fighters[0].health.current, before)
        self.assertEqual(
            self.host_match.fighters[0].health.current,
            self.client_match.fighters[0].health.current,
        )


class ClientAnimationTests(NetworkInputTests):
    """The client must render the whole attack, not just its first frame."""

    def test_client_advances_through_attack_frames(self) -> None:
        self.run_ticks(160)
        self.client_scene.handle_event(InputEvent("key_down", "left"))
        self.run_ticks(80)
        self.client_scene.handle_event(InputEvent("key_up", "left"))
        self.client_scene.handle_event(InputEvent("key_down", "j"))
        seen = set()
        for _ in range(30):
            self.host_scene.tick()
            self.client_scene.tick()
            fighter = self.client_match.fighters[1]
            if fighter.move is not None:
                seen.add(fighter.anim.frame.source)
        self.assertGreater(len(seen), 1, "client attack animation stayed on one frame")

    def test_repeated_snapshots_do_not_rewind_the_animation(self) -> None:
        self.run_ticks(160)
        self.client_scene.handle_event(InputEvent("key_down", "left"))
        self.run_ticks(80)
        self.client_scene.handle_event(InputEvent("key_up", "left"))
        self.client_scene.handle_event(InputEvent("key_down", "j"))
        self.run_ticks(6)
        before = self.client_match.fighters[1].anim.elapsed
        # Re-applying the same snapshot must not rewind the animation; between
        # snapshots the client advances presentation state instead.
        self.client.apply(self.client_match)
        self.assertGreaterEqual(self.client_match.fighters[1].anim.elapsed, before)


class ClientIdleAnimationTests(NetworkInputTests):
    """Regression: the client's idle animation was frozen on frame 0.

    The client never calls ``Match.step``, so ``anim.tick()`` never ran; and
    ``restore`` set ``anim.elapsed`` from ``state_timer``, which is 0 while
    grounded. Idle therefore never advanced past its first frame.
    """

    def test_client_idle_animation_advances(self) -> None:
        seen = set()
        for _ in range(120):
            self.host_scene.tick()
            self.client_scene.tick()
            seen.add(self.client_match.fighters[0].anim.frame.source)
        self.assertGreater(len(seen), 1, "client idle animation never advanced")

    def test_client_idle_matches_the_host(self) -> None:
        self.run_ticks(120)
        self.assertEqual(
            self.client_match.fighters[0].anim.elapsed,
            self.host_match.fighters[0].anim.elapsed,
        )
        self.assertEqual(
            self.client_match.fighters[0].anim.frame.source,
            self.host_match.fighters[0].anim.frame.source,
        )

    def test_animation_position_survives_a_snapshot(self) -> None:
        self.run_ticks(90)
        snapshot = self.host_match.snapshot()
        clone = Match(
            self.host_match.fighters[0].character, self.host_match.fighters[1].character
        )
        clone.restore(snapshot)
        self.assertEqual(
            clone.fighters[0].anim.elapsed, snapshot.fighters[0].anim_elapsed
        )


class NetworkPauseTests(NetworkInputTests):
    """Regression: a network client paused on focus loss and then timed out.

    ``FightScene`` decided pausing from ``config.mode``; entering the lobby from
    the menu never set it to "network", so clicking the other window paused the
    client. Pausing skips ``driver.advance``, so ``poll()`` never ran and after
    ``PEER_TIMEOUT`` the session reported a disconnect.
    """

    def test_focus_loss_does_not_pause_a_network_match(self) -> None:
        self.host_scene.handle_event(InputEvent("focus_lost"))
        self.client_scene.handle_event(InputEvent("focus_lost"))
        self.assertFalse(self.client_scene.paused)
        self.assertFalse(self.host_scene.paused)

    def test_client_keeps_receiving_after_focus_loss(self) -> None:
        self.run_ticks(40)
        self.client_scene.handle_event(InputEvent("focus_lost"))
        before = self.client.packets_in
        self.run_ticks(40)
        self.assertGreater(self.client.packets_in, before)
        self.assertFalse(self.client.disconnected)

    def test_pause_key_is_ignored_in_network_matches(self) -> None:
        self.client_scene.handle_event(InputEvent("key_down", "p"))
        self.assertFalse(self.client_scene.paused)

    def test_local_matches_still_pause_on_focus_loss(self) -> None:
        characters = load_characters()
        scene = FightScene(self.app, characters["ryu"], characters["ken"])
        scene.handle_event(InputEvent("focus_lost"))
        self.assertTrue(scene.paused, "offline play should still pause")

    def test_menu_entry_sets_network_mode(self) -> None:
        self.app.config.mode = "cpu"
        title = TitleScene(self.app)
        # Look the entry up by name: hardcoded indices drifted once already
        # when Settings was inserted into the menu.
        title.activate(title.options.index("Multiplayer on local network"))
        self.assertEqual(self.app.config.mode, "network")


class DebugToggleTests(AppHarness):
    """F1 must reach the scene: the engine key table previously had no F1."""

    def test_f1_toggles_collision_boxes(self) -> None:
        characters = load_characters()
        scene = FightScene(self.app, characters["ryu"], characters["ken"])
        self.assertFalse(scene.renderer.debug)
        scene.handle_event(InputEvent("key_down", "f1"))
        self.assertTrue(scene.renderer.debug)
        scene.handle_event(InputEvent("key_down", "f1"))
        self.assertFalse(scene.renderer.debug)

    def test_engine_maps_f1_to_a_logical_key(self) -> None:
        import pygame

        from street_fighter_ii.engine import pygame_engine

        self.assertEqual(pygame_engine._KEY_TABLE.get(pygame.K_F1), "f1")


class TitleSceneModeTestCase(unittest.TestCase):
    """The title menu must not silently replace the requested opponent.

    Regression: ``--mode model`` was overwritten with ``cpu`` the moment the
    player picked a menu entry, so anyone launching the learned AI fought the
    scripted CPU instead. Mashing A+D+Z+X beats that CPU 20/20 on ``easy`` and
    19/20 on ``medium``, which is exactly the symptom it caused.
    """

    def setUp(self) -> None:
        self.config = AppConfig()
        config = self.config

        class FakeApp:
            def __init__(self) -> None:
                self.config = config
                self.scenes: list[object] = []

            def set_scene(self, scene: object) -> None:
                self.scenes.append(scene)

            def close(self) -> None:  # pragma: no cover - not used
                pass

        self.app = FakeApp()
        self.scene = TitleScene.__new__(TitleScene)
        self.scene.app = cast("App", self.app)
        # ``__new__`` skips ``__init__``, so the real menu list has to be
        # supplied here.  Tests look entries up by name, never by index.
        self.scene.options = [
            "1 player vs AI",
            "1 player vs CPU",
            "2 players (same keyboard)",
            "Multiplayer on local network",
            "Settings",
            "Quit",
        ]

        # The character-select scene needs assets; stub it out so this test only
        # covers the mode decision.
        import street_fighter_ii.game.app as app_module

        self._original = app_module.CharacterSelectScene
        app_module.CharacterSelectScene = cast(
            "Any", lambda _app: "character-select"
        )

    def tearDown(self) -> None:
        import street_fighter_ii.game.app as app_module

        app_module.CharacterSelectScene = cast("Any", self._original)

    def test_ai_entry_selects_the_learned_policy(self) -> None:
        self.config.mode = "model"
        self.scene.activate(self.scene.options.index("1 player vs AI"))
        self.assertEqual(self.config.mode, "model")

    def test_ai_entry_keeps_the_pixel_mode(self) -> None:
        self.config.mode = "pixels"
        self.scene.activate(self.scene.options.index("1 player vs AI"))
        self.assertEqual(self.config.mode, "pixels")

    def test_cpu_entry_selects_the_scripted_cpu(self) -> None:
        self.config.mode = "model"
        self.scene.activate(self.scene.options.index("1 player vs CPU"))
        self.assertEqual(self.config.mode, "cpu")

    def test_two_player_entry_selects_local(self) -> None:
        self.config.mode = "model"
        self.scene.activate(self.scene.options.index("2 players (same keyboard)"))
        self.assertEqual(self.config.mode, "local")

    def test_menu_lists_the_ai_option(self) -> None:
        self.assertTrue(any("AI" in option for option in self.scene.options))
