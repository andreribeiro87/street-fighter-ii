"""Application-level integration checks.

These build the real scenes against the headless engine: menu flow, a local
fight driven by the CPU, and a network fight whose client renders authoritative
snapshots.  They catch wiring mistakes that unit tests of individual modules miss.
"""

from __future__ import annotations

import unittest

from street_fighter_ii.controllers.base import KeyboardState
from street_fighter_ii.controllers.cpu import CpuController
from street_fighter_ii.core.services import Services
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


class LocalFightTests(AppHarness):
    def test_cpu_fight_advances_headlessly(self) -> None:
        characters = load_characters()
        fight = FightScene(self.app, characters["ryu"], characters["ken"])
        fight.driver = LocalDriver(
            CpuController("normal", seed=1), CpuController("normal", seed=2)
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
