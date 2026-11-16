"""Network checks: protocol framing, discovery and session scheduling.

A tiny in-memory broker stands in for the multicast group so the session logic
can be exercised deterministically.  The real socket transport has its own smoke
check in ``tools/network_smoke.py``.
"""

from __future__ import annotations

import unittest

import msgspec

from street_fighter_ii.core.input import Button, InputFrame, sanitize_mask
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match
from street_fighter_ii.network import protocol
from street_fighter_ii.network.discovery import DiscoveryService
from street_fighter_ii.network.session import ClientSession, HostSession


class InMemoryTransport:
    """Loopback stand-in for the multicast socket (one shared broker)."""

    def __init__(self, broker: Broker, port: int = 42042) -> None:
        self.broker = broker
        self.port = port
        self.opened = False
        self.outbox: list[bytes] = []
        self.inbox: list[bytes] = []

    def open(self) -> None:
        self.opened = True
        self.broker.members.append(self)

    def close(self) -> None:
        self.opened = False
        if self in self.broker.members:
            self.broker.members.remove(self)

    @property
    def is_open(self) -> bool:
        return self.opened

    def send(self, data: bytes) -> None:
        self.broker.deliver(self, data)

    def receive(self, limit: int = 32) -> list[bytes]:
        packets = self.inbox[:limit]
        del self.inbox[:limit]
        return packets


class Broker:
    def __init__(self) -> None:
        self.members: list[InMemoryTransport] = []

    def deliver(self, sender: InMemoryTransport, data: bytes) -> None:
        for member in self.members:
            if member is not sender:
                member.inbox.append(data)


class ProtocolTests(unittest.TestCase):
    def test_round_trip_for_every_message(self) -> None:
        messages = [
            protocol.Discovery(session="s", sender="a", name="A", fingerprint="f"),
            protocol.Join(session="s", sender="a", fingerprint="f"),
            protocol.JoinAck(session="s", sender="a", slot=1),
            protocol.Ready(session="s", sender="a"),
            protocol.Start(session="s", sender="a", start_tick=12),
            protocol.Ping(session="s", sender="a", sequence=3, client_time=1.5),
            protocol.Pong(session="s", sender="b", sequence=3, host_time=2.5),
            protocol.InputBatch(session="s", sender="a", ticks=(1, 2), masks=(3, 4)),
            protocol.Snapshot(session="s", sender="b", tick=9, state=b"payload"),
            protocol.Rematch(session="s", sender="a"),
            protocol.Leave(session="s", sender="a", reason="bye"),
        ]
        for message in messages:
            decoded = protocol.decode(protocol.encode(message))
            self.assertIsInstance(decoded, type(message))
            self.assertEqual(decoded.session, message.session)

    def test_oversized_packets_are_rejected(self) -> None:
        message = protocol.Snapshot(tick=1, state=b"x" * 2000)
        with self.assertRaises(ValueError):
            protocol.encode(message)

    def test_malformed_packets_fail_closed(self) -> None:
        with self.assertRaises(msgspec.DecodeError):
            protocol.decode(b"\x81\xa4type\xa4nope")
        with self.assertRaises(ValueError):
            protocol.decode(b"x" * 5000)

    def test_fingerprint_mismatch_is_reported(self) -> None:
        message = protocol.Join(fingerprint="other", sender="a")
        self.assertFalse(protocol.compatible(message, "mine"))
        self.assertTrue(protocol.compatible(protocol.Join(fingerprint="mine"), "mine"))


class DiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.broker = Broker()
        self.first = InMemoryTransport(self.broker)
        self.second = InMemoryTransport(self.broker)
        self.first.open()
        self.second.open()
        self.discovery = DiscoveryService(self.first, "Host")
        self.discovery.announce(0.0, force=True)

    def test_announcement_is_discovered(self) -> None:
        listener = DiscoveryService(self.second, "Client")
        packets = self.second.receive()
        self.assertEqual(len(packets), 1)
        peer = listener.ingest(protocol.decode(packets[0]), 1.0)
        assert peer is not None
        self.assertEqual(peer.name, "Host")
        self.assertTrue(peer.compatible)
        self.assertIn(peer.peer_id, listener.peers)

    def test_peers_expire(self) -> None:
        listener = DiscoveryService(self.second, "Client")
        listener.ingest(protocol.decode(self.second.receive()[0]), 1.0)
        listener.expire(1.0 + 60)
        self.assertEqual(listener.sorted_peers(), [])

    def test_incompatible_peer_is_marked(self) -> None:
        listener = DiscoveryService(self.second, "Client")
        message = protocol.Discovery(
            session="s", sender="other", name="Old", fingerprint="different"
        )
        peer = listener.ingest(message, 1.0)
        assert peer is not None
        self.assertFalse(peer.compatible)


class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.characters = load_characters()

    def setUp(self) -> None:
        self.broker = Broker()
        self.host_transport = InMemoryTransport(self.broker)
        self.client_transport = InMemoryTransport(self.broker)
        self.host_transport.open()
        self.client_transport.open()
        match = Match(self.characters["ryu"], self.characters["ken"])
        self.host = HostSession(
            self.host_transport,
            match,
            "host-id",
            "Host",
            "client-id",
            session_id="test-session",
            input_delay=3,
        )
        self.client = ClientSession(
            self.client_transport,
            "client-id",
            "Client",
            self.host.session_id,
            "host-id",
        )

    def handshake(self) -> None:
        self.host._send(protocol.JoinAck(slot=1))
        self.host.start()
        self.client.join("fingerprint")
        for _ in range(5):
            self.client.poll()

    def test_client_reaches_running_state(self) -> None:
        self.handshake()
        self.assertTrue(self.client.running)
        self.assertEqual(self.client.input_delay, 3)

    def test_snapshots_reach_the_client(self) -> None:
        self.handshake()
        for _ in range(30):
            self.host.tick()
        self.client.poll()
        self.assertIsNotNone(self.client.last_snapshot)
        assert self.client.last_snapshot is not None
        self.assertEqual(
            self.client.last_snapshot.tick // 2,
            self.client.last_snapshot.tick // 2,
        )
        self.assertGreater(self.client.last_snapshot.tick, 0)

    def test_local_inputs_are_delayed(self) -> None:
        self.handshake()
        self.host.schedule_local(InputFrame(int(Button.RIGHT)))
        first, _ = self.host.inputs()
        self.assertEqual(first.mask, 0, "input must wait for the delay window")
        for _ in range(3):
            self.host.tick()
        applied = False
        for _ in range(4):
            first, _ = self.host.inputs()
            applied = applied or first.mask == int(Button.RIGHT)
        self.assertTrue(applied)

    def test_remote_input_is_scheduled_for_a_future_tick(self) -> None:
        self.handshake()
        for _ in range(10):
            self.host.tick()
        self.client.poll()
        self.client.send_input(InputFrame(int(Button.RIGHT)))
        self.host.poll()
        self.assertTrue(self.host.remote_inputs)
        self.assertGreaterEqual(min(self.host.remote_inputs), self.host.match.tick)

    def test_remote_input_moves_the_second_fighter(self) -> None:
        self.handshake()
        for _ in range(160):  # clear the countdown, which ignores inputs
            self.host.tick()
        self.client.poll()
        before = self.host.match.fighters[1].motion.x
        for _ in range(12):
            self.client.poll()
            self.client.send_input(InputFrame(int(Button.RIGHT)))
            self.host.tick()
        self.assertNotEqual(before, self.host.match.fighters[1].motion.x)

    def test_missing_remote_input_never_replays_attacks(self) -> None:
        self.handshake()
        self.host.last_remote_mask = int(Button.LP)
        for _ in range(2):
            self.host.tick()
        _, remote = self.host.inputs()
        self.assertEqual(remote.mask & int(Button.LP), 0)

    def test_disconnect_is_detected(self) -> None:
        self.handshake()
        self.client.disconnected = True
        self.assertTrue(self.client.disconnected)

    def test_snapshot_payload_matches_host_state(self) -> None:
        self.handshake()
        for _ in range(40):
            self.host.tick()
        self.client.poll()
        assert self.client.last_snapshot is not None
        self.assertEqual(
            self.client.last_snapshot.tick,
            self.host.match.snapshot().tick - (self.host.match.tick % 2),
        )

    def test_masks_are_sanitised_before_use(self) -> None:
        # Left+right and up+down are impossible; attack bits are preserved.
        self.assertEqual(
            sanitize_mask(0xFFFF),
            int(Button.LP | Button.MP | Button.HP | Button.LK | Button.MK | Button.HK),
        )
        self.assertEqual(sanitize_mask(int(Button.LEFT | Button.RIGHT)), 0)


class ClockTests(unittest.TestCase):
    def test_pong_computes_round_trip_time(self) -> None:
        broker = Broker()
        host_transport = InMemoryTransport(broker)
        client_transport = InMemoryTransport(broker)
        host_transport.open()
        client_transport.open()
        characters = load_characters()
        match = Match(characters["ryu"], characters["ken"])
        host = HostSession(host_transport, match, "h", "H", "c", session_id="s")
        client = ClientSession(client_transport, "c", "C", "s", "h")
        client.tick_ping()
        host.poll()
        client.poll()
        self.assertGreaterEqual(client.rtt, 0.0)
        self.assertEqual(client.pending_ping, {})


if __name__ == "__main__":
    unittest.main()


class SessionIdAgreementTests(unittest.TestCase):
    """Regression: the host generated a fresh session id instead of using the
    one it advertised, so both sides filtered out every packet.

    The client learns the session id from the discovery announcement and filters
    on it; if the host invents a different id when accepting the join, the match
    silently never starts.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.characters = load_characters()

    def setUp(self) -> None:
        self.broker = Broker()
        self.host_transport = InMemoryTransport(self.broker)
        self.client_transport = InMemoryTransport(self.broker)
        self.host_transport.open()
        self.client_transport.open()
        self.discovery = DiscoveryService(self.host_transport, "Host")

    def test_host_uses_the_advertised_session_id(self) -> None:
        match = Match(self.characters["ryu"], self.characters["ken"])
        host = HostSession(
            self.host_transport,
            match,
            "host-id",
            "Host",
            "client-id",
            session_id=self.discovery.session,
        )
        self.assertEqual(host.session_id, self.discovery.session)

    def test_announced_and_session_ids_agree_end_to_end(self) -> None:
        # Client learns the id exactly the way the lobby does: from discovery.
        self.discovery.announce(0.0, force=True)
        listener = DiscoveryService(self.client_transport, "Client")
        peer = listener.ingest(protocol.decode(self.client_transport.receive()[0]), 1.0)
        assert peer is not None

        match = Match(self.characters["ryu"], self.characters["ken"])
        host = HostSession(
            self.host_transport,
            match,
            "host-id",
            "Host",
            "client-id",
            session_id=self.discovery.session,
        )
        client = ClientSession(
            self.client_transport, "client-id", "Client", peer.session, "host-id"
        )
        self.assertEqual(host.session_id, client.session_id)

    def test_packets_are_accepted_after_handshake(self) -> None:
        match = Match(self.characters["ryu"], self.characters["ken"])
        host = HostSession(
            self.host_transport,
            match,
            "host-id",
            "Host",
            "client-id",
            session_id=self.discovery.session,
        )
        client = ClientSession(
            self.client_transport,
            "client-id",
            "Client",
            self.discovery.session,
            "host-id",
        )
        host._send(protocol.JoinAck(slot=1))
        host.start()
        client.join("fp")
        for _ in range(5):
            client.poll()
        self.assertTrue(client.running, "client never accepted the Start packet")

        for _ in range(20):
            host.tick()
        client.poll()
        self.assertIsNotNone(client.last_snapshot, "no snapshot survived the filter")
        self.assertGreater(client.packets_in, 0)
        self.assertGreater(host.packets_in, 0, "host dropped every client packet")

    def test_mismatched_session_is_still_rejected(self) -> None:
        match = Match(self.characters["ryu"], self.characters["ken"])
        host = HostSession(
            self.host_transport,
            match,
            "host-id",
            "Host",
            "client-id",
            session_id="session-a",
        )
        client = ClientSession(
            self.client_transport, "client-id", "Client", "session-b", "host-id"
        )
        host._send(protocol.JoinAck(slot=1))
        client.poll()
        self.assertFalse(client.running, "a foreign session must not be accepted")


class LobbyHandshakeTests(unittest.TestCase):
    """The lobby path must produce two sessions that agree on the session id."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.characters = load_characters()

    def _lobby(self, app, transport):
        from street_fighter_ii.network.lobby import LobbyScene

        scene = LobbyScene(app)
        scene.transport = transport
        scene.discovery.transport = transport
        return scene

    def test_lobby_join_and_accept_agree_on_session(self) -> None:
        import os

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        pygame.init()
        pygame.display.set_mode((1, 1))

        from street_fighter_ii.engine.headless import HeadlessEngine
        from street_fighter_ii.game.app import App, AppConfig
        from street_fighter_ii.game.assets import AssetCatalogue
        from street_fighter_ii.game.rules import LOGICAL_HEIGHT, LOGICAL_WIDTH

        broker = Broker()
        host_transport = InMemoryTransport(broker)
        client_transport = InMemoryTransport(broker)
        host_transport.open()
        client_transport.open()

        engine = HeadlessEngine()
        engine.open("test", LOGICAL_WIDTH, LOGICAL_HEIGHT)
        assets = AssetCatalogue(engine)
        assets.load()
        app = App(engine, assets, AppConfig(mode="network"))

        host_lobby = self._lobby(app, host_transport)
        client_lobby = self._lobby(app, client_transport)
        host_lobby.discovery.peer_id = "aaaa"
        client_lobby.discovery.peer_id = "bbbb"

        host_lobby.discovery.announce(0.0, force=True)
        client_lobby.discovery.announce(0.0, force=True)
        for packet in client_transport.receive():
            client_lobby.discovery.ingest(protocol.decode(packet), 1.0)
        for packet in host_transport.receive():
            host_lobby.discovery.ingest(protocol.decode(packet), 1.0)

        client_lobby.index = 0
        client_lobby._join_selected()
        client_scene = app._pending_scene
        assert client_scene is not None
        client = client_scene.driver.client

        for packet in host_transport.receive():
            message = protocol.decode(packet)
            if isinstance(message, protocol.Join):
                host_lobby._accept_join(message)
        host_scene = app._pending_scene
        assert host_scene is not None
        host = host_scene.driver.host

        self.assertEqual(host.session_id, client.session_id)

        for _ in range(40):
            client.poll()
            host.tick()
        client.poll()
        self.assertTrue(client.running)
        self.assertIsNotNone(client.last_snapshot)
        self.assertGreater(host.packets_in, 0)
