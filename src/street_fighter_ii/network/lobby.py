"""LAN lobby scene and the network match driver.

Flow
----
1. Every instance joins the multicast group and announces itself.
2. A peer list is shown; the lower peer id hosts, so only one side can initiate.
3. Pressing Enter on a peer sends ``Join``; the recipient accepts, sends
   ``JoinAck`` and ``Start``, and both sides switch to the fight.
4. The host runs the authoritative match; the client renders snapshots.
"""

from __future__ import annotations

import time
import uuid

import msgspec

from street_fighter_ii.controllers.base import KeyboardController, KeyboardState
from street_fighter_ii.engine.base import InputEvent
from street_fighter_ii.game.app import FightScene, Scene, observe
from street_fighter_ii.game.match import Match
from street_fighter_ii.game.rules import (
    LOGICAL_HEIGHT,
    LOGICAL_WIDTH,
)
from street_fighter_ii.network import protocol
from street_fighter_ii.network.discovery import (
    DiscoveryService,
    Peer,
)
from street_fighter_ii.network.session import ClientSession, HostSession
from street_fighter_ii.network.transport import MulticastTransport, TransportError

WHITE = (240, 240, 240)
YELLOW = (255, 222, 60)
GREY = (150, 150, 160)
DARK = (16, 16, 22)


class NetworkDriver:
    """Bridges a :class:`HostSession` or :class:`ClientSession` into the fight scene."""

    def __init__(
        self,
        app,
        *,
        host: HostSession | None = None,
        client: ClientSession | None = None,
        keyboard: KeyboardState,
    ) -> None:
        self.app = app
        self.host = host
        self.client = client
        self.keyboard = keyboard
        # The host drives fighter 1 (WASD) and the client drives fighter 2
        # (arrow keys). Reading the wrong player's key map leaves the client
        # sending neutral input forever.
        self.player = 0 if host is not None else 1
        self.controller = KeyboardController(keyboard, self.player)
        self._ping_timer = 0.0
        self._last_error = ""

    @property
    def simulates(self) -> bool:
        return self.host is not None

    def advance(self, match: Match) -> None:
        if self.host is not None:
            local = self.controller.choose_input(
                observe(match, self.host.match.fighters[0].index)
            )
            self.host.schedule_local(local)
            self.host.tick()
            self._last_error = self.host.error
            return
        if self.client is not None:
            self.client.poll()
            local = self.controller.choose_input(observe(match, self.player))
            self.client.send_input(local)
            now = time.monotonic()
            if now - self._ping_timer > 1.0:
                self._ping_timer = now
                self.client.tick_ping()
            self.client.apply(match)
            self._last_error = self.client.error

    def status(self) -> str:
        session = self.host or self.client
        if session is None:
            return ""
        if session.disconnected:
            return "connection lost — Esc to go back"
        return session.status

    @property
    def finished(self) -> bool:
        return bool(self.client and self.client.disconnected)

    def close(self) -> None:
        if self.host is not None:
            self.host.close()
        elif self.client is not None:
            self.client.close()


class LobbyScene(Scene):
    def __init__(self, app) -> None:
        super().__init__(app)
        config = app.config
        self.transport = MulticastTransport(config.group, config.port, config.interface)
        name = config.player_name or f"Player-{uuid.uuid4().hex[:4]}"
        self.discovery = DiscoveryService(transport=self.transport, name=name)
        self.error = ""
        self.index = 0
        self._handed_off = False
        self._last_now = time.monotonic()

    def enter(self) -> None:
        # The lobby is a menu state, so it keeps the title theme going.
        self.app.assets.audio.music("music.title")
        try:
            self.transport.open()
        except TransportError as error:
            self.error = str(error)
            return
        self.discovery.announce(time.monotonic(), force=True)

    def exit(self) -> None:
        if not self._handed_off:
            self.transport.close()

    # -- events --------------------------------------------------------------
    def handle_event(self, event: InputEvent) -> None:
        if event.kind != "key_down":
            return
        if event.key == "escape":
            from street_fighter_ii.game.app import TitleScene

            self.app.set_scene(TitleScene(self.app))
            return
        if event.key in {"w", "up", "a", "left"}:
            self._move(-1)
        elif event.key in {"s", "down", "d", "right"}:
            self._move(1)
        elif event.key in {"enter", "space"}:
            self._join_selected()

    def _move(self, delta: int) -> None:
        peers = self._joinable_peers()
        if not peers:
            return
        self.index = (self.index + delta) % len(peers)

    def _joinable_peers(self) -> list[Peer]:
        return [peer for peer in self.discovery.sorted_peers() if peer.compatible]

    # -- tick ----------------------------------------------------------------
    def tick(self) -> None:
        now = time.monotonic()
        self._last_now = now
        if not self.transport.is_open:
            return
        self.discovery.announce(now)
        for packet in self.transport.receive():
            try:
                message = protocol.decode(packet)
            except ValueError, TypeError, msgspec.DecodeError:
                continue
            if isinstance(message, protocol.Discovery):
                self.discovery.ingest(message, now)
            elif (
                isinstance(message, protocol.Join)
                and message.sender != self.discovery.peer_id
            ):
                self._accept_join(message)
                return
        self.discovery.expire(now)
        peers = self._joinable_peers()
        if self.index >= len(peers):
            self.index = max(0, len(peers) - 1)

    # -- handshake -----------------------------------------------------------
    def _join_selected(self) -> None:
        peers = self._joinable_peers()
        if not peers:
            return
        peer = peers[self.index]
        if self.discovery.peer_id < peer.peer_id:
            # Deterministic host election: the lower id waits to be joined.
            self.error = (
                "This peer will host the match — wait for the other player to join."
            )
            return
        client = ClientSession(
            transport=self.transport,
            peer_id=self.discovery.peer_id,
            name=self.discovery.name,
            session_id=peer.session,
            host_peer=peer.peer_id,
        )
        client.join(self.discovery.fingerprint)
        characters = self.app.assets.characters
        match = Match(characters["ryu"], characters["ken"])
        self._start_network_fight(client=client, match=match)

    def _accept_join(self, message: protocol.Join) -> None:
        if message.fingerprint and message.fingerprint != self.discovery.fingerprint:
            return
        characters = self.app.assets.characters
        match = Match(characters["ryu"], characters["ken"])
        host = HostSession(
            transport=self.transport,
            match=match,
            peer_id=self.discovery.peer_id,
            name=self.discovery.name,
            client_peer=message.sender,
            # Reuse the id this peer has been announcing, so the client's
            # session filter accepts our packets.
            session_id=self.discovery.session,
        )
        host._send(protocol.JoinAck(slot=1, fingerprint=self.discovery.fingerprint))
        host.start()
        self._start_network_fight(host=host, match=match)

    def _start_network_fight(self, *, host=None, client=None, match: Match) -> None:
        self._handed_off = True
        driver = NetworkDriver(
            self.app, host=host, client=client, keyboard=KeyboardState()
        )
        self.app.set_scene(
            FightScene(
                self.app,
                match.fighters[0].character,
                match.fighters[1].character,
                driver=driver,
                role="network",
                match=match,
            )
        )

    # -- render --------------------------------------------------------------
    def render(self) -> None:
        engine = self.app.engine
        engine.begin_frame()
        engine.draw_rect((0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT), DARK)
        engine.draw_text(
            "Local network",
            (LOGICAL_WIDTH // 2, 12),
            size=18,
            color=YELLOW,
            align="center",
        )
        if self.error:
            engine.draw_text(
                self.error,
                (LOGICAL_WIDTH // 2, 34),
                size=10,
                color=(255, 140, 140),
                align="center",
            )
        peers = self._joinable_peers()
        if peers:
            engine.draw_text("Players found:", (20, 56), size=12, color=GREY)
            for position, peer in enumerate(peers[:6]):
                selected = position == self.index
                colour = YELLOW if selected else WHITE
                prefix = "> " if selected else "  "
                engine.draw_text(
                    f"{prefix}{peer.label()}",
                    (28, 74 + position * 16),
                    size=12,
                    color=colour,
                )
        else:
            engine.draw_text(
                "Searching for players on the local network...",
                (LOGICAL_WIDTH // 2, 90),
                size=12,
                color=GREY,
                align="center",
            )
        engine.draw_text(
            f"group {self.discovery.transport.group}:{self.discovery.transport.port}",
            (LOGICAL_WIDTH // 2, 168),
            size=10,
            color=GREY,
            align="center",
        )
        engine.draw_text(
            "Enter to join · Esc to go back",
            (LOGICAL_WIDTH // 2, LOGICAL_HEIGHT - 16),
            size=10,
            color=GREY,
            align="center",
        )
        engine.end_frame()
