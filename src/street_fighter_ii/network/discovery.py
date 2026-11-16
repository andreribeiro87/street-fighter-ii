"""Lobby discovery over multicast.

Every instance announces itself a few times per second and keeps a table of the
announcements it hears.  A peer disappears after a timeout, and a fingerprint
mismatch marks it incompatible instead of offering a doomed match.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from street_fighter_ii.game.rules import DISCOVERY_INTERVAL, PEER_TIMEOUT
from street_fighter_ii.network import protocol
from street_fighter_ii.network.transport import MulticastTransport, TransportError


def rules_fingerprint() -> str:
    """Short hash of the data that must match before two builds can play."""
    digest = hashlib.sha256()
    assets = Path(__file__).resolve().parent.parent.parent.parent / "assets"
    for name in ("animations.json",):
        path = assets / name
        if path.exists():
            digest.update(path.read_bytes())
    digest.update(b"sf2-rules-v1")
    return digest.hexdigest()[:16]


@dataclass
class Peer:
    peer_id: str
    name: str
    session: str
    fingerprint: str
    port: int
    last_seen: float
    compatible: bool = True

    def label(self) -> str:
        return self.name if self.compatible else f"{self.name} (different version)"


@dataclass
class DiscoveryService:
    transport: MulticastTransport
    name: str
    fingerprint: str = field(default_factory=rules_fingerprint)
    role: str = "host"
    peer_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    session: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    peers: dict[str, Peer] = field(default_factory=dict)
    error: str = ""
    _last_announce: float = 0.0

    def announce(self, now: float, *, force: bool = False) -> None:
        if not force and now - self._last_announce < DISCOVERY_INTERVAL:
            return
        self._last_announce = now
        message = protocol.Discovery(
            session=self.session,
            sender=self.peer_id,
            name=self.name,
            fingerprint=self.fingerprint,
            role=self.role,
            port=self.transport.port,
        )
        try:
            self.transport.send(protocol.encode(message))
        except TransportError as error:
            self.error = str(error)

    def ingest(self, message: protocol.Message, now: float) -> Peer | None:
        if not isinstance(message, protocol.Discovery):
            return None
        if not protocol.supported(message):
            # Different wire format: never offer it as a joinable peer.
            return None
        if message.sender == self.peer_id:
            return None
        peer = Peer(
            peer_id=message.sender,
            name=message.name or "Player",
            session=message.session,
            fingerprint=message.fingerprint,
            port=message.port or self.transport.port,
            last_seen=now,
            compatible=message.fingerprint == self.fingerprint,
        )
        self.peers[peer.peer_id] = peer
        return peer

    def expire(self, now: float) -> None:
        for peer_id in [
            peer_id
            for peer_id, peer in self.peers.items()
            if now - peer.last_seen > PEER_TIMEOUT
        ]:
            del self.peers[peer_id]

    def sorted_peers(self) -> list[Peer]:
        return sorted(self.peers.values(), key=lambda peer: peer.name.lower())

    def reset(self) -> None:
        self.peers.clear()
        self.error = ""


def now_seconds() -> float:
    return time.monotonic()
