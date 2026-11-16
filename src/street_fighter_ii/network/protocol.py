"""Wire protocol for LAN multicast play.

Everything on the wire is a tagged msgspec Struct encoded with msgspec's own
MessagePack format — no JSON, and no hand-rolled nested blobs.  A ``Snapshot``
carries a :class:`MatchSnapshot` Struct directly, so one ``Encoder.encode`` call
serialises the whole message tree and one ``Decoder.decode`` validates it back
into typed objects.

Decoding is bounded by packet size and protocol/session checks in the session
layer before any of it reaches the simulation.
"""

from __future__ import annotations

import msgspec

from street_fighter_ii.game.match import MatchSnapshot
from street_fighter_ii.game.rules import PROTOCOL_VERSION

MAX_PACKET_BYTES = 1200


class Message(msgspec.Struct, tag=True, tag_field="type"):
    """Common envelope: every packet names its protocol, session and sender."""

    version: int = PROTOCOL_VERSION
    session: str = ""
    sender: str = ""


class Discovery(Message):
    """Lobby announcement; also carries the rules fingerprint for compatibility."""

    name: str = ""
    fingerprint: str = ""
    role: str = "host"
    port: int = 0


class Join(Message):
    fingerprint: str = ""
    name: str = ""


class JoinAck(Message):
    slot: int = 1
    fingerprint: str = ""
    rules: str = ""


class Ready(Message):
    pass


class Start(Message):
    start_tick: int = 0
    input_delay: int = 3
    first_character: str = "ryu"
    second_character: str = "ken"
    round_number: int = 1


class Ping(Message):
    sequence: int = 0
    client_time: float = 0.0
    host_tick: int = 0


class Pong(Message):
    sequence: int = 0
    client_time: float = 0.0
    host_time: float = 0.0
    host_tick: int = 0


class InputBatch(Message):
    """Input masks labelled by the host simulation tick they apply to."""

    ticks: tuple[int, ...] = ()
    masks: tuple[int, ...] = ()


class Snapshot(Message):
    """Authoritative match state, carried as a typed Struct (not opaque bytes)."""

    tick: int = 0
    state: MatchSnapshot | None = None


class Rematch(Message):
    pass


class Leave(Message):
    reason: str = ""


AnyMessage = (
    Discovery
    | Join
    | JoinAck
    | Ready
    | Start
    | Ping
    | Pong
    | InputBatch
    | Snapshot
    | Rematch
    | Leave
)

_encoder = msgspec.msgpack.Encoder()
_decoder = msgspec.msgpack.Decoder(type=AnyMessage)


def encode(message: Message) -> bytes:
    data = _encoder.encode(message)
    if len(data) > MAX_PACKET_BYTES:
        raise ValueError(f"packet too large: {len(data)} bytes")
    return data


def decode(data: bytes) -> Message:
    if len(data) > MAX_PACKET_BYTES:
        raise ValueError("packet exceeds size limit")
    return _decoder.decode(data)


def supported(message: Message) -> bool:
    """True when this build understands the message's wire format."""
    return message.version == PROTOCOL_VERSION


def compatible(message: Message, fingerprint: str) -> bool:
    """Protocol *and* rules must match before a peer is worth talking to."""
    if not supported(message):
        return False
    candidate = getattr(message, "fingerprint", "")
    return not candidate or candidate == fingerprint
