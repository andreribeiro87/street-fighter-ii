"""UDP multicast transport.

One socket sends and receives on the configured group.  The transport is
non-blocking, bounded per poll and tolerant of a missing interface (the game
reports the failure instead of hanging).  TTL is 1 so packets stay on the local
network, which is the only place multicast is routed reliably for this project.
"""

from __future__ import annotations

import socket
import struct
from typing import Protocol

from street_fighter_ii.game.rules import MAX_PACKET_BYTES


class TransportError(RuntimeError):
    pass


class Transport(Protocol):
    """What the network code needs from a transport.

    ``MulticastTransport`` is the real one; tests inject an in-memory
    stand-in with the same shape.
    """

    group: str
    port: int

    @property
    def is_open(self) -> bool: ...

    def open(self) -> None: ...

    def close(self) -> None: ...

    def send(self, data: bytes) -> None: ...

    def receive(self, limit: int = 32) -> list[bytes]: ...


class MulticastTransport:
    def __init__(
        self,
        group: str,
        port: int,
        interface: str = "",
        *,
        ttl: int = 1,
        loopback: bool = True,
    ) -> None:
        self.group = group
        self.port = port
        self.interface = interface
        self.ttl = ttl
        self.loopback = loopback
        self._socket: socket.socket | None = None

    # -- lifecycle -----------------------------------------------------------
    def open(self) -> None:
        if self._socket is not None:
            return
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, self.ttl)
            sock.setsockopt(
                socket.IPPROTO_IP,
                socket.IP_MULTICAST_LOOP,
                1 if self.loopback else 0,
            )
            if self.interface:
                packed = socket.inet_aton(self.interface)
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, packed)
            # Multicast receivers bind INADDR_ANY; binding the interface's own
            # unicast address silently filters the group traffic on macOS.
            sock.bind(("", self.port))
            membership = struct.pack(
                "4s4s",
                socket.inet_aton(self.group),
                socket.inet_aton(self.interface or "0.0.0.0"),
            )
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
            sock.setblocking(False)
            self._socket = sock
        except OSError as error:  # pragma: no cover - environment dependent
            raise TransportError(f"multicast unavailable: {error}") from error

    def close(self) -> None:
        if self._socket is not None:
            try:
                self._socket.close()
            finally:
                self._socket = None

    @property
    def is_open(self) -> bool:
        return self._socket is not None

    # -- traffic -------------------------------------------------------------
    def send(self, data: bytes) -> None:
        if self._socket is None:
            raise TransportError("transport is not open")
        if len(data) > MAX_PACKET_BYTES:
            raise ValueError("refusing to send oversized packet")
        try:
            self._socket.sendto(data, (self.group, self.port))
        except OSError as error:
            raise TransportError(f"send failed: {error}") from error

    def receive(self, limit: int = 32) -> list[bytes]:
        if self._socket is None:
            return []
        packets: list[bytes] = []
        for _ in range(limit):
            try:
                data, _address = self._socket.recvfrom(2048)
            except BlockingIOError:
                break
            except OSError:
                break
            if len(data) <= MAX_PACKET_BYTES:
                packets.append(data)
        return packets
