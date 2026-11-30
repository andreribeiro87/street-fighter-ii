"""Host/client network session on top of the multicast transport.

The host is the only authority: it runs the match, schedules both players'
inputs a few ticks ahead and broadcasts snapshots.  The client never invents
damage; it sends inputs for a *future host tick* and renders the snapshots it
receives.  Clock offset is estimated with four-timestamp ping/pong exchanges so
input labels stay aligned even when the two machines' monotonic clocks differ.
"""

from __future__ import annotations

import time

import msgspec

from street_fighter_ii.core.input import (
    ATTACK_BITS,
    NEUTRAL_FRAME,
    InputFrame,
    sanitize_mask,
)
from street_fighter_ii.game.match import Match, MatchSnapshot, Phase
from street_fighter_ii.game.rules import (
    INPUT_DELAY_TICKS,
    INPUT_LOOKAHEAD_TICKS,
    PEER_TIMEOUT,
    SNAPSHOT_INTERVAL_TICKS,
)
from street_fighter_ii.network import protocol
from street_fighter_ii.network.transport import MulticastTransport, TransportError

#: Lower sorts first when a poll returns several packets.
_PRIORITY = {
    "Leave": 0,
    "JoinAck": 0,
    "Start": 0,
    "Ready": 0,
    "Rematch": 0,
    "Pong": 0,
    "Ping": 0,
    "InputBatch": 1,
    "Snapshot": 3,
}


class SessionBase:
    def __init__(
        self,
        transport: MulticastTransport,
        session_id: str,
        peer_id: str,
        name: str,
    ) -> None:
        self.transport = transport
        self.session_id = session_id
        self.peer_id = peer_id
        self.name = name
        self.rtt = 0.0
        self.last_peer_activity = time.monotonic()
        self.packets_in = 0
        self.packets_out = 0
        self.incompatible_packets = 0
        # Tick-validation counters (see the resilience table in docs).
        self.stale_snapshots = 0
        self.rejected_inputs = 0
        self.stale_pongs = 0
        self.stale_inputs = 0
        self.disconnected = False
        self.error = ""

    # -- plumbing ------------------------------------------------------------
    def _send(self, message: protocol.Message) -> None:
        message.session = self.session_id
        message.sender = self.peer_id
        try:
            self.transport.send(protocol.encode(message))
            self.packets_out += 1
        except (TransportError, ValueError) as error:
            self.error = str(error)

    def _incoming(self) -> list[protocol.Message]:
        messages: list[protocol.Message] = []
        for packet in self.transport.receive():
            try:
                message = protocol.decode(packet)
            except ValueError, TypeError, msgspec.DecodeError:
                continue
            if not protocol.supported(message):
                # A peer running a different wire format is not a participant,
                # even if it shares our session id.
                self.incompatible_packets += 1
                continue
            if message.sender == self.peer_id:
                continue
            if message.session != self.session_id:
                continue
            messages.append(message)
            self.packets_in += 1
            self.last_peer_activity = time.monotonic()
        if time.monotonic() - self.last_peer_activity > PEER_TIMEOUT:
            self.disconnected = True
        # Session control and inputs outrank replaceable snapshots, so a burst of
        # snapshots can never starve the traffic that keeps the match running.
        messages.sort(key=lambda item: _PRIORITY.get(type(item).__name__, 1))
        return messages

    @property
    def status(self) -> str:
        if self.disconnected:
            return "connection lost"
        if self.error:
            return self.error
        return f"RTT {self.rtt * 1000:.0f} ms · packets {self.packets_in}/{self.packets_out}"


class HostSession(SessionBase):
    """Authoritative side: owns the match and the input schedule."""

    def __init__(
        self,
        transport: MulticastTransport,
        match: Match,
        peer_id: str,
        name: str,
        client_peer: str,
        session_id: str,
        input_delay: int = INPUT_DELAY_TICKS,
    ) -> None:
        # The session id must be the one already advertised in discovery: the
        # client filters every packet by it, so generating a fresh id here makes
        # both sides silently drop each other's traffic.
        super().__init__(transport, session_id, peer_id, name)
        self.match = match
        self.client_peer = client_peer
        self.input_delay = input_delay
        self.remote_inputs: dict[int, int] = {}
        self.local_inputs: dict[int, int] = {}
        self.last_remote_mask = 0
        self._last_snapshot_tick = 0
        self._started = False

    # -- handshake -----------------------------------------------------------
    def start(self) -> None:
        self._send(
            protocol.Start(
                start_tick=self.match.tick + 60,
                input_delay=self.input_delay,
                first_character=self.match.fighters[0].character.key,
                second_character=self.match.fighters[1].character.key,
            )
        )
        self._started = True

    def poll(self) -> None:
        for message in self._incoming():
            if isinstance(message, protocol.InputBatch):
                horizon = self.match.tick + INPUT_LOOKAHEAD_TICKS
                for tick, mask in zip(message.ticks, message.masks, strict=False):
                    # Only ticks the simulation can still reach are queued;
                    # past ticks are already decided and absurd future ticks
                    # would grow the map forever.
                    if self.match.tick <= tick <= horizon:
                        self.remote_inputs.setdefault(tick, sanitize_mask(mask))
                    else:
                        self.rejected_inputs += 1
            elif isinstance(message, protocol.Ping):
                self._send(
                    protocol.Pong(
                        sequence=message.sequence,
                        client_time=message.client_time,
                        host_time=time.monotonic(),
                        host_tick=self.match.tick,
                    )
                )
            elif isinstance(message, protocol.Leave):
                self.disconnected = True
            elif isinstance(message, protocol.Rematch):
                self.match.reset()

    # -- simulation ----------------------------------------------------------
    def schedule_local(self, input_frame: InputFrame) -> None:
        self.local_inputs[self.match.tick + self.input_delay] = input_frame.mask

    def inputs(self) -> tuple[InputFrame, InputFrame]:
        tick = self.match.tick
        local_mask = self.local_inputs.pop(tick, NEUTRAL_FRAME.mask)
        remote_mask = self.remote_inputs.pop(tick, None)
        if remote_mask is None:
            self.stale_inputs += 1
            # Hold movement/guard briefly, but never replay attack buttons.
            remote_mask = self.last_remote_mask & ~int(ATTACK_BITS)
        else:
            self.last_remote_mask = remote_mask
        return InputFrame(local_mask), InputFrame(remote_mask)

    def tick(self) -> None:
        self.poll()
        first, second = self.inputs()
        self.match.step(first, second)
        if self.match.tick - self._last_snapshot_tick >= SNAPSHOT_INTERVAL_TICKS:
            self._last_snapshot_tick = self.match.tick
            self._send(
                protocol.Snapshot(tick=self.match.tick, state=self.match.snapshot())
            )
        for stale in [
            tick for tick in self.local_inputs if tick < self.match.tick - 30
        ]:
            del self.local_inputs[stale]
        for stale in [
            tick for tick in self.remote_inputs if tick < self.match.tick - 30
        ]:
            del self.remote_inputs[stale]

    @property
    def simulates(self) -> bool:
        return True

    def close(self) -> None:
        try:
            self._send(protocol.Leave(reason="host left"))
        finally:
            self.transport.close()


class ClientSession(SessionBase):
    """Replica side: sends inputs ahead and renders authoritative snapshots."""

    def __init__(
        self,
        transport: MulticastTransport,
        peer_id: str,
        name: str,
        session_id: str,
        host_peer: str,
    ) -> None:
        super().__init__(transport, session_id, peer_id, name)
        self.host_peer = host_peer
        self.host_tick = 0
        self.host_tick_at_snapshot = 0
        self.snapshot_received_at = 0.0
        self.last_snapshot: MatchSnapshot | None = None
        self.first_snapshot_tick = 0
        self._applied_tick = -1
        self.input_delay = INPUT_DELAY_TICKS
        self.pending_ping: dict[int, float] = {}
        self.next_ping_sequence = 1
        self.last_pong_sequence = 0
        self.running = False

    def join(self, fingerprint: str) -> None:
        self._send(protocol.Join(fingerprint=fingerprint, name=self.name))

    def _estimated_host_tick(self) -> int:
        if self.host_tick_at_snapshot == 0:
            return 0
        elapsed = int((time.monotonic() - self.snapshot_received_at) * 60)
        return self.host_tick_at_snapshot + elapsed

    def poll(self) -> None:
        for message in self._incoming():
            if isinstance(message, protocol.JoinAck):
                self._send(protocol.Ready())
            elif isinstance(message, protocol.Start):
                self.input_delay = message.input_delay
                self.host_tick = message.start_tick
                self.running = True
            elif isinstance(message, protocol.Snapshot):
                snapshot = message.state
                if snapshot is None:
                    continue
                newest = (
                    self.last_snapshot.tick
                    if self.last_snapshot is not None
                    else self._applied_tick
                )
                if snapshot.tick <= newest:
                    # Late/duplicated snapshot: applying it would rewind the
                    # client and corrupt the host-tick estimate.
                    self.stale_snapshots += 1
                    continue
                if not self.first_snapshot_tick:
                    self.first_snapshot_tick = snapshot.tick
                self.last_snapshot = snapshot
                self.host_tick_at_snapshot = snapshot.tick
                self.snapshot_received_at = time.monotonic()
            elif isinstance(message, protocol.Pong):
                now = time.monotonic()
                if message.sequence <= self.last_pong_sequence:
                    self.stale_pongs += 1
                    continue
                self.last_pong_sequence = message.sequence
                if message.client_time in self.pending_ping:
                    self.pending_ping.pop(message.client_time, None)
                    # RTT is the only clock figure the scheduler needs: input
                    # ticks are estimated from snapshot arrival, not wall clocks.
                    self.rtt = max(0.0, now - message.client_time)
            elif isinstance(message, protocol.Leave):
                self.disconnected = True

    def send_input(self, input_frame: InputFrame) -> None:
        host_tick = self._estimated_host_tick()
        if host_tick <= 0:
            return
        target = host_tick + self.input_delay + 1
        ticks = tuple(range(target, target + 3))
        masks = (input_frame.mask,) * 3
        self._send(protocol.InputBatch(ticks=ticks, masks=masks))

    def tick_ping(self) -> None:
        now = time.monotonic()
        sequence = self.next_ping_sequence
        self.next_ping_sequence += 1
        self.pending_ping[now] = sequence
        self._send(
            protocol.Ping(sequence=sequence, client_time=now, host_tick=self.host_tick)
        )
        if len(self.pending_ping) > 8:
            oldest = min(self.pending_ping)
            self.pending_ping.pop(oldest, None)

    def apply(self, match: Match) -> None:
        self.poll()
        snapshot = self.last_snapshot
        if snapshot is None:
            return
        # Only restore a *new* snapshot. Re-applying the same one every tick
        # re-forces the fighter FSM and restarts animations, which made attacks
        # render only their first frame on the client.
        if snapshot.tick > self._applied_tick:
            match.restore(snapshot)
            self._applied_tick = snapshot.tick
        else:
            # Between snapshots the client does not simulate, so advance the
            # sprite animation itself or idle/loop animations freeze.
            match.advance_animations()
        if match.phase is Phase.MATCH_OVER:
            self.running = False

    @property
    def simulates(self) -> bool:
        return False

    def close(self) -> None:
        try:
            self._send(protocol.Leave(reason="client left"))
        finally:
            self.transport.close()
