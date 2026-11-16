"""Real-socket multicast smoke test.

Runs a host and a client session in one process over the actual UDP multicast
group, performs the handshake and advances a short match.  Useful to confirm that
the machine's network allows multicast before trying two computers.

Usage::

    python tools/network_smoke.py [--interface 192.168.1.10] [--group ...] [--port 42042]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from street_fighter_ii.core.input import Button, InputFrame
from street_fighter_ii.game.data import load_characters
from street_fighter_ii.game.match import Match
from street_fighter_ii.game.rules import (
    DEFAULT_MULTICAST_GROUP,
    DEFAULT_MULTICAST_PORT,
)
from street_fighter_ii.network import protocol
from street_fighter_ii.network.discovery import (
    rules_fingerprint,
)
from street_fighter_ii.network.session import ClientSession, HostSession
from street_fighter_ii.network.transport import MulticastTransport


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", default=DEFAULT_MULTICAST_GROUP)
    parser.add_argument("--port", type=int, default=DEFAULT_MULTICAST_PORT + 10)
    parser.add_argument("--interface", default="")
    parser.add_argument("--ticks", type=int, default=90)
    args = parser.parse_args()

    host_transport = MulticastTransport(args.group, args.port, args.interface)
    client_transport = MulticastTransport(args.group, args.port, args.interface)
    host_transport.open()
    client_transport.open()

    characters = load_characters()
    match = Match(characters["ryu"], characters["ken"])
    host = HostSession(
        host_transport, match, "host-id", "Host", "client-id", session_id="smoke"
    )
    client = ClientSession(client_transport, "client-id", "Client", "smoke", "host-id")

    host._send(protocol.JoinAck(slot=1, fingerprint=rules_fingerprint()))
    host.start()
    for _ in range(50):
        client.poll()
        if client.running:
            break
        time.sleep(0.01)
    assert client.running, "client never received Start"

    for _ in range(args.ticks):
        client.poll()
        client.send_input(InputFrame(int(Button.RIGHT)))
        host.schedule_local(InputFrame(int(Button.LEFT)))
        host.tick()
        time.sleep(1 / 60)

    client.poll()
    snapshot_tick = client.last_snapshot.tick if client.last_snapshot else -1
    print(f"handshake=ok phase={match.phase.value} host_tick={match.tick}")
    print(f"snapshot_tick={snapshot_tick} rtt_ms={client.rtt * 1000:.1f}")
    print(f"packets host_in/out={host.packets_in}/{host.packets_out}")
    print(f"packets client_in/out={client.packets_in}/{client.packets_out}")
    ok = snapshot_tick > 0 and client.packets_in > 0
    host.close()
    client.close()
    print("RESULT:", "ok" if ok else "failed")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
