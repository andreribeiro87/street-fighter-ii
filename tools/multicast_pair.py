"""Two-process multicast handshake check.

Starts one process per role so the real kernel multicast path is exercised
across process boundaries (two sockets in one process can hide bugs):

    python tools/multicast_pair.py host   --port 42060 &
    python tools/multicast_pair.py client --port 42060

Both print ``RESULT: ok`` when the Join/JoinAck exchange completed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import msgspec

from street_fighter_ii.game.rules import DEFAULT_MULTICAST_GROUP
from street_fighter_ii.network import protocol
from street_fighter_ii.network.transport import MulticastTransport


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("host", "client"))
    parser.add_argument("--group", default=DEFAULT_MULTICAST_GROUP)
    parser.add_argument("--port", type=int, default=42060)
    parser.add_argument("--interface", default="")
    parser.add_argument("--timeout", type=float, default=8.0)
    args = parser.parse_args()

    transport = MulticastTransport(args.group, args.port, args.interface)
    transport.open()
    session = "pair-test"
    deadline = time.monotonic() + args.timeout
    ok = False
    try:
        if args.role == "host":
            while time.monotonic() < deadline:
                transport.send(
                    protocol.encode(
                        protocol.Discovery(session=session, sender="host", name="Host")
                    )
                )
                for packet in transport.receive():
                    try:
                        message = protocol.decode(packet)
                    except ValueError, TypeError, msgspec.DecodeError:
                        continue
                    if isinstance(message, protocol.Join):
                        transport.send(
                            protocol.encode(
                                protocol.JoinAck(session=session, sender="host", slot=1)
                            )
                        )
                        print("host: join received, ack sent")
                        ok = True
                        break
                if ok:
                    break
                time.sleep(0.2)
        else:
            while time.monotonic() < deadline:
                for packet in transport.receive():
                    try:
                        message = protocol.decode(packet)
                    except ValueError, TypeError, msgspec.DecodeError:
                        continue
                    if isinstance(message, protocol.Discovery):
                        transport.send(
                            protocol.encode(
                                protocol.Join(
                                    session=session, sender="client", name="Client"
                                )
                            )
                        )
                        print("client: discovery received, join sent")
                    elif isinstance(message, protocol.JoinAck):
                        # The ack can arrive while we are still probing.
                        print("client: join ack received")
                        ok = True
                if ok:
                    break
                time.sleep(0.2)
    finally:
        transport.close()
    print("RESULT:", "ok" if ok else "failed")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
