"""Keep the two-lane simulator services outside the runtime's ephemeral TCP range."""

from contextlib import ExitStack
from pathlib import Path
import signal
import socket
import sys

import alpa_two_lane_recovery as recovery


PROOF_ROOT = recovery.native.ROOT / 'two-lane-gate-port-retry-v3'
PROOF = PROOF_ROOT / 'accepted.json'
PORT = 29200


def main():
    minimum, maximum = map(int, Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split())
    count = 32 * 16
    if max(PORT, minimum) <= min(PORT + count - 1, maximum):
        raise ValueError('The frozen native-service port block overlaps the actual ephemeral range')
    with ExitStack() as sockets:
        for n in range(count):
            handle = sockets.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            handle.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            handle.bind(('127.0.0.1', PORT + n))
    recovery.RECOVERED_GATE, recovery.ACCEPTED = PROOF_ROOT, PROOF
    if '--port' in sys.argv:
        raise ValueError('The validated port block cannot be overridden')
    sys.argv.extend(('--port', str(PORT)))
    recovery.main()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    main()
