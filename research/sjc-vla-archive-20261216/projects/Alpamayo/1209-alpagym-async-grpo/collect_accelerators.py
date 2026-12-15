"""Collect per-card PPU readings for the warm training windows of DLC trials."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time


RELEASE = Path('/mnt/data/alpasim/0.197.0-ppu22/alpagym/releases/20261209-nurec-l3')
sys.path.insert(0, str(RELEASE))
from telemetry import DEVICE, USAGE


def read_cards():
    response = subprocess.run(['ppu-smi'], check=True, capture_output=True, text=True, timeout=4)
    current = None
    cards = {}
    for line in response.stdout.splitlines():
        ident = DEVICE.match(line)
        if ident:
            current = int(ident[1])
        usage = USAGE.search(line)
        if current is not None and usage:
            cards[current] = (int(usage[2]), int(usage[1]))
            current = None
    return cards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pod')
    parser.add_argument('output', type=Path)
    parser.add_argument('stop_file', type=Path)
    parser.add_argument('--seconds', type=int, default=4500)
    a = parser.parse_args()
    if a.pod != socket.gethostname() or a.seconds < 1:
        parser.error('Provide the expected pod name and a positive time limit')
    deadline = time.monotonic() + a.seconds
    with a.output.open('x', buffering=1) as stream:
        while time.monotonic() < deadline and not a.stop_file.exists():
            started = time.monotonic()
            try:
                cards = read_cards()
            except (OSError, subprocess.SubprocessError):
                cards = {}
            stream.write(json.dumps({'t': time.time(), 'cards': cards}, separators=(',', ':')) + '\n')
            time.sleep(max(.08, 1 - (time.monotonic() - started)))


if __name__ == '__main__':
    main()
