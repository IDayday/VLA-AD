from pathlib import Path
import sys

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE.parent / "code"))
from common import MAIN_SEED, SEEDS, WORK, case_for, original, read, sha256, write

RUN = PHASE / "work"
TOKENS = """
c20bc41afe0d564e 09bafeccd79e588d f52e5760bf7d5065 532e5fee19875265
3a8931e3cdd451b5 2bac8b1dfb875cbd 26c7d824277759fa 11ceee170b09535e
5a3a2051d2275c10 abb6993b07555f8f e8e67b2b6c5f547b f93f2bdd92cb5acc
8eb1bf4722515ad3 64374889df385bf5 64337bbdd57f5aff 0578374829f75d4f
""".split()


def request(token, variant, text, **metadata):
    path = RUN / "jobs" / token / variant / "request.json"
    row = {"token": token, "variant": variant, "text": text, **metadata}
    if path.exists():
        assert read(path) == row, path
    else:
        write(path, row)
    return path
