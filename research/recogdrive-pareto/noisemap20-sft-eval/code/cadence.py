"""Single definition of one-based SFT evaluation checkpoints."""
import json
from pathlib import Path

POLICY = json.loads(Path(__file__).with_name("eval-defaults.json").read_text())


def epochs(end):
    assert isinstance(end, int) and end > 0
    points = {e for e in POLICY["early_epochs"] if 1 <= e <= end}
    points.update(range(POLICY["start"], end + 1, POLICY["interval"]))
    if POLICY["include_final"]:
        points.add(end)
    return tuple(sorted(points))


if __name__ == "__main__":
    import sys

    print(*epochs(int(sys.argv[1])))
