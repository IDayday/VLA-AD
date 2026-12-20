"""Within-checkpoint controlled comparisons plus paired follow-up effects."""
import argparse
from pathlib import Path
import controls
from primary import path, pair, save, read, intervals, delta
from guide_pairs import paired


def analyze(dest, epoch, prev):
    assert epoch in (20, 50, 100, 150, 200) and prev < epoch
    controls.main(dest, epoch)
    save(dest, "guide-paired", paired(epoch))
    for name in ["B", "D0"]:
        save(dest, name, read(path(name, 19, epoch) / "report.json"))
    save(dest, "IL", read(controls.root / "mini-control/IL/report.json"))
    for j, which in enumerate(["natural", "turn"]):
        last, matrix = pair(19, epoch, j)
        earlier, _ = pair(19, prev, j)
        changes = {}
        for name in ["B", "D0", "D0-B"]:
            changes[name] = intervals(delta(last[name], earlier[name]))
        save(
            dest,
            which + "-time",
            dict(
                start=prev,
                stop=epoch,
                changes=changes,
                previous={k: intervals(v) for k, v in earlier.items()},
                paired_F=matrix,
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    cli.add_argument("--epoch", type=int, required=True)
    cli.add_argument("--prev", type=int, required=True)
    analyze(**vars(cli.parse_args()))
