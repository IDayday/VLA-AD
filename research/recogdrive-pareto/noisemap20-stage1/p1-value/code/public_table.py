"""One row per paired primary comparison. No scene identifiers or private inputs."""
import csv
import json
import math
from pathlib import Path
import sys

METRICS = (
    "PDMS",
    "R",
    "F",
    "NC",
    "DAC",
    "TTC",
    "progress",
    "pass90",
    "pass_below80",
    "hit",
    "feasible_hit",
)
MOVES = ("switch", "lost_F", "gained_F")


def create(root, dest):
    fields = [
        "epoch",
        "training_seed",
        "fold",
        "logs",
        "frames",
        "keys",
        "model",
        "against",
    ]

    def labels(name):
        return [name + s for s in ("", "_low", "_high")]

    for k in (*METRICS, *MOVES):
        fields += labels(k)
        if k in METRICS:
            fields += labels("delta_" + k)

    def put(row, name, measure):
        if measure is not None:
            assert len(measure) == 3 and all(map(math.isfinite, measure))
            for col, val in zip(labels(name), measure):
                row[col] = f"{100*val:.5f}"

    with dest.open("w", newline="") as out:
        wr = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        wr.writeheader()
        for folder in sorted(
            (p for p in root.iterdir() if p.is_dir() and p.name.isdigit()),
            key=lambda p: int(p.name),
        ):
            d = json.loads((folder / "one.json").read_text())
            for fold in ("dev", "dev_turn", "natural", "turn"):
                q = d[fold]
                for name, r in q["models"].items():
                    for comp, against in [
                        ("vs_first", "D0"),
                        ("vs_B", "B"),
                        ("vs_D10", "D10"),
                        ("vs_D0hr", "D0hr"),
                    ]:
                        if comp not in r:
                            continue
                        diff = r[comp]
                        row = dict(
                            epoch=int(folder.name),
                            training_seed=19,
                            fold=fold,
                            logs=q["logs"],
                            frames=q["scenes"],
                            keys=q["key_count"],
                            model=name,
                            against=against,
                        )
                        for k in METRICS:
                            put(row, k, r["level"].get(k))
                            put(row, "delta_" + k, diff.get(k))
                        for k in MOVES:
                            put(row, k, (r if comp == "vs_first" else diff).get(k))
                        wr.writerow(row)


if __name__ == "__main__":
    create(Path(__file__).resolve().parents[1], Path(sys.argv[1]))
