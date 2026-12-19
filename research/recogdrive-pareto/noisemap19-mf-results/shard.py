"""Split by log, keep order within each slice, link only preselected logs."""
import argparse, os, json
from pathlib import Path
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("fold")
p.add_argument("n", type=int)
args = p.parse_args()
d = Path(os.environ["WORK"])
data = Path(os.environ["DATASET"])
tokens = (d / (args.fold + ".txt")).read_text().splitlines()
src = json.loads((Path(os.environ["PILOT82"]) / "samples.json").read_text())
idlog = {r["token"]: r["log"] for r in src["natural"]}
groups = defaultdict(list)
for token in tokens:
    groups[idlog[token]].append(token)
parts = [[] for _ in range(args.n)]
for log in sorted(groups, key=lambda l: -len(groups[l])):
    min(parts, key=len).extend(groups[log])
for j, part in enumerate(parts):
    dest = d / (args.fold + "-parts") / str(j)
    logs = dest / "data/navsim_logs/trainval"
    logs.mkdir(exist_ok=True, parents=True)

    def link(a, b):
        assert a.exists(), a
        if not b.exists():
            b.symlink_to(a)
        assert b.resolve() == a.resolve()

    for name in ["maps", "sensor_blobs"]:
        link(data / name, dest / "data" / name)
    for l in {idlog[t] + ".pkl" for t in part}:
        link(data / "navsim_logs/trainval" / l, logs / l)
    (dest / (args.fold + ".txt")).write_text(
        "".join(t + "\n" for t in tokens if t in part)
    )
print(args.fold, len(tokens), len(groups), list(map(len, parts)))
