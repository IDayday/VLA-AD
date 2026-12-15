"""Use the original full-horizon SFT filter on independent NAVTEST logs."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import random

from poollib.common import atomic, read, sha
from prepare import INDEX, one_log

ROOT = Path(__file__).resolve().parent
STAGE = ROOT.parent


def main():
    source = read(STAGE / "records/data.json")
    train_path = STAGE / "data/NAVTRAIN.json"
    assert sha(INDEX) == source["binding_sha256"] and sha(train_path) == source["sha256"]
    binding = read(INDEX)
    test = [binding["rows"][i] for i in binding["indices"]["TEST"]]
    train = read(train_path)
    groups = defaultdict(list)
    for row in test:
        groups[row["raw_path"]].append(("TEST", row["token"], row["frame_index"], row["sensor_root"]))
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    keep, excluded = [], []
    with ProcessPoolExecutor(4) as pool:
        for selected, rejected in pool.map(partial(one_log, out=out), groups.items()):
            keep.extend([token, log, frame] for _, token, log, frame in selected)
            excluded.extend(rejected)
    keep.sort()
    assert len(keep) + len(excluded) == len(test) == 12146
    assert {r[0] for r in keep} | {r[1] for r in excluded} == {r["token"] for r in test}
    assert not {r[0] for r in keep}.intersection(r[0] for r in train)
    sessions = {r["token"]: r["session"] for r in binding["rows"]}
    assert not {sessions[r[0]] for r in keep}.intersection(sessions[r[0]] for r in train)
    test_index = STAGE.parents[1] / "1127-batch4-edge-navsim-posttraining/selection/index/TEST.json"
    assert {tuple(r) for r in read(test_index)} == {(r["token"],r["log_name"],r["frame_index"]) for r in test}
    probe = sorted(random.Random(42).sample(train, 4096))
    atomic(out / "TEST.json", keep)
    atomic(out / "TRAIN_PROBE.json", probe)
    atomic(out / "excluded.json", excluded)
    atomic(out / "sessions.json", {r[0]: sessions[r[0]] for r in keep + probe})
    receipt = dict(status="PASS", navtest=len(keep), sessions=len({sessions[r[0]] for r in keep}),
                   excluded=dict(Counter(r[-1] for r in excluded)), train_probe=len(probe), seed=42,
                   navtest_sha=sha(test_index), train_sha=sha(train_path),
                   manifests={f: sha(out / f) for f in ["TEST.json", "TRAIN_PROBE.json", "sessions.json"]})
    atomic(ROOT / "data.json", receipt)
    print(receipt)


if __name__ == "__main__":
    main()
