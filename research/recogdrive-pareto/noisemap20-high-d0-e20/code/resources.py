"""Paired observations from two live nodes. No process IDs, names of hosts or payloads."""
from pathlib import Path
import json, sys
from datetime import datetime, timezone
from statistics import mean, median
from collections import Counter


def summarize(path):
    d = json.loads(path.read_text())
    assert len(d) == 25
    names = sorted(d[0]["runs"])
    assert len(names) == 4
    progress = {}
    for k in names:
        steps = [sample["runs"][k]["step"] for sample in d]
        devices = d[0]["runs"][k]["cards"]
        assert len(devices) == 8 and steps[-1] > steps[0] and steps == sorted(steps)
        assert all(t["runs"][k]["cards"] == devices for t in d)
        progress[k] = dict(cards=devices, steps=steps)
    assert Counter(i for v in progress.values() for i in v["cards"]) == {
        j: 2 for j in range(16)
    }
    assert all([c["index"] for c in x["cards"]] == list(range(16)) for x in d)
    cards = sum([t["cards"] for t in d], [])
    counts = dict(Counter(len(c["tasks_mib"]) for c in cards))
    assert len(cards) == 400 and counts == {2: 400}
    util = [c["percent"] for c in cards]
    assert 0 <= min(util) <= max(util) <= 100
    return dict(
        first_utc=datetime.fromtimestamp(d[0]["utc"], timezone.utc).isoformat(),
        seconds=[round(t["utc"] - d[0]["utc"], 2) for t in d],
        progress=progress,
        card_samples=len(cards),
        process_hist=counts,
        mean=mean(util),
        median=median(util),
        min_memory_MiB=min(c["mib"] for c in cards),
        max_memory_MiB=max(c["mib"] for c in cards),
        utilization=[[c["percent"] for c in t["cards"]] for t in d],
    )


if __name__ == "__main__":
    a, b, dest = map(Path, sys.argv[1:])
    result = {k: summarize(v) for k, v in [("A", a), ("B", b)]}
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, status in result.items():
        print(
            name,
            status["seconds"][-1],
            status["mean"],
            status["median"],
            status["min_memory_MiB"],
            status["max_memory_MiB"],
        )
