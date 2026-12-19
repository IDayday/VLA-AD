"""Historical node A training throughput in windows that include a validation."""
import json, os, sys
from pathlib import Path

p = Path(os.environ["P1"]) / "formal"


def observe(run, first, windows):
    events = [
        json.loads(l) for l in (p / run / "progress.jsonl").read_text().splitlines()
    ]
    steps = {e["step"]: e for e in events if e["phase"] == "train"}
    epochs = {e["step"]: e for e in events if e["phase"] == "epoch"}
    assert sum(e["phase"] == "ready" for e in events) == 1
    # Seven 100-update intervals including one shortened last batch and one validation.
    out = []
    for i in range(windows):
        a = first + i * 700
        b = a + 700
        cross = [s for s in epochs if a < s <= b]
        assert len(cross) == 1
        out.append(
            dict(
                start=a,
                end=b,
                epoch=epochs[cross[0]]["epoch"],
                elapsed_a=steps[a]["elapsed"],
                elapsed_b=steps[b]["elapsed"],
                rows=(700 * 128 - 8),
            )
        )
    return out


def main():
    single = {run: observe(run, 100, 1) for run in ("B-19", "D0-19")}
    dual = {
        run: observe(run, first, 5)
        for run, first in [
            ("B-19", 4900),
            ("D0-19", 4900),
            ("D10-19", 3800),
            ("neg-19", 3800),
        ]
    }

    def rates(a):
        job = {}
        for name, rows in a.items():
            job[name] = sum(x["rows"] for x in rows) / sum(
                x["elapsed_b"] - x["elapsed_a"] for x in rows
            )
        return dict(
            records=a, job_rows_s=job, node_rows_per_card_s=sum(job.values()) / 16
        )

    x, y = rates(single), rates(dual)
    result = dict(
        single=x, double=y, ratio=y["node_rows_per_card_s"] / x["node_rows_per_card_s"]
    )
    print(
        x["job_rows_s"],
        y["job_rows_s"],
        x["node_rows_per_card_s"],
        y["node_rows_per_card_s"],
        result["ratio"],
    )
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
