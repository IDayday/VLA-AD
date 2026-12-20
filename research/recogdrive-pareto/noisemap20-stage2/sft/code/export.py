"""Read the existing official training and validation logs. Do not select on fold 2."""
import argparse, csv, hashlib, json, os
from pathlib import Path
from checkpoints import read, scan
from compare import per_log, intervals
import numpy as np


def save(dst, data):
    dst.write_text(
        json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


def export(out, cache):
    scan(cache)
    out.mkdir(exist_ok=True, parents=True)
    ledger, history, scores, paths = {}, [], [], {}
    for label in ("A-19", "B-19", "C-19", "B-37", "D0-19", "neg-19", "D10-19", "High"):
        root = Path(os.environ["QROOT" if label == "High" else "P1"])
        run = "D0-19" if label == "High" else label
        src = root / "sota" / run
        idx = read(src / "index.json")
        f = root / "formal" / run
        config = read(f / "config.json")
        assert idx["selection"] == "val_loss" and not idx["pending"]
        log = {}
        for l in (f / "progress.jsonl").read_text().splitlines():
            t = json.loads(l)
            if t["phase"] == "epoch" and t["epoch"] <= idx["latest_epoch"]:
                log[t["epoch"]] = t
        assert sorted(log) == list(range(1, idx["latest_epoch"] + 1))
        for e, t in log.items():
            m = t["metrics"]
            history.append(
                [label, e, t["step"], m["val/loss_epoch"], m["train/loss_epoch"]]
            )
        pins = {}
        for e in idx["snapshots"]:
            (a,) = src.glob(f"epoch{e:03d}-step*-*.json")
            r = read(a)
            assert read(cache / (label + "-" + r["sha256"] + ".json")) == [
                r,
                (src / r["file"]).stat().st_mtime_ns,
            ]
            pins[e] = r
        info = ledger[label] = dict(
            config=config, status=idx, milestones=pins, reports={}
        )
        for e in idx["scored"]:
            folder = root / "curves" / str(e) / run
            legacy = root / "epoch1" / run.split("-")[0]
            if (
                e == 1
                and run in ["B-19", "D0-19"]
                and (legacy / "report.json").exists()
            ):
                folder = legacy
            report = folder / "report.json"
            d = read(report)
            info["reports"][e] = hashlib.sha256(report.read_bytes()).hexdigest()
            if e >= 100:
                paths.setdefault(e, {})[label] = folder
            for k, split in [("1-0", "dev"), ("2-0", "natural"), ("2-1", "turn")]:
                v = d[k]
                a = v["solo"]
                c = v["coverage"]["0-64"]
                h = v["control"]
                pair = h["paired"]
                cond = config["arm"] not in ("A", "B")
                scores.append(
                    [
                        label,
                        e,
                        e * 665,
                        split,
                        h["scenes"],
                        h["logs"],
                        h["keys"],
                        pair["frames"],
                        a["PDMS"],
                        a["F"],
                        a["progress"],
                        c["classes"],
                        c["F"],
                        pair["both_correct"] if cond else None,
                        pair["stable_pair"] if cond and h["keys"] == 2 else None,
                    ]
                )
    save(out / "retained.json", ledger)
    for name, headers, data in [
        (
            "scores",
            "model epoch step panel frames logs keys pair_frames PDMS F progress K64_classes K64_F both_correct stable_pair",
            scores,
        ),
        ("train", "model epoch step val_loss train_loss", history),
    ]:
        with (out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(headers.split())
            writer.writerows(data)
    for e, items in sorted(paths.items()):
        paired = {}
        for j, panel in enumerate(("natural", "turn")):
            values = {}
            for name, f in items.items():
                ids, vals = per_log(f, j)
                if values:
                    np.testing.assert_array_equal(ids, ref)
                ref = ids
                values[name] = vals
            paired[panel] = {}
            for a, b in [
                ("D0-19", "neg-19"),
                ("D0-19", "C-19"),
                ("D0-19", "B-19"),
                ("D0-19", "A-19"),
                ("B-37", "B-19"),
                ("D10-19", "D0-19"),
                ("High", "D0-19"),
                ("High", "B-19"),
            ]:
                if not {a, b} <= values.keys():
                    continue
                keys = ["PDMS", "F", "progress", "0-64-classes", "0-64-F"]
                if not b.startswith(("A-", "B-")):
                    keys += ["both_correct", "stable_pair"]
                v, w = values[a], values[b]
                paired[panel][a + " minus " + b] = intervals(
                    {k: {i: x - w[k][i] for i, x in v[k].items()} for k in keys}
                )
        save(out / f"paired-{e}.json", paired)
        print(e, len(items), "arms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("cache", type=Path)
    export(**vars(parser.parse_args()))
