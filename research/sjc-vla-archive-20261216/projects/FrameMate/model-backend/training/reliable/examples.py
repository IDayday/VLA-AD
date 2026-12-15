"""Render representative blind trajectories from the recorded HTTP input hashes."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.reliable import data
from training.reliable.evaluate import load
from training.subject.examples import render
from training.subject.report import scored


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("traces", nargs="+", type=Path)
    cli.add_argument("--split", choices=("blind", "blind2"), default="blind2")
    args = cli.parse_args()
    rows = load(args.traces)
    args.output.mkdir(exist_ok=True, parents=True)
    examples = {}
    for source in sorted(data.manifest(args.split), key=lambda r: r["id"]):
        for start in ("left", "right", "up", "down"):
            key = (source["id"], start)
            before = rows.get((args.split, "B09", *key))
            if not before:
                continue
            after = rows[args.split, "B10", *key]
            a, b = scored(before), scored(after)
            if start in ("left", "right") and b["success"] and not a["success"]:
                name = (
                    "horizontal-recovery"
                    if before["events"][0]["signal"] != start
                    and after["events"][0]["signal"] == start
                    else "stable-stop"
                )
            elif not b["success"] and b["early_hold"]:
                name = "early-hold"
            elif not b["success"]:
                name = "remaining-failure"
            else:
                continue
            if name not in examples:
                render(
                    source,
                    before,
                    after,
                    args.output / (name + ".jpg"),
                    data.read_photo,
                )
                examples[name] = dict(
                    start=start,
                    **{
                        k: source[k]
                        for k in ("id", "title", "author", "source", "license")
                    },
                )
    (args.output / "credits.json").write_text(
        json.dumps(examples, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
