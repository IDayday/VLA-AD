"""Export only aggregate comparisons, costs, hashes, and training traces."""

import argparse
import json
from pathlib import Path


def load(f):
    return json.loads(f.read_bytes())


def write(f, d):
    f.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def pack(src, dst):
    context = load(src / "context.json")
    detail = []
    for model in ("D0", "neg"):
        for seed in (19, 37, 71):
            rec = load(src / f"{model}-{seed}.json")
            detail.append(rec)
        for scope in ("full", "prob"):
            rows = []
            for seed in (19, 37, 71):
                for arm in ("iid", "stratified", "mixture", "balanced"):
                    rows.append(
                        load(src / "weights" / f"{scope}-{model}-{seed}-{arm}.json")
                    )
            write(dst / f"{scope}-{model}.json", rows)
    write(
        dst / "study.json",
        dict(
            context=context,
            feedback=detail,
            held=load(src / "predicted.json"),
            scopes=2,
            training_frames=2048,
            queries_reused=sum(sum(r["feedback"]) for r in detail),
            additional_pre_action=620,
            extra_generation=0,
            extra_scoring=0,
        ),
    )
    for n in (620, 256):
        write(dst / f"panel-{n}.json", load(src / f"panel-{n}.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    pack(**vars(parser.parse_args()))
