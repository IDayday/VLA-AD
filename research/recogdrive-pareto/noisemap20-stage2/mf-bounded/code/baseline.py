from pathlib import Path
import argparse
import json
import hashlib


def main(src, out):
    data = {}
    for f in ("cal", "eval"):
        data[f] = {
            "bank": json.loads((src / f"mf-expectation/{f}-source.json").read_text())[
                "file"
            ]
        }
        for mode in ("soft", "top1"):
            both = {}
            for label, file in (
                ("direct", src / f"mf-relative/{f}-{mode}.json"),
                ("repeated", src / f"mf-expectation/{f}-relative-{mode}.json"),
            ):
                a = json.loads(file.read_text())
                both[label] = {arm: v["log_equal"] for arm, v in a["arms"].items()}
                both[label]["digest"] = hashlib.sha256(file.read_bytes()).hexdigest()
            data[f + "-" + mode] = both
    (out / "baseline_curves.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.src, args.out)
