"""Check the second single-trajectory evaluation against the original scorer."""
import argparse, json
from pathlib import Path
from reference_sum import combine, read, verify


def main(source, out):
    record = read(out / "reference.json")
    groups = {k: read(source / (k + ".json")) for k in ["cal", "eval"]}
    data = dict(folds=groups, held=combine(list(groups.values())))
    record.update(data)
    verify(record, read(out / "training.json"), read(out / "reset.json"), out)
    (out / "reference-reset.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("source", type=Path)
    args.add_argument("out", type=Path)
    main(**vars(args.parse_args()))
