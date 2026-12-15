"""Score Qwen-Drive predictions with NAVSIM v1.1 or v2.2."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from navsim_inputs import navhard_mapping


def score_predictions(predictions, output, version):
    inputs = [json.loads(line) for line in predictions.read_text().splitlines()]
    tokens = {pred["token"] for pred in inputs}
    splits = {pred.get("split", "navtest") for pred in inputs}
    if not inputs or len(tokens) != len(inputs) or len(splits) != 1:
        raise ValueError("Expected unique scenes from one NAVSIM split")
    split, = splits
    if split not in ("navtest", "navhard") or (split == "navhard" and version != 2):
        raise ValueError(f"Unsupported NAVSIM v{version} split {split}")
    mapping = navhard_mapping(tokens) if split == "navhard" else None
    settings_key = {(pred["head"], pred["seed"], pred["mode"]) for pred in inputs} if version == 2 else None
    if settings_key is not None and len(settings_key) != 1:
        raise ValueError("v2 extended comfort requires a single model, seed and inference mode")

    shared = Path(os.environ.get("QWEN_DRIVE_ALPAMAYO_ROOT", "/mnt/workspace/Alpamayo"))
    helper_dir = "navsim_r2" if version == 2 else "navsim"
    sys.path.insert(0, str(shared / "1121-first-baselines/code" / helper_dir))
    from score import runtime, score_case, scoring

    runtime(version)
    os.environ["NAVSIM_EXP_ROOT"] = str(output.resolve().parent)
    settings = scoring(version, navhard=split == "navhard")
    records = []
    for pred in inputs:
        native = np.asarray(pred["trajectories"])
        if native.shape != (1, 50, 3) or not np.isfinite(native).all():
            raise ValueError(f"Bad single-candidate trajectory: {pred['token']}")
        case = {"token": pred["token"]}
        if version == 1:
            case["metric_cache"] = pred["metric_cache"]
        else:
            case.update(log_name=pred["log_name"], navhard=split == "navhard")
        score, = score_case(version, case, {
            "token": pred["token"], "candidate_count": 1, "model": pred["head"], "seeds": [pred["seed"]],
            "plans": [native[0, 4:40:5]],
        }, settings)
        records.append(score)

    payload = records
    if version == 2:
        payload = aggregate_v2(records, mapping, split, settings_key)
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    version_name = "v2.2 ePDMS" if version == 2 else "v1.1 PDMS"
    print(f"Scored {len(records)} {split} tokens with NAVSIM {version_name}")


def aggregate_v2(records, mapping, split, settings_key):
    import pandas as pd
    from aggregate import V2_FIELDS, reduce_seed

    final, summary = reduce_seed(pd.DataFrame(records), 2, mapping)
    fields = ["token", "score", *V2_FIELDS]
    if mapping is not None:
        fields.append("weight")
    head, seed, mode = next(iter(settings_key))
    return {
        "split": split, "evaluator": "v2.2", "head": head, "seed": seed, "mode": mode,
        "scenes": len(records), "mapping_groups": len(mapping) if mapping is not None else None,
        "epdms_x100": summary["value"],
        "stage1_epdms_x100": summary.get("stage1"), "stage2_epdms_x100": summary.get("stage2"),
        "metric_values_x100": summary["metric_values"], "metric_counts": summary["metric_counts"],
        "rows": json.loads(final[fields].to_json(orient="records", double_precision=15)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    score_predictions(args.predictions, args.output, args.version)


if __name__ == "__main__":
    main()
