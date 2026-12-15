"""Predict single trajectories for the official NAVHARD case mapping."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from native_agent import EARLY, load_legacy_actor, native_agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("variant", choices=("plain", "coc"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    legacy = load_legacy_actor("batch4_navhard_predict", EARLY / "navhard_predict.py")
    with_coc = args.variant == "coc"
    if with_coc:
        native = native_agent()
        legacy.OPTIONS = native.PREPROCESS_PROMPT

        class CoCNavhardAgent(native.NativeAgent):
            item = legacy.NavhardAgent.item

        model = CoCNavhardAgent(args.checkpoint, wide=False)
    else:
        model = legacy.NavhardAgent(args.checkpoint, wide=False)
    index = EARLY / "index"
    cases = json.loads((index / "navhard-cases.json").read_bytes())
    if args.smoke:
        pair = min(json.loads((index / "navhard-pairs.json").read_bytes()), key=lambda row: len(row[2]))
        start, end, synthetic = pair
        tokens = {start, end, *(token for link in synthetic for token in link)}
        cases = [row for row in cases if row["token"] in tokens]
        (args.out / "cases.json").write_text(json.dumps(cases))
        (args.out / "pairs.json").write_text(json.dumps([pair]))
    pred = args.out / "pred"
    pred.mkdir(parents=True, exist_ok=True)
    cot = args.out / "coc"
    if with_coc:
        cot.mkdir(exist_ok=True)
    for offset in range(0, len(cases), 32):
        block = offset // 32
        if block % args.world != args.rank:
            continue
        target = pred / f"{block:05}.npz"
        sidecar = cot / f"{block:05}.json"
        if target.is_file() and (not with_coc or sidecar.is_file()):
            continue
        rows = cases[offset:offset+32]
        tokens = [row["token"] for row in rows]
        predictions = [model.predict((token, row, 0), seed=args.seed) for token, row in zip(tokens, rows, strict=True)]
        if with_coc:
            plans, text = zip(*predictions, strict=True)
            sidecar.with_suffix(".tmp").write_text(json.dumps(text, ensure_ascii=False))
            sidecar.with_suffix(".tmp").replace(sidecar)
        else:
            plans = predictions
        temporary = target.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, token=tokens, plan=plans, seed=args.seed)
        temporary.replace(target)


if __name__ == "__main__":
    main()
