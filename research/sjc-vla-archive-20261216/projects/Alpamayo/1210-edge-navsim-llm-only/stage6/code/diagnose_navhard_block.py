"""Replay one committed NAVHARD prediction block with exact official scoring and crash traces."""
import argparse
import faulthandler
import json
import sys
from pathlib import Path

import numpy as np
from source_data import BATCH4


if __name__ == "__main__":
    faulthandler.enable()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("block", type=int)
    args = p.parse_args()
    sys.path.insert(0, str(BATCH4 / "selection/code"))
    import score_stream
    score_stream.init(2, args.output / "v2")
    from score import scoring
    settings = scoring(2, navhard=True)
    cases = json.loads((BATCH4 / "selection/early_test/index/navhard-cases.json").read_text())
    cases = cases[args.block * 32:(args.block + 1) * 32]
    with np.load(args.output / "pred" / f"{args.block:05}.npz", allow_pickle=False) as f:
        assert list(f["token"]) == [c["token"] for c in cases]
        plans = f["plan"]
        seed = int(f["seed"])
    for i, (case, plan) in enumerate(zip(cases, plans, strict=True)):
        print(json.dumps(dict(index=i, token=case["token"], state="START", plan=plan.tolist())), flush=True)
        row = dict(token=case["token"], model="Alpamayo2-Edge-posttrained", seeds=[seed],
                   candidate_count=1, plans=[plan])
        result = score_stream.SCORER(2, case, row, settings)
        print(json.dumps(dict(index=i, token=case["token"], state="PASS",
                              score=float(result[0]["pdm_score"]))), flush=True)
