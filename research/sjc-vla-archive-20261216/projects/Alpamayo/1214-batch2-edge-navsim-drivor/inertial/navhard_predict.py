"""Save the full candidate bank for each official NAVHARD scene."""

import argparse
from pathlib import Path
from runpy import run_path

import numpy as np
import torch
from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator, Alpamayo2EdgeProcessor
from assets import BATCH4, ROOT, read
from data import to_device
from input_fast import FastObservation
from model import Planner, ranking
from train import load_state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261122)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    proof = read(args.checkpoint / "accepted.json")
    state = torch.load(args.checkpoint / "state.pt", map_location="cpu", weights_only=False)
    group = proof["group"]
    assert group in ("g5", "g2v2") and (group, proof["epoch"]) == (state["group"], state["epoch"])
    model = Planner(group).to(device).eval()
    load_state(model, state["model"])
    del state
    native = run_path(str(ROOT / "benchmarks/navhard_predict.py"))
    config = model.edge.config
    fast = FastObservation(Alpamayo2EdgeProcessor(config), native["BOUNDS"], native["OPTIONS"])
    collator = Alpamayo2EdgeCollator(config, 8192, False)
    cases = read(args.cases)
    with torch.inference_mode():
        for offset in range(args.rank * 32, len(cases), args.world * 32):
            target = args.output / f"{offset // 32:05}.npz"
            tokens, candidates, base = [], [], []
            for case in cases[offset:offset + 32]:
                batch = to_device(native["observation"](case, fast, collator), device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    paths, scores = model(batch)
                tokens.append(case["token"])
                candidates.append(paths[0].float().cpu().numpy())
                base.append(ranking(scores[group][0], True).cpu().numpy())
            temp = target.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez(stream, token=tokens, candidates=candidates, base=base)
            temp.replace(target)


if __name__ == "__main__":
    main()
