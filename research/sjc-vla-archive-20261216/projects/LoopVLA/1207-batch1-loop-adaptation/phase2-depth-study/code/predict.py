"""Use the accepted NAVSIM input pipeline with a loop-aware checkpoint."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import generation
import visuals
from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator, Alpamayo2EdgeProcessor
from loop_depth import DepthLoopEdge as LoopEdge

ROOT = Path(os.environ["LOOP_TASK"])


def frame_directory(log):
    original = visuals.SEL / "frames/v1" / log
    if (original / "meta.json").is_file():
        return original
    return ROOT / "work/eval-data/frames" / log


visuals.directory = frame_directory


class LoopAgent(generation.Agent):
    def __init__(self, checkpoint, group):
        self.model = LoopEdge.from_pretrained(
            str(checkpoint), loop_group=group, dtype=torch.float32,
            attn_implementation="sdpa", require_complete_weights=True,
        ).eval().to("cuda")
        self.wide = False
        self.processor = Alpamayo2EdgeProcessor(self.model.config)
        self.collator = Alpamayo2EdgeCollator(self.model.config, 8192, False)
        self.text = {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("split", choices=("TUNE", "TEST"))
    parser.add_argument("group", type=int)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("--cases", type=int)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = json.loads((visuals.SEL / "index" / f"{args.split}.json").read_text())
    if args.cases is not None:
        rows = rows[:args.cases]
    dest = args.out / "pred"
    dest.mkdir(parents=True, exist_ok=True)
    assigned = [
        (index, cases) for index, cases in enumerate(generation.blocks(rows))
        if index % args.world == args.rank and not (dest / f"{index:05}.npz").exists()
    ]
    if not assigned:
        return
    model = LoopAgent(args.ckpt, args.group)
    for index, cases in assigned:
        for log in {row[1] for row in cases}:
            visuals.generate_log(log)
        plans = [model.predict(item, seed=args.seed, check=args.check_inputs) for item in cases]
        out = dest / f"{index:05}.npz"
        temporary = out.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, token=[row[0] for row in cases], plan=plans, seed=args.seed)
        temporary.replace(out)
    print(json.dumps({"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}))


if __name__ == "__main__":
    main()
