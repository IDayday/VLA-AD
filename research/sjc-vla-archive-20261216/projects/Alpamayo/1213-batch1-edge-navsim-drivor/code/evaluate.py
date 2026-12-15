"""One selected trajectory per model and scene, scored by both official versions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist

from assets import BATCH4, EVAL_SEED, ROOT, SCORING, read, sha, write
from data import Scenes, to_device
from model import Planner, ranking
from train import init_rank, load_state


def predict(args, size, rank, device):
    checkpoint = args.checkpoint
    accepted = read(checkpoint/"accepted.json")
    state = torch.load(checkpoint/"state.pt", weights_only=False, map_location="cpu")
    assert accepted["group"] == state["group"] and accepted["epoch"] == state["epoch"]
    planner = Planner(state["group"]).to(device).eval()
    load_state(planner, state["model"])
    del state
    scenes = Scenes(planner.edge.config, "TEST", args.smoke)
    args.output.mkdir(parents=True, exist_ok=True)
    indices = list(range(rank, len(scenes), size))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(scenes, indices), batch_size=1,
        num_workers=args.workers, collate_fn=scenes.collate, pin_memory=True)
    groups = list(planner.scorers)
    # Each atomic shard binds the checkpoint identity and the exact test roster.
    identity = dict(state=accepted["state_sha256"], seed=EVAL_SEED,
                    groups=groups, total=len(scenes), world=size)
    write(args.output/f"identity-{rank:02d}.json", identity)
    begin = 0
    count = 32
    with torch.inference_mode():
        for start in range(0, len(indices), count):
            shard = args.output/f"pred-{rank:02d}-{start:05d}.npz"
            tokens, candidates = [], []
            logits = {key: [] for key in groups}
            plans = {key: [] for key in groups}
            selected = {key: [] for key in groups}
            iterator = iter(loader) if start == 0 else iterator
            for _ in range(start, min(start+count, len(indices))):
                batch = to_device(next(iterator), device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    poses, predictions = planner(batch)
                tokens.append(batch["tokens"][0])
                candidates.append(poses[0].float().cpu().numpy())
                for group, values in predictions.items():
                    score = ranking(values[0], group == "g5")
                    choice = int(score.argmax())
                    selected[group].append(choice)
                    plans[group].append(candidates[-1][choice])
                    logits[group].append(values[0].float().cpu().numpy())
            at = dict(index=indices[start:start+len(tokens)], token=tokens, candidates=candidates)
            for group in groups:
                at.update({group: plans[group], f"{group}_id": selected[group], f"{group}_logits": logits[group]})
            tmp = shard.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, **at)
            tmp.replace(shard)
            begin += len(tokens)
            if rank == 0:
                print(f"rank0 predictions {begin}/{len(indices)}", flush=True)
    if size > 1:
        dist.barrier()
        dist.destroy_process_group()


def scorer_setup(version):
    global SCORE_CASE, SETTINGS
    sys.path.insert(0, str(SCORING))
    from score import runtime, scoring, score_case
    runtime(version)
    os.environ["NAVSIM_EXP_ROOT"] = str(ROOT/"work/metric-runtime")
    SCORE_CASE = score_case
    SETTINGS = scoring(version)


def score_block(payload):
    version, group, shard, cases, dest = payload
    import pandas as pd
    if dest.exists():
        valid = pd.read_pickle(dest)
        if list(valid.token) == list(cases):
            return str(dest)
    result = []
    with np.load(shard, allow_pickle=False) as data:
        assert list(data["token"]) == list(cases)
        for token, plan in zip(data["token"], data[group], strict=True):
            result.extend(SCORE_CASE(version, cases[token], dict(
                token=token, model=group, seeds=[EVAL_SEED], candidate_count=1, plans=[plan]), SETTINGS))
    tmp = dest.with_suffix(".tmp")
    pd.DataFrame(result).to_pickle(tmp)
    tmp.replace(dest)
    return str(dest)


def score(args):
    import pandas as pd
    meta = read(args.output/"identity-00.json")
    world = meta["world"]
    groups = meta["groups"]
    manifest = read(ROOT/"work/data/smoke-TEST.json" if args.smoke else BATCH4/"selection/index/TEST.json")
    assert len(manifest) == meta["total"]
    cases = {case["token"]: case for case in read(BATCH4/"selection/index/TEST-scoring.json")}
    expected = {i: row[0] for i, row in enumerate(manifest)}
    dest = args.output/f"navsim-v{args.version}"
    dest.mkdir(parents=True, exist_ok=True)
    units = []
    consumed = set()
    for rank in range(world):
        assert read(args.output/f"identity-{rank:02d}.json") == meta
    for shard in sorted(args.output.glob("pred-*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            tokens = {}
            for i, token in zip(data["index"].tolist(), data["token"].tolist(), strict=True):
                assert i not in consumed and token == expected[i]
                consumed.add(i)
                tokens[token] = cases[token]
            for group in groups:
                assert np.isfinite(data[group]).all()
                units.append((args.version, group, shard, tokens, dest/f"{group}-{shard.stem}.pkl"))
    assert consumed == set(expected)
    with ProcessPoolExecutor(args.workers, initializer=scorer_setup, initargs=(args.version,),
                             mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(score_block, units))
    summary = {}
    if args.version == 2:
        scorer_setup(2)
        from aggregate import official_v2
    for group in groups:
        rows = pd.concat([pd.read_pickle(unit[-1]) for unit in units if unit[1] == group], ignore_index=True)
        assert len(rows) == len(expected) and set(rows.token) == set(expected.values())
        if args.version == 2:
            if args.smoke:
                # Tiny random samples can have no consecutive rows.
                from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
                final = rows.assign(two_frame_extended_comfort=np.nan)
                rows = compute_final_scores(final)
            else:
                rows, _ = official_v2(rows)
        assert rows.score.between(0, 1).all()
        rows.drop(columns=["ego_simulated_states"], errors="ignore").to_csv(dest/f"{group}.csv", index=False)
        summary[group] = dict(coverage=len(rows), value=float(rows.score.mean()*100))
    write(dest/"accepted.json", dict(status="PASS", version=args.version, groups=summary,
                                   prediction_identity=meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("predict", "score"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", type=int, choices=(1, 2))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.mode == "predict":
        predict(args, *init_rank())
    else:
        score(args)
