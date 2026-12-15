"""Write atomic prediction shards from one independent GPU inference process."""

import argparse
from pathlib import Path

import numpy as np
import torch

from assets import EVAL_SEED, V2_GROUPS, read
from data import Scenes, to_device
from model import Planner, ranking
from train import load_state


def predict(checkpoint, output, rank, world, limit, shard_size):
    torch.set_num_threads(1)
    torch.manual_seed(EVAL_SEED)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    accepted = read(checkpoint / "accepted.json")
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=False)
    assert (state["group"], state["epoch"]) == (accepted["group"], accepted["epoch"])
    model = Planner(state["group"]).to(device).eval()
    load_state(model, state["model"])
    del state
    scenes = Scenes(model.edge.config, "TEST")
    indices = list(range(rank, min(len(scenes), limit), world))
    with torch.inference_mode():
        for start in range(0, len(indices), shard_size):
            positions = indices[start:start + shard_size]
            shard = output / f"pred-{rank:02d}-{start:05d}.npz"
            if shard.exists():
                with np.load(shard, allow_pickle=False) as previous:
                    if previous["index"].tolist() != positions or previous["token"].tolist() != [
                            scenes.rows[i][0] for i in positions]:
                        raise ValueError(f"Invalid prediction shard {shard}")
                continue
            rows = []
            for i in positions:
                batch = to_device(scenes.collate([scenes[i]]), device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    proposals, logits = model(batch)
                candidates = proposals[0].float().cpu().numpy()
                row = dict(index=i, token=batch["tokens"][0], candidates=candidates)
                for group, values in logits.items():
                    choice = int(ranking(values[0], group in V2_GROUPS).argmax())
                    row[group] = candidates[choice]
                    row[f"{group}_id"] = choice
                    row[f"{group}_logits"] = values[0].float().cpu().numpy()
                rows.append(row)
            tmp = shard.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez(stream, **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
            tmp.replace(shard)
            print(f"{start + len(rows)}/{len(indices)} peak_gib={torch.cuda.max_memory_reserved()/2**30:.2f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    p.add_argument("limit", type=int)
    p.add_argument("shard_size", type=int)
    predict(**vars(p.parse_args()))
