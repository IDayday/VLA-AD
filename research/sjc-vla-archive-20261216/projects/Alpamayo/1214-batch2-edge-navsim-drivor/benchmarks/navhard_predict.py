"""Generate and select one trajectory from 64 DrivoR candidates on official NAVHARD inputs."""

import argparse
from pathlib import Path
from runpy import run_path

import numpy as np
import torch

from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator, Alpamayo2EdgeProcessor
from assets import BATCH4, EVAL_SEED, GROUPS, V2_GROUPS, read, write
from data import to_device
from input_fast import FastObservation
from model import Planner, ranking
from navsim_data import RAW, load
from train import load_state


EARLY = BATCH4 / "selection/early_test"
prepare = run_path(str(BATCH4 / "code/prepare.py"))
global_planar, local_poses = prepare["global_planar"], prepare["local_poses"]
FIELDS = prepare["FIELDS"]
LAYOUT = [(index, time) for index, cam in enumerate(RAW)
          for time in ((0, 1, 2, 2, 3) if cam in (1, 6) else (1, 2, 3))]
CAMERAS, TIMES = (torch.tensor(column) for column in zip(*LAYOUT, strict=True))
BOUNDS = {c: (163840, 196608) if c in (1, 6) else (81920, 98304) for c in RAW}
OPTIONS = dict(components_order=["image", "traj_history", "nav_instruction", "prompt", "traj_future"],
               components_prompt=["traj_future"], label_components=["traj_future"], generation_mode=True)


def observation(case, fast, collator):
    raw = Path(case["raw_path"])
    frames = load(raw)
    index = case["frame_index"]
    if case["synthetic"]:
        index, = [i for i, frame in enumerate(frames) if frame["token"] == case["token"]]
    history = frames[index - 3:index + 1]
    if len(history) != 4 or [frame["token"] for frame in history] != case["history_frame_tokens"]:
        raise ValueError(f"Invalid NAVHARD history for {case['token']}")
    poses = np.asarray([global_planar(frame) for frame in history])
    command = np.asarray(history[-1]["driving_command"])
    if command.shape != (4,) or command.sum() != 1 or command.max() != 1:
        raise ValueError(f"Invalid NAVHARD command for {case['token']}")
    views = [{cam: (frame["cams"][cam]["data_path"], tuple(np.concatenate([
        np.asarray(frame["cams"][cam][field]).ravel() for field in FIELDS
    ]))) for cam in set(RAW.values())} for frame in history]
    xyz, rot, tokens = fast(case["sensor_root"], str(raw), tuple(range(index - 3, index + 1)), views,
                            local_poses(poses, poses[-1]), int(command.argmax()))
    native = collator([dict(clip_id=case["token"], requested_t0_us=0, t0_us=0, tokenized_data=tokens,
                            ego_history_xyz=xyz, ego_history_rot=rot)])
    ego = torch.tensor([[0., 0., 0., *history[-1]["ego_dynamic_state"], *command]], dtype=torch.float32)
    if ego.shape != (1, 11) or not torch.isfinite(ego).all():
        raise ValueError(f"Invalid NAVHARD ego state for {case['token']}")
    return dict(tokenized=native["tokenized_data"], history=native["traj_data"], cameras=CAMERAS,
                times=TIMES, ego=ego, target=None)


def cohort(out, smoke):
    index = EARLY / "index"
    cases, pairs = read(index / "navhard-cases.json"), read(index / "navhard-pairs.json")
    if smoke:
        pair = min(pairs, key=lambda row: len(row[2]))
        start, end, links = pair
        tokens = {start, end, *(token for link in links for token in link)}
        cases = [case for case in cases if case["token"] in tokens]
        write(out / "cases.json", cases)
        write(out / "pairs.json", [pair])
    return cases


def predict(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    accepted = read(args.checkpoint / "accepted.json")
    state = torch.load(args.checkpoint / "state.pt", map_location="cpu", weights_only=False)
    if (args.group, accepted["epoch"]) != (state["group"], state["epoch"]):
        raise ValueError("NAVHARD checkpoint belongs to another configuration")
    planner = Planner(args.group).to(device).eval()
    load_state(planner, state["model"])
    del state
    config = planner.edge.config
    fast = FastObservation(Alpamayo2EdgeProcessor(config), BOUNDS, OPTIONS)
    collator = Alpamayo2EdgeCollator(config, 8192, False)
    cases = cohort(args.out, args.smoke)
    dest = args.out / "pred"
    dest.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for offset in range(args.rank * 32, len(cases), args.world * 32):
            target = dest / f"{offset // 32:05}.npz"
            if target.exists():
                continue
            tokens, tracks, choices = [], [], []
            for case in cases[offset:offset + 32]:
                batch = to_device(observation(case, fast, collator), device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    paths, logits = planner(batch)
                choice = int(ranking(logits[args.group][0], args.group in V2_GROUPS).argmax())
                track = paths[0, choice].float().cpu().numpy()
                if track.shape != (8, 3) or not np.isfinite(track).all():
                    raise ValueError(f"Invalid predicted plan {case['token']}")
                tokens.append(case["token"])
                tracks.append(track)
                choices.append(choice)
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, token=tokens, plan=tracks, seed=args.seed, selected_index=choices)
            temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int, choices=(EVAL_SEED,))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    predict(parser.parse_args())
