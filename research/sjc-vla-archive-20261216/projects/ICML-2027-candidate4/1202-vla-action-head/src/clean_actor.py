"""Train or deploy a single-shot clean-bank-supervised continuous trajectory actor."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch import nn

from clean_actor_data import WIDTHS, ref, runtime_path
from features_data import read_json
from features_pack import sha, write_json
from train_direct import DirectActor, autocast, one_step


ARMS = {
    "bc": "bc", "best_of_bank": "distill", "within": "within",
    "cross": "matched", "ridge": "ridge", "mismatch": "unmatched_vision",
}


class CleanDirectActor(DirectActor):
    def __init__(self, *, input_width, width=128, depth=2):
        if input_width not in WIDTHS:
            raise ValueError("Expected 384 projected dimensions or 1536 raw dimensions")
        super().__init__(width=width, ego_only=False, depth=depth)
        self.input_width = input_width
        if input_width != 384:
            self.image = nn.Sequential(nn.LayerNorm(input_width), nn.Linear(input_width, width))


class CleanDrivingPolicy:
    """Load only the continuous decoder. The policy call takes observations alone."""

    def __init__(self, checkpoint, device):
        package = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if package["architecture"] != "clean_direct_actor":
            raise ValueError("Expected a clean direct actor")
        self.device = torch.device(device)
        self.model = CleanDirectActor(**package["spec"])
        self.model.load_state_dict(package["state_dict"], strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.input_width = package["spec"]["input_width"]
        self.amp = package["inference_amp"]

    @torch.inference_mode()
    def from_features(self, z, mask, aux):
        z = torch.as_tensor(z, device=self.device, dtype=torch.float32)
        mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        aux = torch.as_tensor(aux, device=self.device, dtype=torch.float32)
        if z.shape != (64, self.input_width) or mask.shape != (64,) or aux.shape != (24,):
            raise ValueError("Unexpected one-scene observation shape")
        if not mask[:52].any().item():
            raise ValueError("No valid visual slot")
        with autocast(self.device, self.amp):
            return self.model(z[None], mask[None], aux[None])[0].float()


def audit_open(event, values):
    if event != "open" or not isinstance(values[0], (str, bytes)):
        return
    path = str(values[0]).lower()
    if "drivesuprim" in path or "dawam" in path or "8192" in path or "recogdrive_diffusion_planner" in path:
        raise RuntimeError(f"Clean actor cannot access an external action bank, label, or published head: {path}")


def load(folder, key):
    return np.load(folder / f"{key}.npy", mmap_mode="r", allow_pickle=False)


def device_tensor(value, device):
    return torch.from_numpy(np.array(value, copy=True)).to(device)


class ObservationSet:
    def __init__(self, folder, contract, device):
        self.device = device
        self.size = contract["rows"]
        self.width = contract["input_width"]
        self.token = load(folder, "token")
        self.index = load(folder, "index")
        packed = load(folder, "z")
        mask, aux = load(folder, "mask"), load(folder, "aux")
        if (packed.shape != (self.size, 64, self.width) or packed.dtype != np.uint16
                or mask.shape != (self.size, 64) or mask.dtype != np.bool_
                or aux.shape != (self.size, 24) or aux.dtype != np.float32
                or self.token.shape != (self.size,) or self.index.shape != (self.size,)):
            raise ValueError(f"Invalid observation contract in {folder}")
        self.z = device_tensor(packed, device).view(torch.bfloat16)
        self.mask = device_tensor(mask, device)
        self.aux = device_tensor(aux, device)


class CleanTrain(ObservationSet):
    def __init__(self, folder, contract, device):
        super().__init__(folder, contract, device)
        self.gt = device_tensor(load(folder, "gt"), device)
        self.poses = device_tensor(load(folder, "bank"), device)
        self.candidate_ids = device_tensor(load(folder, "candidate_ids"), device).long()
        self.labels = device_tensor(load(folder, "labels"), device)
        self.pair_id = load(folder, "pair_id")[::2]
        self.has_v1 = True
        if (self.size % 2 or self.gt.shape != (self.size, 8, 3) or self.poses.shape != (256, 8, 3)
                or self.labels.shape != (self.size, 64, 14) or self.candidate_ids.shape != (self.size, 64)):
            raise ValueError("Expected official labels on a complete matched training panel")

    def sample(self, indices):
        scene_ids = (indices[:, None] * 2 + np.arange(2)).astype(np.int64)
        scenes = device_tensor(scene_ids, self.device)
        return scenes, self.candidate_ids[scenes[:, 0]], self.labels[scenes]


@torch.inference_mode()
def infer(model, observations, batch_size, amp):
    model.eval()
    plans = []
    for start in range(0, observations.size, batch_size):
        sl = slice(start, start + batch_size)
        with autocast(observations.device, amp):
            result = model(observations.z[sl].float(), observations.mask[sl], observations.aux[sl])
        plans.append(result.float().cpu().numpy())
    values = np.concatenate(plans)
    if values.shape != (observations.size, 8, 3) or not np.isfinite(values).all():
        raise ValueError("Continuous actor returned invalid poses")
    return {str(token): plan.tolist() for token, plan in zip(observations.token, values, strict=True)}


def schedule(pairs, batch, steps, seed):
    rng = np.random.default_rng(seed)
    if not 2 <= batch <= pairs:
        raise ValueError("Batch must contain at least two distinct acquired pairs")
    return np.stack([rng.choice(pairs, batch, replace=False) for _ in range(steps)])


def expose_digest(data, course):
    digest = hashlib.sha256()
    digest.update(np.asarray(data.pair_id[course], dtype="<i8").tobytes())
    digest.update(np.asarray(data.index[(course[..., None] * 2 + np.arange(2))], dtype="<i8").tobytes())
    actions = data.candidate_ids.cpu().numpy()
    for step in course:
        digest.update(np.asarray(actions[2 * step], dtype="<i8").tobytes())
    return digest.hexdigest()


def source_hashes():
    src = Path(__file__).parent
    return {name: sha(src / name) for name in ("clean_actor.py", "clean_actor_data.py",
                                              "train_direct.py", "train_data.py", "direct_actor.py", "action_head.py")}


def save_checkpoint(path, model, spec, args, update):
    pending = path.with_suffix(".pending")
    torch.save({
        "architecture": "clean_direct_actor", "spec": spec, "step": update, "mode": args.arm,
        "inference_amp": not args.no_amp, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }, pending)
    pending.replace(path)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        if torch.cuda.device_count() != 1:
            raise ValueError("One process must see exactly one GPU")
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    contract = read_json(args.bundle / "complete.json")
    train = CleanTrain(args.bundle / "TRAIN", contract["splits"]["TRAIN"], device)
    tune = ObservationSet(args.bundle / "TUNE", contract["splits"]["TUNE"], device)
    if train.width != tune.width:
        raise ValueError("Inconsistent train and TUNE visual widths")
    spec = {"input_width": train.width, "width": args.width, "depth": args.depth}
    model = CleanDirectActor(**spec).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.015)
    course = schedule(train.size // 2, args.pairs, args.steps, args.exposure_seed)
    proof = {
        "arm": args.arm, "mode": ARMS[args.arm], "seed": args.seed, "exposure_seed": args.exposure_seed,
        "bundle": ref(args.bundle / "complete.json"), "exposure_sha256": expose_digest(train, course),
        "steps": args.steps, "rows_per_step": args.pairs * 2, "menu_size": 64,
        "edges_from_first_slots": args.local_slots, "train_size": train.size, "tune_size": tune.size,
        "partial": contract["partial"], "spec": spec, "sources": source_hashes(),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "visible": str(args.visible), "torch": str(torch.__version__),
        "optimizer": {"name": "AdamW", "lr": args.lr, "weight_decay": .015},
        "utility": {"v1_weight": args.v1_weight, "v2_weight": 1 - args.v1_weight, "v2": "official_score_no_ec"},
        "teacher_weight": args.teacher_weight, "teacher_regularization": args.teacher_regularization,
        "pair_weight": args.pair_weight, "edges": args.edges, "projection_scale": args.projection_scale,
        "cross_fraction": args.cross_fraction,
    }
    args.output.mkdir(exist_ok=False, parents=True)
    write_json(args.output / "design.json", proof)
    args.mode = ARMS[args.arm]
    start = monotonic()
    history = []
    warm = max(1, min(150, args.steps // 12))
    for step, pair_ids in enumerate(course, start=1):
        model.train()
        time = max(0, step - warm) / max(1, args.steps - warm)
        lr = args.lr * min(step / warm, 1) * (.15 + .85 * (1 + math.cos(math.pi * time)) / 2)
        for group in opt.param_groups:
            group["lr"] = lr
        with autocast(device, not args.no_amp):
            loss, parts = one_step(model, train.sample(pair_ids), train, args)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        if step == 1 or step == len(course) or step % 50 == 0:
            values = [float(value.detach()) for value in (loss, grad, *parts)]
            if not np.isfinite(values).all():
                raise ArithmeticError(f"Nonfinite dynamics at step {step}")
            entry = dict(zip(("loss", "grad_norm", "expert_loss", "winner_loss", "preference_loss"), values))
            entry.update(step=step, elapsed_s=monotonic() - start)
            history.append(entry)
            print(json.dumps(entry), flush=True)
        opt.step()

    train_seconds = monotonic() - start
    prediction_started = monotonic()
    predictions = infer(model, tune, args.inference_batch, not args.no_amp)
    prediction_seconds = monotonic() - prediction_started
    path = args.output / "TUNE-plans.json"
    checkpoint = args.output / "weights.pt"
    write_json(path, predictions)
    save_checkpoint(checkpoint, model, spec, args, args.steps)
    write_json(args.output / "history.json", history)
    write_json(args.output / "complete.json", {
        **proof, "status": "complete", "train_seconds": train_seconds, "prediction_seconds": prediction_seconds,
        "scene_exposures": args.steps * args.pairs * 2, "action_supervision_slots_seen": args.steps * args.pairs * 2 * 64,
        "unique_pairs_exposed": int(np.unique(course).size), "checkpoint": ref(checkpoint), "tune_predictions": ref(path),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else 0,
    })


def prediction(args):
    args.output.mkdir(parents=True, exist_ok=True)
    contract = read_json(args.bundle / "complete.json")
    policy = CleanDrivingPolicy(args.checkpoint, args.device)
    obs = ObservationSet(args.bundle / "TUNE", contract["splits"]["TUNE"], policy.device)
    if policy.input_width != obs.width:
        raise ValueError("Checkpoint requires a different visual hidden width")
    plans = infer(policy.model, obs, args.inference_batch, policy.amp)
    write_json(args.output / "TUNE-plans.json", plans)


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    model = sub.add_parser("train")
    predict = sub.add_parser("predict")
    predict.add_argument("--checkpoint", type=Path, required=True)
    model.add_argument("--arm", required=True, choices=ARMS)
    model.add_argument("--seed", type=int, required=True)
    model.add_argument("--exposure-seed", type=int, default=270419)
    model.add_argument("--steps", type=int, default=800)
    model.add_argument("--pairs", type=int, default=32)
    model.add_argument("--width", type=int, default=128)
    model.add_argument("--depth", type=int, default=2)
    model.add_argument("--local-slots", type=int, default=48)
    model.add_argument("--edges", type=int, default=16)
    model.add_argument("--pair-weight", type=float, default=.2)
    model.add_argument("--teacher-weight", type=float, default=.45)
    model.add_argument("--teacher-regularization", type=float, default=0.)
    model.add_argument("--v1-weight", type=float, default=.5)
    model.add_argument("--projection-scale", type=float, default=.75)
    model.add_argument("--cross-fraction", type=float, default=.65)
    model.add_argument("--lr", type=float, default=.0005)
    model.add_argument("--no-amp", action="store_true")
    for entry in (model, predict):
        entry.add_argument("--device", default="cuda:0")
        entry.add_argument("--inference-batch", type=int, default=64)
        entry.add_argument("--bundle", required=True, type=Path)
        entry.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    args.output = runtime_path(args.output)
    args.bundle = runtime_path(args.bundle)
    if args.command == "train" and (args.steps < 1 or args.width % 4 or not 2 <= args.local_slots <= 48
                                     or args.edges < 1 or not 0 <= args.v1_weight <= 1):
        parser.error("Invalid training course, geometry-only edge region or label weighting")
    sys.addaudithook(audit_open)
    (train if args.command == "train" else prediction)(args)


if __name__ == "__main__":
    main()
