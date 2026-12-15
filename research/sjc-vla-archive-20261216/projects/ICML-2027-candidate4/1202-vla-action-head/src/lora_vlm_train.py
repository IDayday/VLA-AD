"""Freeze and run equal-exposure, paired true-VLM LoRA training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace
import uuid

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from features_data import TASK, read_json
from lora_vlm import RawLoRA, public_binding
from lora_vlm_data import Data, json_write, ref, runtime_path, signed


REFERENCE_SHA = "3fb742a684e9886843822e129f1ca942bfe3daefac8966cbe31c1757275b373c"
MODES = ("bc", "distill", "within", "matched")


def sources():
    names = ("lora_vlm.py", "lora_vlm_data.py", "lora_vlm_train.py", "lora_vlm.sh",
             "continuous.py", "direct_actor.py", "action_head.py", "train_direct.py", "train_data.py",
             "raw_vlm.py", "features_online.py")
    return [ref(TASK / "src" / name) for name in names]


def environment():
    import transformers

    return {"python": sys.version.split()[0], "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "numpy": np.__version__}


def freeze(args):
    root = runtime_path(args.root)
    data_root = runtime_path(args.data)
    data = Data(data_root)
    cfg = read_json(args.recipe)
    global_pairs = args.gpus * cfg["pairs_per_rank"]
    if cfg["pairs_per_rank"] <= 0 or len(data.train) % (2 * global_pairs) or cfg["epochs"] <= 0:
        raise ValueError("Global batches must divide the frozen training window without duplicate pairs")
    actor_file = ref(args.actor.resolve())
    actor = torch.load(actor_file["path"], map_location="cpu", weights_only=True)
    if actor["architecture"] != "continuous_actor" or actor["spec"]["input_width"] != 1536 or actor["spec"]["ego_only"]:
        raise ValueError("Expected a visual continuous actor trained with raw-1536 slots")
    if args.gpus == 16 and actor_file["sha256"] == REFERENCE_SHA:
        raise ValueError("The five-update wiring checkpoint is reserved for DSW")
    if args.gpus == 1 and len(data.train) > 4:
        raise ValueError("DSW CLI gates use two to four real TRAIN images")
    profile = {"format": "candidate4-paired-vlm-lora-v1", "gpus": args.gpus, "mode": args.mode,
               "initial_actor": actor_file, "initial_actor_step": int(actor.get("step", 0)),
               "public_vlm": public_binding(), "data": ref(data_root / "complete.json"),
               "source": sources(), "recipe_source": ref(args.recipe.resolve()), "recipe": cfg,
               "environment": environment(), "updates_per_epoch": len(data.train) // (2 * global_pairs),
               "train_images_per_epoch": len(data.train), "dev_images": len(data.dev),
               "supervision": "same scene pairs and 64 TRAIN menu actions in all modes; shared reversal-rich edges in within and matched"}
    root.mkdir(parents=True, exist_ok=True)
    path = root / "profile.json"
    if path.exists():
        if read_json(path) != profile:
            raise ValueError("Training profile already frozen with different identities")
    else:
        json_write(path, profile)
    print(json.dumps({"profile": ref(path), "steps_per_epoch": profile["updates_per_epoch"],
                      "train_images": len(data.train), "dev_images": len(data.dev)}), flush=True)


def validate(root, profile):
    if profile["environment"] != environment() or profile["source"] != sources() or profile["public_vlm"] != public_binding():
        raise ValueError("Frozen model, code or training runtime changed")
    for item in (profile["initial_actor"], profile["data"], profile["recipe_source"]):
        signed(Path(item["path"]), item["sha256"])


def target(data, pairs, device):
    a = data.arrays
    return tuple(torch.as_tensor(array, device=device) for array in (
        a["ids"][pairs].astype(np.int64), a["labels"][pairs], a["gt"][pairs].reshape(-1, 8, 3), a["bank"]
    ))


def replica_signature(model, device, world):
    digest = hashlib.sha256()
    for param in (*model.trainable_adapters().values(), *model.actor.parameters()):
        digest.update(param.detach().cpu().contiguous().numpy().tobytes())
    if world > 1:
        local = torch.tensor(list(digest.digest()), dtype=torch.int32, device=device)
        signatures = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(signatures, local)
        if not all(torch.equal(signature, local) for signature in signatures):
            raise ValueError("DDP replicas disagree after synchronized updates")
    return digest.hexdigest()


@torch.inference_mode()
def development(model, data):
    model.eval()
    predictions = torch.cat([model([case]).float().cpu() for case in data.dev]).numpy()
    if predictions.shape != (len(data.dev), 8, 3) or not np.isfinite(predictions).all():
        raise ValueError("Invalid observation-only DEV plans")
    gt = data.arrays["dev_gt"]
    ade = float(np.linalg.norm(predictions[:, :, :2] - gt[:, :, :2], axis=-1).mean())
    return dict(zip((case["token"] for case in data.dev), predictions.tolist(), strict=True)), ade


def restore_epoch(root, profile_hash, model, optimizer, cfg):
    done = sorted(root.glob("epoch-????"))
    if not done:
        return 0
    if [path.name for path in done] != [f"epoch-{i:04d}" for i in range(1, len(done) + 1)] or len(done) > cfg["epochs"]:
        raise ValueError("Epoch receipts are missing or from another run")
    release = read_json(done[-1] / "receipt.json")
    if release["profile_sha256"] != profile_hash or release["epoch"] != len(done):
        raise ValueError("Epoch receipt is from a different profile")
    for item in release["files"]:
        # Compare hashes at their published paths.
        signed(done[-1] / item["name"], item["sha256"])
    model.restore(torch.load(done[-1] / "weights.pt", map_location="cpu", weights_only=True))
    optimizer.load_state_dict(torch.load(done[-1] / "optimizer.pt", map_location="cpu", weights_only=True))
    return len(done)


def save_epoch(root, epoch, model, optimizer, data, profile, record):
    staging = root / f".epoch-{epoch:04d}-{uuid.uuid4().hex}"
    staging.mkdir()
    predictions, ade = development(model, data)
    json_write(staging / "DEV-plans.json", predictions)
    torch.save(model.package({"public_vlm": profile["public_vlm"], "initial_actor": profile["initial_actor"],
                              "profile_sha256": record["profile_sha256"], "epoch": epoch}), staging / "weights.pt")
    torch.save(optimizer.state_dict(), staging / "optimizer.pt")
    record.update(dev_ade_m=ade,
                  files=[{"name": p.name, "sha256": ref(p)["sha256"]} for p in sorted(staging.iterdir())])
    json_write(staging / "receipt.json", record)
    staging.rename(root / f"epoch-{epoch:04d}")
    print(json.dumps(record), flush=True)


def train(args):
    root = runtime_path(args.root)
    profile = read_json(root / "profile.json")
    rank, world, local_rank = (int(os.environ.get(key, default)) for key, default in
                               (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    if profile["gpus"] != world or not 0 <= local_rank < torch.cuda.device_count():
        raise ValueError("Use the frozen number of local accelerators")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group("nccl")
    try:
        if rank == 0:
            validate(root, profile)
        if world > 1:
            dist.barrier()
        cfg = profile["recipe"]
        profile_hash = ref(root / "profile.json")["sha256"]
        data = Data(Path(profile["data"]["path"]).parent)
        torch.manual_seed(cfg["model_seed"])
        # Initialize the 2B weights in local waves to bound cold CPFS and host-memory pressure.
        for start in range(0, world, cfg["load_group"]):
            if start <= rank < start + cfg["load_group"]:
                model = RawLoRA.from_actor(Path(profile["initial_actor"]["path"]), device,
                                           root / f"cache-rank-{rank:02d}", cfg["adapter"])
            if world > 1:
                dist.barrier()
        adapters = list(model.trainable_adapters().values())
        trainable = adapters + list(model.actor.parameters())
        optimizer = torch.optim.AdamW([{"params": adapters, "lr": cfg["lora_lr"]},
                                       {"params": model.actor.parameters(), "lr": cfg["actor_lr"]}],
                                      weight_decay=cfg["weight_decay"])
        completed = restore_epoch(root, profile_hash, model, optimizer, cfg)
        wrapped = (DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank,
                                            broadcast_buffers=False, find_unused_parameters=False)
                   if world > 1 else model)
        objective = SimpleNamespace(mode=profile["mode"], **cfg["objective"])
        pairs_per_rank = cfg["pairs_per_rank"]
        total_pairs = len(data.train) // 2
        npair_ids = data.arrays["pair_ids"]
        torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(completed + 1, cfg["epochs"] + 1):
            order = np.random.default_rng(cfg["exposure_seed"] + epoch - 1).permutation(total_pairs)
            course = order.reshape(-1, world, pairs_per_rank)
            h = hashlib.sha256(npair_ids[order].astype("<i8").tobytes())
            h.update(data.arrays["ids"][order].astype("<i8").tobytes())
            start = monotonic()
            sums = torch.zeros(5, device=device, dtype=torch.float32)
            model.train()
            for matrix in course:
                pairs = matrix[rank]
                cases = [data.train[2 * pair + side] for pair in pairs for side in (0, 1)]
                optimizer.zero_grad(set_to_none=True)
                loss, parts = wrapped(cases, target(data, pairs, device), objective)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(trainable, cfg["clip"], error_if_nonfinite=True)
                optimizer.step()
                sums += torch.stack((loss.detach(), *(part.detach() for part in parts), grad.detach())).float()
            torch.cuda.synchronize(device)
            elapsed = torch.tensor(monotonic() - start, device=device, dtype=torch.float32)
            peak_gib = torch.tensor(torch.cuda.max_memory_reserved(device) / 2**30, device=device)
            if world > 1:
                dist.all_reduce(sums, op=dist.ReduceOp.SUM)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                dist.all_reduce(peak_gib, op=dist.ReduceOp.MAX)
            weights_sha = replica_signature(model, device, world)
            if rank == 0:
                record = {"epoch": epoch, "profile_sha256": profile_hash, "exposure_sha256": h.hexdigest(),
                          "replica_parameters_equal": True, "trainable_weights_sha256": weights_sha,
                          "training_images": len(data.train), "updates": len(course),
                          "seconds": float(elapsed), "per_card_images_per_second": len(data.train) / float(elapsed) / world,
                          "peak_reserved_gib": float(peak_gib), "ddp_world": world,
                          "means": dict(zip(("loss", "bc", "teacher", "preference", "gradient"),
                                            (sums / (world * len(course))).tolist(), strict=True))}
                save_epoch(root, epoch, model, optimizer, data, profile, record)
            if world > 1:
                dist.barrier()
        if rank == 0:
            last = root / f"epoch-{cfg['epochs']:04d}"
            json_write(root / "complete.json", {"status": "complete", "profile": ref(root / "profile.json"),
                                                "last_epoch": ref(last / "receipt.json"),
                                                "deployment_weights": ref(last / "weights.pt")})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("freeze")
    make.add_argument("--data", type=Path, required=True)
    make.add_argument("--actor", type=Path, required=True)
    make.add_argument("--recipe", type=Path, required=True)
    make.add_argument("--mode", choices=MODES, required=True)
    make.add_argument("--gpus", choices=(1, 16), type=int, required=True)
    start = sub.add_parser("train")
    for cmd in (make, start):
        cmd.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (freeze if args.command == "freeze" else train)(args)


if __name__ == "__main__":
    main()
