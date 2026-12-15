"""Replay six completed joint SFT checkpoints on identical labeled examples."""
import argparse
import hashlib
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, ConcatDataset, Subset

from alpamayo2edge_sft.models.vision_precision import joint_sft_vision_precision
from campaign_stage7_v2 import RUN, STAGE, checkpoint
from joint import JointModel
from poollib.common import atomic, read, sha

ROOT = Path(__file__).resolve().parent


def load_model(epoch):
    path = checkpoint(RUN, epoch, 1585, 9510, 16)
    frozen = read(STAGE / "records" / f"navtest-e{epoch:02}.json")["frozen"]
    assert frozen["status"] == "PASS" and frozen["checkpoint"] == str(path)
    model = JointModel.from_pretrained(
        str(path), dtype=torch.float32, attn_implementation="sdpa", training_stage="joint",
        qk_gradient_layout=False, require_complete_weights=True, local_files_only=True,
        device_map={"": "cuda:0"},
    )
    return model.eval().requires_grad_(False)


def loader(config, rank, world, smoke):
    info = read(ROOT / "data.json")
    for name, expected in info["manifests"].items():
        assert sha(ROOT / "data" / name) == expected
    assert sha(STAGE / "data/NAVTRAIN.json") == info["train_sha"]
    cfg = OmegaConf.load(RUN / "config.yaml").data
    make_data = instantiate(cfg.train_dataset, _partial_=True, _convert_="partial")
    test = make_data(model_config=config, index_dir=str(ROOT / "data"), split="TEST")
    train = make_data(model_config=config)
    train.rows = read(ROOT / "data/TRAIN_PROBE.json")
    collate = instantiate(cfg.collator, _partial_=True, _convert_="partial")(model_config=config)
    indices = list(range(rank, len(test) + len(train), world))
    if smoke:
        indices = [0, len(test), 200, len(test) + 100, 400, 600, 800, 1000]
    data = Subset(ConcatDataset([test, train]), indices)

    def make_batch(samples):
        return samples[0]["clip_id"], collate(samples)

    return DataLoader(data, batch_size=1, collate_fn=make_batch, num_workers=2,
                      multiprocessing_context="fork", prefetch_factor=2)


def evaluate(model, token, inputs, vision=None):
    # Both the beta timestep on CPU and the Gaussian noise on the PPU are paired.
    seed = int.from_bytes(hashlib.sha256(("s7-loss:" + token).encode()).digest()[:8], "big")
    torch.manual_seed(seed)
    batch = dict(inputs, tokenized_data=dict(inputs["tokenized_data"]))
    if vision is None:
        output = model(**batch)
    else:
        with patch.object(model.vlm.model, "get_image_features", lambda *args, **kw: vision):
            output = model(**batch)
    return torch.stack((output.future_traj_ce, output.expert_diffusion, output.loss, output.others_ce))


@torch.no_grad()
def per_scene(models, token, batch, check):
    inputs = {}
    for name in ("tokenized_data", "traj_data"):
        inputs[name] = {k: v.cuda() for k, v in batch[name].items()}
    inputs["labels_mask"] = batch["labels_mask"].cuda()
    assert inputs["traj_data"]["ego_future_xyz"].shape[-2] == 64
    tokens = inputs["tokenized_data"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Only the frozen tower and projector are shared within this one scene.
        vlm = models[0].vlm
        with joint_sft_vision_precision(vlm):
            features = vlm.model.get_image_features(tokens["pixel_values"], tokens["image_grid_thw"])
        values = torch.stack([evaluate(m, token, inputs, features) for m in models])
        if check:
            reference = torch.stack([evaluate(m, token, inputs) for m in models])
            torch.testing.assert_close(values, reference, rtol=0, atol=0)
    values = values.cpu()
    assert torch.isfinite(values).all() and values[:, 3].eq(0).all()
    torch.testing.assert_close(values[:, 0] + values[:, 1], values[:, 2])
    return values[:, :2].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ.get("LOSS_RANK", "0"))
    world = 1 if args.smoke else 16
    assert args.smoke or ("COMPUTE_POOL_RUN_DIR" in os.environ and "LOSS_RANK" in os.environ)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    started = time.monotonic()
    models = []
    for epoch in range(1, 7):
        models.append(load_model(epoch))
        print("Loaded checkpoint", epoch, "GPU GiB", torch.cuda.memory_allocated()/2**30, flush=True)
    data = loader(models[0].config, rank, world, args.smoke)
    out = ROOT / ("dsw" if args.smoke else "results")
    rows = {}
    begin = time.monotonic()
    for i, (token, batch) in enumerate(data):
        assert token not in rows
        rows[token] = per_scene(models, token, batch, i == 0 or (args.smoke and i == 1))
        if args.smoke or i == 0 or (i + 1) % 32 == 0:
            elapsed = time.monotonic() - begin
            print(i+1, len(data), round(elapsed, 2), "seconds", flush=True)
            atomic(out / f"progress-{rank:02}.json", dict(done=i+1, total=len(data), seconds=elapsed))
    assert len(rows) == len(data)
    atomic(out / f"rank-{rank:02}.json", dict(status="PASS", rank=rank, world=world,
           seconds=time.monotonic()-started, peak_GiB=torch.cuda.max_memory_allocated()/2**30,
           paired_native_check=True, fields=["future_traj_ce","expert_diffusion"], rows=rows))
    atomic(out / f"progress-{rank:02}.json", dict(done=len(rows), total=len(data),
           seconds=time.monotonic()-begin))


if __name__ == "__main__":
    main()
