"""Verify true last-block adaptation on a fixed four-image DSW TRAIN sample."""
import argparse
import gc
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from lora_vlm import DrivingPolicy, RawLoRA, public_binding
from lora_vlm_data import Data, json_write, ref, runtime_path


def target(data, pairs, device):
    pairs = np.asarray(pairs)
    a = data.arrays
    return tuple(torch.as_tensor(array, device=device) for array in (
        a["ids"][pairs].astype(np.int64), a["labels"][pairs], a["gt"][pairs].reshape(-1, 8, 3), a["bank"]
    ))


def inspect_gradients(model):
    allowed = {id(param) for param in model.trainable_adapters().values()}
    allowed |= {id(param) for param in model.actor.parameters()}
    observed = {id(param) for param in model.parameters() if param.grad is not None}
    if observed != allowed or any(not torch.isfinite(param.grad).all() for param in model.parameters() if param.grad is not None):
        raise ValueError("Gradient escaped the trainable subset or was missing/nonfinite")
    return {name: float(param.grad.norm()) for name, param in model.trainable_adapters().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--actor", required=True, type=Path)
    args = parser.parse_args()
    root = runtime_path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    data = Data(args.data)
    if len(data.train) != 4 or not data.receipt["different_sessions_per_pair"]:
        raise ValueError("The engineering gate uses four saved TRAIN images and two distinct-session pairs")
    device = "cuda:0"
    torch.set_num_threads(1)
    torch.manual_seed(270425)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    adapter = {"rank": 8, "alpha": 8., "blocks": 1, "include_o": False}
    provenance = {"public_vlm": public_binding(), "initial_actor": ref(args.actor.resolve()), "engineering": True}
    model = RawLoRA.from_actor(args.actor, device, root / "cache", adapter).eval()
    references = []
    with torch.inference_mode():
        model.switch(False)
        for case in data.train:
            original = model.frontend.feature_tensors(case)
            current = model.features(case)
            if not all(torch.equal(original[key], actual) for key, actual in zip(("z", "mask", "aux"), current, strict=True)):
                raise ValueError("LoRA-off features differ from the frozen RawVLM")
            references.append(current[0].cpu())
        model.switch(True)
        for case, expected in zip(data.train, references, strict=True):
            if not torch.equal(model.features(case)[0].cpu(), expected):
                raise ValueError("Zero-initialized LoRA changed the released visual readout")
    obj = SimpleNamespace(mode="matched", teacher_weight=.45, teacher_regularization=.0, v1_weight=.5,
                          pair_weight=.2, edges=12, local_slots=48, projection_scale=.75, cross_fraction=.65)
    pairs = ([0], [1], [0], [1])
    results = []
    optim = torch.optim.AdamW([
        {"params": list(model.trainable_adapters().values()), "lr": .003},
        {"params": list(model.actor.parameters()), "lr": .0001},
    ], weight_decay=0.)
    torch.cuda.reset_peak_memory_stats()
    all_targets = [target(data, pair, device) for pair in pairs]
    for step, pair in enumerate(pairs):
        selection = data.train[2 * pair[0]:2 * pair[0] + 2]
        t = monotonic()
        optim.zero_grad(set_to_none=True)
        loss, parts = model.train()(selection, all_targets[step], obj)
        loss.backward()
        grads = inspect_gradients(model)
        if step == 0 and (not all(length == 0 for name, length in grads.items() if name.endswith(".a"))
                          or not all(length > 0 for name, length in grads.items() if name.endswith(".b"))):
            raise ValueError("Unexpected initial A/B gradient at zero-B initialization")
        optim.step()
        torch.cuda.synchronize()
        result = {"step": step + 1, "seconds": monotonic() - t, "loss": float(loss.detach()),
                  "component_losses": [float(item.detach()) for item in parts], "adapter_grad_norms": grads}
        print(json.dumps(result), flush=True)
        results.append(result)
    if not all(length > 0 for name, length in grads.items() if name.endswith(".a")):
        raise ValueError("Low-rank A matrices received no gradients after updates")
    model.eval()
    peak = {"allocated_bytes": torch.cuda.max_memory_allocated(), "reserved_bytes": torch.cuda.max_memory_reserved()}
    with torch.inference_mode():
        modified = [model.features(case)[0].cpu() for case in data.train]
        raw_delta = [float((before[:52].float() - after[:52].float()).square().mean().sqrt())
                     for before, after in zip(references, modified, strict=True)]
        image_path = data.train[0]["images"][0]
        with Image.open(image_path) as image:
            flipped = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, ::-1])
        altered = {**data.train[0], "images": [flipped]}
        flipped_delta = float((model.features(altered)[0].cpu()[:52].float() - modified[0][:52].float()).square().mean().sqrt())
        before_pose = model([data.train[0]])[0].cpu()
        model.switch(False)
        if not torch.equal(model.features(data.train[0])[0].cpu(), references[0]):
            raise ValueError("Disabling fine-tuned adapters did not recover the frozen base")
        model.switch(True)
    if min(raw_delta) <= 0 or flipped_delta <= 0:
        raise ValueError("Adapted visual readout has no measured sensitivity")
    checkpoint = root / "weights.pt"
    torch.save(model.package(provenance), checkpoint)
    del model, optim, loss, parts
    gc.collect()
    torch.cuda.empty_cache()
    deployed = DrivingPolicy(checkpoint, device, root / "reload_cache")
    after_pose = torch.as_tensor(deployed.from_case(data.train[0]))
    if not torch.equal(before_pose, after_pose):
        raise ValueError("Reconstructed online LoRA policy changed its trajectory")
    with torch.inference_mode():
        if not torch.equal(deployed.model.features(data.train[0])[0].cpu(), modified[0]):
            raise ValueError("Saved/reloaded LoRA changed projected visual features")
    report = {"status": "PASS_DSW_TRUE_VLM_LORA", "tokens": [case["token"] for case in data.train],
              "adapter": adapter, "adapter_parameters": sum(p.numel() for p in deployed.model.trainable_adapters().values()),
              "actor_parameters": sum(p.numel() for p in deployed.model.actor.parameters()),
              "raw_lora_off_bitwise_equal": True, "zero_init_bitwise_equal": True,
              "adapted_visual_rms": raw_delta, "horizontal_flip_visual_rms": flipped_delta,
              "frozen_recovery_bitwise_equal": True, "fresh_restore_feature_and_plan_bitwise_equal": True,
              "peak_memory": peak, "optimizer_steps": results,
              "warm_train_images_per_second": 2 * (len(pairs) - 1) / sum(item["seconds"] for item in results[1:]),
              "elapsed_seconds": monotonic() - started, "checkpoint": ref(checkpoint), "source": provenance,
              "torch": str(torch.__version__), "device": torch.cuda.get_device_name(0)}
    json_write(root / "complete.json", report)
    print(json.dumps({key: val for key, val in report.items() if key != "source"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
