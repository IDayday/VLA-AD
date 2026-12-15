"""Original static-bank continuous losses on the input-matched Qwen backbone."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from continuous import ContinuousActor, TrainingOutcomeHead
from continuous_train import optimization_step
from features_data import TASK, read_json
from features_pack import sha
from level_train import step as level_step
from qwen_backbone import runtime_path
from train_data import Corpus
from train_direct import autocast, dump, predict


OBJECTIVES = ("rank_levels", "levels", "single_level", "hard_regression")
FROM_SCRATCH = (*OBJECTIVES, "distill")


def objective_for(config):
    if config.stage == "warm":
        if config.init is not None or (config.sampler, config.constraint) != ("reversal", "within"):
            raise ValueError("Expected the exact common static warm-start recipe")
        return optimization_step
    if config.stage == "comparison" and config.objective in OBJECTIVES and config.init is not None:
        return level_step
    if config.stage == "scratch" and config.objective in FROM_SCRATCH and config.init is None:
        return level_step
    raise ValueError("Only the registered static warm-start and from-scratch comparisons are supported")


def train(args):
    registered = read_json(args.recipe)
    trials = [row for row in registered["trials"] if row["name"] == args.trial]
    if len(trials) != 1:
        raise ValueError("Unknown or ambiguous Qwen trial")
    cfg = SimpleNamespace(**(registered["common"] | trials[0]))
    loss_step = objective_for(cfg)
    out = runtime_path(args.out)
    dev = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    torch.set_float32_matmul_precision("high")
    corpus = runtime_path(cfg.corpus)
    for split in ("TRAIN", "TUNE"):
        if read_json(corpus / split / "complete.json")["engineering"] != cfg.engineering:
            raise ValueError("Recipe attempts to mix engineering and full data")
    if (corpus / "TUNE/gt.npy").exists():
        raise ValueError("Inference-only TUNE branch must have no future GT array")
    training = Corpus(corpus, "TRAIN", dev, action_count=cfg.vocab)
    evaluation = Corpus(corpus, "TUNE", dev, with_labels=False)
    if (not training.has_v1 or training.z.shape[1:] != evaluation.z.shape[1:]
            or training.z.shape[1] != 64 or evaluation.gt is not None):
        raise ValueError("Unexpected matched corpus shape or target access")
    spec = {"input_width": training.z.shape[-1], "width": cfg.width, "depth": cfg.depth, "ego_only": False}
    if spec["input_width"] != training.info["width"]:
        raise ValueError("Feature width does not match its frozen checkpoint")
    model = ContinuousActor(**spec).to(dev)
    critic = TrainingOutcomeHead(cfg.width).to(dev)
    initial = None
    if cfg.init is not None:
        path = runtime_path(cfg.init)
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        proof = read_json(path.parent / "complete.json")
        initial = sha(path)
        origin = artifact["provenance"]
        if (artifact["architecture"] != "continuous_actor" or artifact["spec"] != spec
                or origin["visual"] != "qwen-drive-4b-front-only" or origin["method"] != "static-bank"
                or origin["representation_sha256"] != training.info["representation_sha256"]
                or proof["checkpoint_sha256"] != initial or proof["recipe"]["stage"] != "warm"
                or proof["recipe"]["seed"] != cfg.seed - 287
                or proof["train"]["representation_sha256"] != training.info["representation_sha256"]):
            raise ValueError("The Qwen comparison must use that seed's own static Qwen warm start")
        model.load_state_dict(artifact["state_dict"], strict=True)
    elif cfg.stage == "comparison":
        raise ValueError("Comparisons require the frozen second-backbone warm start")
    out.mkdir(exist_ok=False, parents=True)
    params = list(model.parameters()) + (list(critic.parameters()) if cfg.aux_weight else [])
    optim = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=.015)
    samples = torch.Generator(device=dev).manual_seed(cfg.seed + 101)
    edges = torch.Generator(device=dev).manual_seed(cfg.seed + 435)
    exposure = hashlib.sha256()
    label_first = None
    sums = {}
    tracked = 0
    history = []
    start = monotonic()
    for update in range(1, cfg.steps + 1):
        model.train()
        critic.train()
        warm = min(250, max(1, cfg.steps // 16))
        lr_scale = min(1., update / warm) * (.12 + .88 * (1 + math.cos(math.pi * max(0, update - warm) / max(1, cfg.steps - warm))) / 2)
        for group in optim.param_groups:
            group["lr"] = cfg.lr * lr_scale
        batch = training.sample(cfg.pairs, cfg.local_slots, cfg.global_slots, samples)
        for item in batch[:2]:
            exposure.update(item.detach().cpu().numpy().tobytes())
        if update == 1:
            full = exposure.copy()
            full.update(batch[2].detach().cpu().numpy().tobytes())
            label_first = full.hexdigest()
        with autocast(dev, True):
            loss, parts = loss_step(model, critic, training, batch, cfg, edges)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
        optim.step()
        for name, item in {"loss": loss, "gradient": grad, **parts}.items():
            item = item.detach().float()
            if name not in sums:
                sums[name] = item.clone()
            else:
                sums[name].add_(item)
        tracked += 1
        if update == 1 or update % 200 == 0 or update == cfg.steps or update in cfg.checkpoints:
            record = {name: float(item / tracked) for name, item in sums.items()}
            if not np.isfinite(list(record.values())).all():
                raise ValueError("Invalid new backbone training")
            history.append({"step": update, "seconds": monotonic() - start, **record})
            sums, tracked = {}, 0
        if update == cfg.steps or update in cfg.checkpoints:
            suffix = "" if update == cfg.steps else f"-{update:06d}"
            plans = predict(model, evaluation, 256)
            if plans.shape != (evaluation.size, 8, 3) or not np.isfinite(plans).all():
                raise ValueError("Qwen-derived action output is not a finite single plan")
            path = out / f"TUNE-plans{suffix}.json"
            dump(path, dict(zip(map(str, evaluation.token), plans.tolist(), strict=True)))
            ckpt = out / f"weights{suffix}.pt"
            tmp = ckpt.with_suffix(".pending")
            torch.save(dict(architecture="continuous_actor", spec=spec,
                            state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, step=update,
                            provenance={"method": "static-bank", "visual": "qwen-drive-4b-front-only",
                                        "representation_sha256": training.info["representation_sha256"]}), tmp)
            tmp.replace(ckpt)
    dump(out / "history.json", history)
    names = ("qwen_backbone_train.py", "continuous.py", "continuous_train.py", "level_train.py",
             "train_data.py", "level_loss.py", "preferences.py")
    result = {"status": "complete", "recipe": vars(cfg), "recipe_sha256": sha(args.recipe), "spec": spec,
              "source_sha256": {name: sha(TASK / "src" / name) for name in names},
              "train": training.info, "tune": evaluation.info, "initial_sha256": initial,
              "checkpoint_sha256": sha(ckpt), "predictions_sha256": sha(path), "first_exposure_sha256": label_first,
              "full_exposure_sha256": exposure.hexdigest(), "scene_exposures": 2 * cfg.steps * cfg.pairs,
              "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.,
              "seconds": monotonic() - start}
    dump(out / "complete.json", result)
    print(json.dumps({"steps": cfg.steps, "seconds": result["seconds"], "peak_gib": result["peak_allocated_gib"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
