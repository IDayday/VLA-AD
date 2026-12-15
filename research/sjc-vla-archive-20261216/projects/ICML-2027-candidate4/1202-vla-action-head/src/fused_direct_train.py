"""Train only the fused direct actor with the registered continuous/level objectives."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from continuous import TrainingOutcomeHead
from continuous_train import optimization_step
from features_data import TASK
from features_pack import sha
from fused_direct import FusedActor
from level_train import step as level_step
from train_data import Corpus
from train_direct import autocast, dump, predict


def train(args):
    recipe = json.loads(args.recipe.read_text())
    matches = [trial for trial in recipe["trials"] if trial["name"] == args.trial]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous trial {args.trial}")
    cfg = SimpleNamespace(**(recipe["common"] | matches[0]))
    objective = {"raw": optimization_step, "level": level_step}[cfg.trainer]
    out = args.out.resolve()
    if not out.is_relative_to(TASK) or out == TASK:
        raise ValueError("Use a new output under the task package")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    training = Corpus(cfg.corpus, "TRAIN", dev, action_count=cfg.vocab)
    evaluation = Corpus(cfg.corpus, "TUNE", dev, with_labels=False)
    if not training.has_v1 or training.z.shape[-2:] != (64, 1536) or evaluation.z.shape[-2:] != (64, 1536):
        raise ValueError("Both official TRAIN labels and the frozen right-padded 64×1536 representation are required")
    spec = {"input_width": training.z.shape[-1], "width": cfg.width, "depth": cfg.depth,
            "ego_only": False, "fusion": cfg.fusion}
    model = FusedActor(**spec).to(dev)
    critic = TrainingOutcomeHead(cfg.width).to(dev)
    initial = None
    if cfg.init is not None:
        path = Path(cfg.init).resolve()
        base = model.warm_load(path)
        initial = {"path": str(path), "sha256": sha(path), "step": base.get("step")}
    params = list(model.parameters()) + (list(critic.parameters()) if cfg.aux_weight else [])
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=.015)
    samples = torch.Generator(device=dev).manual_seed(cfg.seed + 101)
    edges = torch.Generator(device=dev).manual_seed(cfg.seed + 435)
    source = ("fused_direct_train.py", "fused_direct.py", "continuous.py", "direct_actor.py", "continuous_train.py",
              "level_train.py", "level_loss.py", "preferences.py", "train_direct.py", "train_data.py", "action_head.py")
    design = {"config": vars(cfg), "spec": spec, "initial": initial, "train": training.info, "tune": evaluation.info,
              "recipe_sha256": sha(args.recipe), "source_sha256": {n: sha(TASK / "src" / n) for n in source},
              "parameters": sum(p.numel() for p in model.parameters()),
              "training_only_parameters": sum(p.numel() for p in critic.parameters()) if cfg.aux_weight else 0}
    dump(out / "design.json", design)
    history = []
    rolling = hashlib.sha256()
    checks = set(cfg.checkpoints + [cfg.steps])
    start = monotonic()
    seen, sums = 0, {}
    for step in range(1, cfg.steps + 1):
        model.train()
        critic.train()
        warm = min(250, max(1, cfg.steps // 16))
        factor = min(1., step / warm) * (.12 + .88 * (1 + math.cos(math.pi * max(0, step - warm) / max(1, cfg.steps - warm))) / 2)
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr * factor
        batch = training.sample(cfg.pairs, cfg.local_slots, cfg.global_slots, samples)
        identifiers = [part.detach().cpu().contiguous().numpy().tobytes() for part in batch[:2]]
        for part in identifiers:
            rolling.update(part)
        if step == 1:
            digest = hashlib.sha256()
            for part in [*identifiers, batch[2].detach().cpu().contiguous().numpy().tobytes()]:
                digest.update(part)
            design["first_exposure_sha256"] = digest.hexdigest()
            dump(out / "design.json", design)
        with autocast(dev, True):
            loss, parts = objective(model, critic, training, batch, cfg, edges)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
        optimizer.step()
        for key, value in {**parts, "loss": loss, "gradient": grad}.items():
            value = value.detach().float()
            sums[key] = sums.get(key, torch.zeros_like(value)) + value
        seen += 1
        if step == 1 or step % 200 == 0 or step in checks:
            report = {key: float(value / seen) for key, value in sums.items()}
            if not np.isfinite(list(report.values())).all():
                raise ValueError(f"Invalid training objective at step {step}")
            report.update(step=step, elapsed_s=monotonic() - start, gate=float(model.fusion_gate.detach()))
            history.append(report)
            print(json.dumps(report), flush=True)
            seen, sums = 0, {}
        if step in checks:
            plans = predict(model, evaluation, 256, True)
            if plans.shape != (evaluation.size, 8, 3) or not np.isfinite(plans).all():
                raise ValueError("Expected one finite trajectory per input TUNE token")
            suffix = "" if step == cfg.steps else f"-{step:06d}"
            dump(out / f"TUNE-plans{suffix}.json", dict(zip(map(str, evaluation.token), plans.tolist(), strict=True)))
            checkpoint = out / f"weights{suffix}.pt"
            temp = checkpoint.with_suffix(".tmp")
            torch.save(model.checkpoint(spec, step), temp)
            temp.replace(checkpoint)
            history[-1].update(weights_sha256=sha(checkpoint), exposure_sha256=rolling.hexdigest())
            dump(out / "history.json", history)
    design.update(status="complete", steps=cfg.steps, scene_exposures=2 * cfg.pairs * cfg.steps,
                  exposure_sha256=rolling.hexdigest(), elapsed_s=monotonic() - start,
                  checkpoint_sha256=sha(out / "weights.pt"), predictions_sha256=sha(out / "TUNE-plans.json"),
                  peak_device_bytes=torch.cuda.max_memory_allocated() if dev.type == "cuda" else 0)
    dump(out / "complete.json", design)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
