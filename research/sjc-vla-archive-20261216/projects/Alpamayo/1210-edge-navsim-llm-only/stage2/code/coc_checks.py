"""Verify SFT token supervision and run target-free native Edge CoC inference."""

import argparse
import json
from pathlib import Path
import re

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import torch

from alpamayo2edge_sft.models.trainable_alpamayo2_edge import TrainableAlpamayo2Edge
from alpamayo2edge_sft.models.utils import future_traj_loss_mask
from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator, Alpamayo2EdgeProcessor
from cache_format import BOUNDS
from navsim_data import load, observation
from prepare_annotations import STAGE, B4, write


SEED = 20261121
HOLDOUT = STAGE / "data/tune-coc-holdout.json"
PREPROCESS_PROMPT = dict(components_order=["image", "traj_history", "nav_instruction", "prompt", "cot", "traj_future"],
                         components_prompt=["cot", "traj_future"], label_components=["assistant"], generation_mode=True)


def make_dataset(config, model, limit):
    return instantiate(config.data.train_dataset, _partial_=True, _convert_="partial",
                       limit=limit)(model_config=model.config)


def audit_training_labels(model, collator):
    coc_cfg = OmegaConf.load(STAGE / "configs/coc.yaml")
    plain_cfg = OmegaConf.load(STAGE.parent / "configs/joint.yaml")
    labelled = make_dataset(coc_cfg, model, 4)
    plain = make_dataset(plain_cfg, model, 4)
    rows = []
    tokenizer = collator.data_processor.processor.tokenizer
    for i in range(4):
        stage2, stage1 = labelled[i], plain[i]
        if stage2["clip_id"] != stage1["clip_id"]:
            raise RuntimeError("CoC join changed the training token order")
        for name in ("ego_history_xyz", "ego_history_rot", "ego_future_xyz", "ego_future_rot"):
            if not torch.equal(stage2[name], stage1[name]):
                raise RuntimeError(f"Unexpected {name} change")
        if not torch.equal(stage1["tokenized_data"]["pixel_values"], stage2["tokenized_data"]["pixel_values"]):
            raise RuntimeError("CoC labels changed the pixel tensor")
        future = []
        for sample in (stage1, stage2):
            batch = collator([sample])
            tokens = batch["tokenized_data"]["input_ids"]
            with torch.no_grad():
                ids = model._fuse_training_trajectories(tokens, batch["traj_data"])
            active = batch["labels_mask"]
            traj_ids = model.config.traj_ids
            trajectory = future_traj_loss_mask(ids, traj_ids, model.config.future_vocab_size,
                                               model.config.vlm_config.text_config.eos_token_id)
            future.append(ids[active & trajectory])
        if not torch.equal(*future):
            raise RuntimeError("CoC changed supervised trajectory tokens")
        text = tokenizer.decode(ids[active & ~trajectory], skip_special_tokens=True)
        reference = labelled.labels[stage2["clip_id"]]
        if " ".join(reference.split()) not in " ".join(text.split()):
            raise RuntimeError(f"CoC text is missing from the supervised mask for {stage2['clip_id']}")
        rows.append(dict(token=stage2["clip_id"], sequence_tokens=int(ids.shape[1]),
                         trajectory_supervised=int((active & trajectory).sum()),
                         text_supervised=int((active & ~trajectory).sum()), same_input_and_trajectory=True))
    return rows


def infer_coc(model, collator, limit=None):
    processor = Alpamayo2EdgeProcessor(model.config)
    heldout = json.loads(HOLDOUT.read_text())
    rows = []
    model.eval().to("cuda")
    index_dir = B4 / "selection/index"
    for (token, log, current), reference, behavior in heldout[:limit]:
        root, frames, inputs = load(index_dir / f"{log}.inputs.pkl")
        history, command = inputs[current]
        sample = observation(root, [frames[i] for i in range(current - 3, current + 1)],
                             history, command, False, BOUNDS)
        prepared = processor.preprocess(sample, **PREPROCESS_PROMPT)
        batch = collator([{**sample, "clip_id": token, "t0_us": 0, "requested_t0_us": 0, "tokenized_data": prepared}])
        if batch["labels_mask"].any() or set(batch["traj_data"]) != {"ego_history_xyz", "ego_history_rot"}:
            raise RuntimeError("CoC generation received a target")
        tokens = batch["tokenized_data"]["input_ids"]
        if bool(tokens.eq(model.config.traj_ids["future_start"]).any()):
            raise RuntimeError("Native CoC prompt already contains the output boundary")
        inputs_gpu = {"tokenized_data": {k: v.to("cuda") for k, v in batch["tokenized_data"].items()},
                      **{k: v.to("cuda") for k, v in batch["traj_data"].items()}}
        torch.manual_seed(SEED)
        try:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                xyz, rot, _, extra = model.sample_trajectories_from_data(
                    data=inputs_gpu, generate_cot=True, num_traj_samples=1, num_traj_sets=1,
                    max_generation_length=256, return_extra=True)
        except ValueError as error:
            if not re.search(r"anchor|EOS|traj_future_start", str(error), re.IGNORECASE):
                raise
            rows.append(dict(token=token, generated=None, reference=reference, behavior=behavior,
                             status="MISSING_TRAJECTORY_START", error=str(error)))
            continue
        text = str(extra["cot"][0, 0, 0]).strip()
        finite = bool(torch.isfinite(xyz).all() and torch.isfinite(rot).all())
        if xyz.shape != (1, 1, 1, 64, 3) or not finite:
            raise RuntimeError(f"Native CoC generation returned an invalid trajectory: {token}")
        rows.append(dict(token=token, generated=text, reference=reference, behavior=behavior,
                         status="OK" if text else "EMPTY_COC", generated_token_count=int(extra["generated_ids"].ge(0).sum()),
                         endpoint=np.asarray(xyz[0, 0, 0, -1].float().cpu()).tolist()))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--audit-labels", action="store_true")
    args = parser.parse_args()
    model = TrainableAlpamayo2Edge.from_pretrained(str(args.checkpoint), dtype=torch.float32,
                                                 attn_implementation="sdpa", require_complete_weights=True)
    collator = Alpamayo2EdgeCollator(model.config, 8192, False)
    training = audit_training_labels(model, collator) if args.audit_labels else None
    rows = infer_coc(model, collator, args.limit)
    good = sum(row["status"] == "OK" for row in rows)
    write(args.output, dict(status="PASS" if good else "NO_VALID_COC", seed=SEED,
                            checkpoint=str(args.checkpoint), training_labels=training,
                            holdout_count=len(rows), valid_coc_and_trajectory=good, rows=rows))
    print(f"CoC generation with trajectory: {good}/{len(rows)}", flush=True)
