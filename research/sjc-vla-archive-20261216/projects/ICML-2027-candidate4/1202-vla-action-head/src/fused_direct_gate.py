"""Prove exact warm equivalence, honest prompt provenance and the fusion gradient."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from continuous import ContinuousActor, TrainingOutcomeHead
from continuous_train import optimization_step
from features_data import TASK, read_json
from features_online import RawCases
from features_pack import sha
from fused_direct import DrivingPolicy, FusedActor, MODES
import raw_vlm
from train_data import Corpus
from train_direct import autocast, dump


def runtime_path(path):
    path = path.resolve()
    if not path.is_relative_to(TASK / "runtime") or not path.name.startswith("fused"):
        raise ValueError("Use an isolated fused-direct runtime cache")
    return path


def prompt_audit(root):
    raw = TASK / "runtime/raw_vlm_causal_smoke/TRAIN"
    source_plan = read_json(raw / "plan.json")
    item = source_plan["chunks"][0]
    path = raw / f"{item['name']}.json"
    if sha(path) != item["sha256"]:
        raise ValueError("Raw audit cohort changed")
    rows = read_json(path)[:2]
    cases = RawCases(max_logs=1)
    with patch.object(raw_vlm, "runtime_path", runtime_path):
        inputs = raw_vlm.RawInputs(root / "fused_tokenizer")
    result = []
    for row in rows:
        case, _ = cases.one(row, supervised=False)
        original, state = inputs.prepare(case)
        sentinel = "SYNTHETIC_FUTURE_ANSWER_98373"
        polluted = {**case, "gt": [[12345., 0., 99.]] * 8, "answer": sentinel, "future_trajectory": sentinel}
        alternate, alternate_state = inputs.prepare(polluted)
        if not all(torch.equal(original[key], alternate[key]) for key in original) or not np.array_equal(state, alternate_state):
            raise ValueError("Adding unknown future fields changed the causal prompt")
        layout = inputs.layout(original)
        valid = original["input_ids"][0, :layout.valid_stop].tolist()
        ending = inputs.tokenizer.decode(valid[-48:], skip_special_tokens=False)
        full_prompt = inputs.tokenizer.decode(valid, skip_special_tokens=False)
        if (not ending.endswith("<|im_start|>assistant\n") or full_prompt.count("<|im_start|>assistant") != 1
                or sentinel in full_prompt or len(case["raw_states"]) != 4):
            raise ValueError(f"Expected an empty assistant turn: {ending!r}")
        result.append({"token": case["token"], "prompt_suffix": ending, "empty_assistant": True,
                       "added_future_fields_ignored": True, "right_padding": layout.valid_start == 0,
                       "valid_ids_sha256": hashlib.sha256(np.asarray(valid, dtype="<i8").tobytes()).hexdigest()})
    return result


def gradient_audit(args, root):
    from types import SimpleNamespace

    cfg = SimpleNamespace(**read_json(args.recipe)["common"])
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    corpus = Corpus(cfg.corpus, "TRAIN", device, action_count=cfg.vocab)
    source = torch.load(cfg.init, map_location="cpu", weights_only=True)
    original = ContinuousActor(**source["spec"]).to(device).eval()
    original.load_state_dict(source["state_dict"], strict=True)
    batch = corpus.sample(cfg.pairs, cfg.local_slots, cfg.global_slots,
                          torch.Generator(device=device).manual_seed(cfg.seed + 101))
    indices = batch[0].flatten()
    z, mask, aux = corpus.z[indices].float(), corpus.mask[indices], corpus.aux[indices]
    if not mask[:, 52:].all() or not mask[:, :52].any(-1).all():
        raise ValueError("Registered raw representation should have twelve valid text slots")
    with torch.inference_mode(), autocast(device, True):
        base = original(z, mask, aux)
    result = {}
    for fusion in MODES:
        spec = {**source["spec"], "fusion": fusion}
        model = FusedActor(**spec).to(device).eval()
        model.warm_load(cfg.init)
        with torch.inference_mode(), autocast(device, True):
            warm = model(z, mask, aux)
        if base.cpu().numpy().tobytes() != warm.cpu().numpy().tobytes():
            raise ValueError(f"Warm load changed the previous policy for {fusion}")
        model.train()
        critic = TrainingOutcomeHead(cfg.width).to(device).train()
        optimizer = torch.optim.AdamW([*model.parameters(), *critic.parameters()], lr=.00045, weight_decay=.015)
        edges = torch.Generator(device=device).manual_seed(cfg.seed + 435)
        grads = []
        for i in range(2):
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, True):
                loss, _ = optimization_step(model, critic, corpus, batch, cfg, edges)
            loss.backward()
            grads.append({"gate": float(model.fusion_gate.grad), "attention": float(model.fusion_read.in_proj_weight.grad.norm()),
                          "image_base": float(model.image[1].weight.grad.norm()), "loss": float(loss.detach())})
            optimizer.step()
        if ((fusion == "masked" and (any(x["gate"] != 0 or x["attention"] != 0 for x in grads)
                                     or model.fusion_gate.item() != 0))
                or (fusion != "masked" and (grads[0]["gate"] == 0 or grads[0]["attention"] != 0 or grads[1]["attention"] <= 0))):
            raise ValueError(f"Unexpected zero-gate learning dynamics {fusion}: {grads}")
        model.eval()
        novel = z.clone()
        novel[:, 52:] = -novel[:, 52:]
        with torch.inference_mode(), autocast(device, True):
            truthful, altered = model(z, mask, aux), model(novel, mask, aux)
            effect = float((truthful - altered).abs().max())
            encoded, _, factual = model.observe(z, mask, aux)
            if not torch.equal(factual, model.from_encoded(encoded, mask, aux)):
                raise ValueError("Observe/replay diverged")
        if ((fusion in ("image_only", "masked") and effect != 0)
                or (fusion in ("language", "shuffled") and effect == 0)):
            raise ValueError(f"Wrong intervention response in {fusion}")
        checkpoint = root / f"{fusion}.pt"
        torch.save(model.checkpoint(spec, 2), checkpoint)
        policy = DrivingPolicy(checkpoint, device)
        with torch.inference_mode(), autocast(device, True):
            singleton = model(z[:1], mask[:1], aux[:1])[0].cpu().numpy()
        reloaded = policy.from_features(z[0], mask[0], aux[0])
        if singleton.tobytes() != reloaded.tobytes():
            raise ValueError(f"Reloaded deployment changed the plan in {fusion}")
        result[fusion] = {"warm_bitwise_equal": True, "initial_gate": 0, "final_gate": float(model.fusion_gate.detach()),
                          "grads": grads, "language_negation_max_abs_pose_delta": effect,
                          "same_total_parameters": sum(p.numel() for p in model.parameters()),
                          "reload_bitwise_equal": True}
    if len({item["same_total_parameters"] for item in result.values()}) != 1:
        raise ValueError("Fusion controls have unequal parameter counts")
    return {"arm": result, "source_weights_sha256": sha(Path(cfg.init)),
            "train_observed_tokens": corpus.token[indices.cpu().numpy()].tolist()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = runtime_path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    receipt = {"prompt": prompt_audit(root), "true_TRAIN": gradient_audit(args, root), "status": "PASS_FUSED_DIRECT_DSW"}
    dump(root / "complete.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
