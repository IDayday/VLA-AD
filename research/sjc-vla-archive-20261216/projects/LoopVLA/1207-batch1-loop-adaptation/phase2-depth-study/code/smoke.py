"""Exercise a real NAVSIM sample and the original Edge forward on one PPU."""
import argparse
import json
import os
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from loop_depth import DepthLoopEdge as LoopEdge, depth_prefix_sources as prefix_sources

upstream = Path(os.environ["UPSTREAM"])
start = upstream / "runs/g2-through-epoch-006/checkpoint-5268"


def move(obj):
    if isinstance(obj, dict):
        return {k: move(v) for k, v in obj.items()}
    if isinstance(obj, torch.Tensor):
        return obj.cuda()
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--group", type=int, nargs="+", default=[3, 5, 6, 7])
    args = parser.parse_args()
    cfg = OmegaConf.load(upstream / "configs/g2.yaml")
    model = LoopEdge.from_pretrained(
        start, dtype=torch.float32, attn_implementation="sdpa", require_complete_weights=True
    ).cuda()
    dataset = instantiate(cfg.data.train_dataset, _partial_=True, _convert_="partial")(
        model_config=model.config
    )
    collate = instantiate(cfg.data.collator, _partial_=True, _convert_="partial")(model_config=model.config)
    item = dataset[args.sample]
    batch = move(collate([item]))
    for group in args.group:
        model.set_loop_group(group)
        model.train()
        print(json.dumps({"sample":item["clip_id"], "group":group, "phase":"forward"}), flush=True)
        calls = [[], []]
        handles = [
            layer.register_forward_pre_hook(
                lambda mod, args, kwargs, branch=branch, physical=physical:
                calls[branch].append((physical, getattr(kwargs.get("past_key_values"), "slot", None))),
                with_kwargs=True,
            )
            for branch, module in enumerate((model.vlm.model.language_model, model.expert.expert))
            for physical, layer in enumerate(module.layers)
        ]
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                torch.manual_seed(20261121)
                result = model(**batch)
            assert torch.isfinite(result.loss)
        finally:
            for handle in handles:
                handle.remove()
        traces = (model.vlm.model.language_model.loop_execution, model.expert.expert.loop_execution)
        for observed, expected in zip(calls, traces, strict=True):
            assert [pair[0] for pair in observed] == [pair[0] for pair in expected]
            assert all(slot is None or (layer, slot) == pair for (layer, slot), pair in zip(observed, expected, strict=True))
        if group == 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                torch.manual_seed(20261121)
                native = model._forward_joint(batch["tokenized_data"], batch["traj_data"], batch.get("labels_mask"))
            torch.testing.assert_close(result.logits, native.logits, rtol=0.07, atol=0.05)
            print(json.dumps({"group":group, "max_native_vector_error":(result.logits-native.logits).abs().max().item()}))
        else:
            model.zero_grad(set_to_none=True)
            trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
            result.loss.backward()
            branch_norms = {}
            for name, p in trainable:
                assert p.grad is not None, name
                norm = float(p.grad.float().norm())
                assert torch.isfinite(torch.tensor(norm)), name
                branch = name.split(".")[0]
                branch_norms[branch] = branch_norms.get(branch, 0.) + norm
            assert all(norm > 0 for norm in branch_norms.values())
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            with torch.no_grad():
                probe = next(p for _, p in trainable if torch.count_nonzero(p.grad))
                before = probe.clone()
                probe.add_(probe.grad, alpha=-1e-3)
                change = float((probe - before).abs().max())
                assert change > 0
                probe.copy_(before)
            model.zero_grad(set_to_none=True)
        print(json.dumps({
            "sample":item["clip_id"], "group":group, "loss":float(result.loss.detach()),
            "layers":[len(a) for a in calls], "prefix_sources":prefix_sources(group),
            "peak_gib":torch.cuda.max_memory_allocated()/2**30,
            **({"grad_norms":branch_norms,"probe_change":change} if group else {}),
        }), flush=True)
        del result


if __name__ == "__main__":
    main()
