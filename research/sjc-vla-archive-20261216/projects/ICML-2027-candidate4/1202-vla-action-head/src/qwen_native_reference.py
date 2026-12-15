"""Check the original conditional VLM call and optional reasoning without a planner."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from qwen_native import NativeVLM, TASK, VENDOR, audit_scene, backbone, definitions, join_inputs, observation_reference


def conditional_vlm(runner):
    from accelerate import init_empty_weights
    from transformers import AutoModelForImageTextToText

    config = runner.model.config
    if not config.tie_word_embeddings:
        raise ValueError("The released language output projection must share the token embedding")
    with init_empty_weights():
        vlm = AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa")
    vlm.model = runner.model
    vlm.lm_head.weight = runner.model.language_model.embed_tokens.weight
    if any(p.is_meta or p.device != runner.device for p in vlm.parameters()):
        raise ValueError("Unexpected independent conditional VLM parameters")
    return vlm.eval().requires_grad_(False)


def check(args):
    torch.set_num_threads(1)
    reference = observation_reference()
    cases, _ = join_inputs()
    runner = NativeVLM(args.cache, args.device)
    runner.reference.vlm = conditional_vlm(runner)
    planner_source = VENDOR / "modeling_qwen_drive.py"
    scope = {"torch": torch, "_THINK_CLOSE": "</think>"}
    definitions(planner_source, ("_prefill_with_reasoning",), scope, parent="QwenDriveForPlanning")
    definitions(planner_source, ("_strip_thinking",), scope)
    runner.reference.processor = runner.processor
    source = backbone.configuration()[0]
    runner.reference.config.min_reasoning_tokens = source.get("min_reasoning_tokens", 10)
    runner.reference.config.max_reasoning_tokens = source["max_reasoning_tokens"]
    rows = []
    for case in cases["TRAIN"]:
        scene, details = audit_scene(reference, case)
        cpu = runner.inputs(scene)
        inputs = {key: tensor.to(runner.device) for key, tensor in cpu.items()}
        expected, anchor, _ = runner.extract(inputs, timed=True)
        torch.cuda.reset_peak_memory_stats(runner.device)
        started = perf_counter()
        raw, ref_anchor = runner.reference._prefill(inputs)
        torch.cuda.synchronize(runner.device)
        duration = perf_counter() - started
        peak = torch.cuda.max_memory_allocated(runner.device)
        reserved = torch.cuda.max_memory_reserved(runner.device)
        equal = [[torch.equal(a, b) for a, b in zip(pair, ref, strict=True)] for pair, ref in zip(expected, raw, strict=True)]
        if not all(all(m) for m in equal) or not torch.equal(anchor, ref_anchor):
            raise ValueError(f"Exact original conditional VLM boundary mismatch at {case['token']}")
        rows.append({"token": case["token"], "conditional_prefill_seconds": duration,
                     "concurrent_check_peak_bytes": peak, "reserved_bytes": reserved,
                     "exact_full_attention_layer_keys_values": equal, "exact_anchor": True})
        print("exact official conditional VLM", case["token"], round(duration, 3), flush=True)
        del expected, raw, ref_anchor, anchor, inputs, cpu
    reasoning = None
    if args.reasoning:
        scene, _ = audit_scene(reference, cases["TRAIN"][1])
        inputs = runner.processor(scene, with_reasoning=True, device=runner.device)
        torch.cuda.synchronize(runner.device)
        started = perf_counter()
        cache, anchor, rationale = scope["_prefill_with_reasoning"](
            runner.reference, inputs, runner.reference.config.max_reasoning_tokens)
        torch.cuda.synchronize(runner.device)
        length = cache[0][0].shape[1]
        reasoning = {"token": scene.token, "input_tokens": int(inputs["input_ids"].shape[1]),
                     "final_cache_tokens": length, "generated_and_close_tokens": length - inputs["input_ids"].shape[1],
                     "max_generation_tokens": runner.reference.config.max_reasoning_tokens,
                     "reasoning_vlm_seconds": perf_counter() - started, "reasoning_characters": len(rationale),
                     "anchor": anchor.cpu().flatten().tolist()}
        print("official VLM reasoning", reasoning, flush=True)
    return {"source_sha256": {str(f): backbone.sha(f) for f in (Path(__file__), planner_source)},
            "reference": "Full released Qwen3.5 conditional VLM wrapper with original unbound planning prefill helpers",
            "runtime": str(torch.__version__), "rows": rows,
            "warm_conditional_prefill_seconds_p50_p90": np.percentile(
                [r["conditional_prefill_seconds"] for r in rows[1:]], [50, 90]).tolist(),
            "optional_reasoning_gate": reasoning}


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=TASK / "runtime/qwen_native_smoke/cache")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reasoning", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != TASK / "records" or not output.name.startswith("qwen_native"):
        raise ValueError("Place receipts in records/qwen_native*")
    receipt = check(args)
    with output.open("x") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
