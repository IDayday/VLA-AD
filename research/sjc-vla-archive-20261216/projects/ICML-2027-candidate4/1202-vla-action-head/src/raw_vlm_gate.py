"""Bounded CPU input and single-device causal checks of the raw VLM."""
import argparse
import copy
import json
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from features_data import NAVSIM_INDEX, TASK, read_json
from features_online import RawCases, compress_tokens
from raw_vlm import RawInputs, RawVLM, VISUAL_SLOTS, pool_fp32, runtime_path


def rows():
    meta = read_json(NAVSIM_INDEX)["rows"]
    return [{**meta[index], "index": index} for index in (1, 2)]


def altered_history(case):
    other = copy.deepcopy(case)
    for index, frame in enumerate(other["raw_states"][:-1]):
        frame["ego2global_translation"] = list(frame["ego2global_translation"])
        frame["ego2global_translation"][0] += (index + 1) * 14.125
        frame["ego2global_translation"][1] -= (index + 1) * 7.5
    last = other["raw_states"][-1]
    last["driving_command"] = np.roll(last["driving_command"], 1).tolist()
    return other


def inputs_check(inputter, case):
    first, aux = inputter.prepare(case)
    second, changed = inputter.prepare(altered_history(case))
    a, b = inputter.layout(first), inputter.layout(second)

    def prefix(inputs, layout):
        return inputs["input_ids"][0, layout.valid_start:layout.image_stop]

    if not torch.equal(prefix(first, a), prefix(second, b)):
        raise ValueError("Causality fixture changed the input prefix through image tokens")
    if torch.equal(first["input_ids"][0, a.image_stop:a.valid_stop], second["input_ids"][0, b.image_stop:b.valid_stop]):
        raise ValueError("Causality fixture must change later prompt tokens")
    if np.array_equal(aux, changed) or not torch.equal(first["pixel_values"], second["pixel_values"]):
        raise ValueError("Causality fixture must change observations without changing pixels")
    return first, second, a, b, aux


def difference(a, b):
    delta = a.float().cpu() - b.float().cpu()
    return {"max_abs": float(delta.abs().max()), "rms": float(delta.square().mean().sqrt()),
            "exact": bool(torch.equal(a.cpu(), b.cpu()))}


def slot_test(hidden, layout):
    pooled, mask = pool_fp32(hidden, layout)
    hidden_np = hidden.float().cpu().numpy()
    visual = np.zeros(len(hidden_np), dtype=np.bool_)
    visual[layout.image_start:layout.image_stop] = True
    valid = (np.arange(len(hidden_np)) >= layout.valid_start) & (np.arange(len(hidden_np)) < layout.valid_stop)
    reference, expected = compress_tokens(hidden_np, valid, visual, 64)
    actual = pooled.detach().cpu().numpy()
    np.testing.assert_array_equal(mask.cpu().numpy(), expected)
    np.testing.assert_array_equal(actual[~expected], 0)
    np.testing.assert_array_equal(actual[-1], hidden_np[layout.valid_stop - 1])
    np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=2e-6)
    return pooled, {"pool_vs_reference_max_abs": float(abs(actual - reference).max()),
                    "image_slots": layout.tiles * 4, "text_slots": int(expected[VISUAL_SLOTS:].sum()),
                    "padding_is_zero": True, "final_token_preserved": True, "mask_exact": True}


def full_wrapper(vlm, inputs):
    device_inputs = {name: value.to(vlm.device) for name, value in inputs.items()}
    flags = torch.ones(len(inputs["pixel_values"]), dtype=torch.long)
    with (patch.object(vlm.model, "img_context_token_id", vlm.inputs.model.img_context_token_id),
          patch.object(vlm.model.language_model.lm_head, "forward", torch.nn.Identity().forward)):
        return vlm.model(**device_inputs, image_flags=flags, use_cache=False,
                         output_hidden_states=False, return_dict=True).logits[0]


def audit_open(event, values):
    if event == "open" and isinstance(values[0], (str, bytes)):
        filename = values[0].decode(errors="replace") if isinstance(values[0], bytes) else values[0]
        if filename.endswith((".ckpt", ".pt", ".pth")):
            raise RuntimeError(f"Raw VLM must not open an action checkpoint: {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runtime", default=TASK / "runtime/raw_vlm_gate", type=Path)
    args = parser.parse_args()
    args.runtime = runtime_path(args.runtime)
    output = args.output.resolve()
    if output.parent != TASK / "records" or not output.name.startswith("raw_vlm") or output.exists():
        parser.error("Use a new records/raw_vlm* file")
    sys.addaudithook(audit_open)
    torch.set_num_threads(1)
    gpu = args.device == "cuda:0"
    if gpu:
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        driver = RawVLM(args.device, runtime=args.runtime)
        tokenizer = driver.inputs
    else:
        tokenizer = RawInputs(args.runtime)
    cases = RawCases()
    result = []
    for row in rows():
        case, gt = cases.one(row, supervised=True)
        a, b, layout, layout2, aux = inputs_check(tokenizer, case)
        record = {"token": row["token"], "index": row["index"], "tiles": layout.tiles,
                  "valid_start_original": layout.valid_start, "valid_start_modified": layout2.valid_start,
                  "valid_stop_original": layout.valid_stop, "valid_stop_modified": layout2.valid_stop,
                  "image_span": [layout.image_start, layout.image_stop],
                  "same_padded_width": 2800, "same_valid_causal_prefix": True,
                  "later_prompt_changed": True, "same_preprocessed_pixels": True, "gt_shape": list(gt.shape)}
        if not gpu:
            toy_hidden = torch.rand((2800, 8), generator=torch.Generator().manual_seed(1))
            _, record["slot_check"] = slot_test(toy_hidden, layout)
            result.append(record)
            continue
        with torch.inference_mode():
            started = monotonic()
            hidden = driver.forward(a, layout)
            pooled, record["slot_check"] = slot_test(hidden, layout)
            record["forward_pool_seconds"] = monotonic() - started
            if not result:
                native = full_wrapper(driver, a)
                record["direct_decoder_vs_published_internvl_wrapper"] = difference(hidden, native)
            changed_hidden = driver.forward(b, layout2)
            changed_pooled, _ = pool_fp32(changed_hidden, layout2)
            slots = layout.tiles * 4
            record["change_ego_history_and_command"] = {
                "original_visual_tokens": difference(hidden[layout.image_start:layout.image_stop],
                                                     changed_hidden[layout2.image_start:layout2.image_stop]),
                "pooled_visual_fp32": difference(pooled[:slots], changed_pooled[:slots]),
                "stored_visual_bf16": difference(pooled[:slots].bfloat16(), changed_pooled[:slots].bfloat16()),
                "pooled_text_fp32": difference(pooled[VISUAL_SLOTS:], changed_pooled[VISUAL_SLOTS:]),
            }
            with Image.open(case["images"][0]) as image:
                rgb = np.asarray(image.convert("RGB"))
            for label, modified in (("flip_image", np.ascontiguousarray(rgb[:, ::-1])), ("zero_image", np.zeros_like(rgb))):
                inputs, same_aux = tokenizer.prepare({**case, "images": [modified]})
                alt_layout = tokenizer.layout(inputs)
                if alt_layout != layout or not torch.equal(inputs["input_ids"], a["input_ids"]) or not np.array_equal(aux, same_aux):
                    raise ValueError("Image perturbation changed the ego/text inputs")
                alt_hidden = driver.forward(inputs, alt_layout)
                alt_pooled, _ = pool_fp32(alt_hidden, alt_layout)
                record[label] = {"stored_visual_bf16": difference(pooled[:slots].bfloat16(), alt_pooled[:slots].bfloat16()),
                                 "same_aux_and_prompt": True}
        print(row["token"], record["forward_pool_seconds"], record["change_ego_history_and_command"], flush=True)
        result.append(record)

    passed = all(row["change_ego_history_and_command"]["stored_visual_bf16"]["exact"]
                 and row["change_ego_history_and_command"]["original_visual_tokens"]["exact"]
                 and row["change_ego_history_and_command"]["pooled_text_fp32"]["rms"] > 0
                 and all(row[key]["stored_visual_bf16"]["rms"] > .01 for key in ("flip_image", "zero_image"))
                 for row in result) if gpu else True
    payload = {"passed": passed, "gpu": gpu, "torch": str(torch.__version__),
               "device": torch.cuda.get_device_name() if gpu else "CPU",
               "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if gpu else None,
               "checkpoint_open_guard_through_python": True, "cases": result}
    with output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    if not passed:
        raise SystemExit("Causal validation failed; inspect the written receipt")


if __name__ == "__main__":
    main()
