"""Audit adapted and frozen-VLM predictions on four predeclared TUNE observations."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from features_online import RawCases
from lora_vlm import public_binding
from lora_vlm_data import json_write, ref, runtime_path
from lora_vlm_eval_input import smoke_tune
from lora_vlm_eval_model import Online, bind_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = runtime_path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = public_binding()
    arm = bind_run(args.run, base)
    rows = smoke_tune()
    raw = RawCases(max_logs=1)
    cases = [raw.one(row, supervised=False)[0] for row in rows]
    modes = {}
    for label in ("deployed", "frozen_reference"):
        t = monotonic()
        torch.cuda.reset_peak_memory_stats()
        runner = Online(arm, base, "cuda:0", root / label, frozen_reference=label == "frozen_reference")
        torch.cuda.synchronize()
        load_seconds = monotonic() - t
        per_case = []
        measurements = []
        for case in cases:
            t = monotonic()
            plan, digest, features = runner.one(case, include_features=True)
            measurements.append(monotonic() - t)
            per_case.append((plan, digest, features))
        modes[label] = {"outputs": per_case, "load_seconds": load_seconds, "seconds": measurements,
                        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
        json_write(root / f"{label}-TUNE-plans.json",
                   {case["token"]: row[0].tolist() for case, row in zip(cases, per_case, strict=True)})
        del runner
        gc.collect()
        torch.cuda.empty_cache()
    comparisons = []
    for case, online, frozen in zip(cases, modes["deployed"]["outputs"], modes["frozen_reference"]["outputs"], strict=True):
        plan, digest, (z, mask, aux) = online
        ref_plan, ref_digest, (ref_z, ref_mask, ref_aux) = frozen
        if digest != ref_digest or not torch.equal(mask, ref_mask) or aux.numpy().tobytes() != ref_aux.numpy().tobytes():
            raise ValueError("Image, prompt, mask or allowed auxiliary state differs")
        visual = (z[:52][mask[:52]].float() - ref_z[:52][mask[:52]].float()).square().mean().sqrt()
        delta = plan - ref_plan
        comparisons.append({
            "token": case["token"], "observed_input_sha256": digest,
            "image_bytes_sha256": hashlib.sha256(Path(case["images"][0]).read_bytes()).hexdigest(),
            "feature_mask_equal": True, "aux_bitwise_equal": True,
            "all_slots_bitwise_equal": torch.equal(z.view(torch.uint16), ref_z.view(torch.uint16)),
            "visual_rms": float(visual),
            "plan_bitwise_equal": plan.tobytes() == ref_plan.tobytes(),
            "xy_max_m": float(np.linalg.norm(delta[:, :2], axis=1).max()), "yaw_max_rad": float(np.abs(delta[:, 2]).max()),
        })
    if (not arm["updated"] and any(not row["plan_bitwise_equal"] or not row["all_slots_bitwise_equal"] for row in comparisons)
            or arm["updated"] and not any(row["visual_rms"] > 0 and not row["plan_bitwise_equal"] for row in comparisons)):
        raise ValueError("Expected exact zero-lr parity or a measurable same-head LoRA effect")
    performance = {}
    for label, mode in modes.items():
        performance[label] = {key: value for key, value in mode.items() if key != "outputs"}
        performance[label]["warm_images_per_second"] = 3 / sum(mode["seconds"][1:])
        performance[label]["plans"] = ref(root / f"{label}-TUNE-plans.json")
    info = {"status": "PASS_TUNE_RAW_LORA_SINGLE_PLAN_NUMERICS", "split": "TUNE", "engineering": True, "arm": arm,
            "device": torch.cuda.get_device_name(0), "comparisons": comparisons, "performance": performance}
    json_write(root / "complete.json", info)
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
