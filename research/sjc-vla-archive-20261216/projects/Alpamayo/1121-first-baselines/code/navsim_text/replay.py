"""Read the Edge generation/expert boundary while replaying the original planner."""

import argparse
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from text_paths import MODEL, SEED, WORK, read, write
from infer import PredictionInput, load_model, observations, trajectory


class Capture:
    def __init__(self, driver):
        self.sample = {}
        self.native = driver._model
        self.anchor = int(self.native.config.traj_ids["future_start"])
        sample_trajectories = self.native.sample_trajectories_from_data
        sample_actions = self.native._sample_actions

        def expert(cache, prefix_length, *args, **kwargs):
            self.sample["expert_prefix_tokens"] = int(prefix_length)
            self.sample["expert_kv_tokens"] = int(cache.get_seq_length())
            action = sample_actions(cache, prefix_length, *args, **kwargs)
            self.sample["normalized_actions"] = action[0].detach().float().cpu().tolist()
            return action

        def generate(*args, **kwargs):
            result = sample_trajectories(*args, **kwargs)
            extra = result[3]
            ids = [int(token) for token in extra["generated_ids"][0].tolist() if token >= 0]
            if not ids or ids[-1] != self.anchor or ids.count(self.anchor) != 1:
                raise ValueError("Generated token sequence does not end at the single action marker")
            self.sample.update(
                continuation_ids=ids, raw_continuation=self.native.tokenizer.decode(ids, skip_special_tokens=False),
                reasoning_text=str(extra["cot"].item()), meta_action=str(extra["meta_action"].item()),
                marker_id=self.anchor, marker_offset=len(ids) - 1,
            )
            return result

        self.native._sample_actions = expert
        self.native.sample_trajectories_from_data = generate


def one_case(driver, capture, item):
    case = item["case"]
    reference = read(item["reference"])
    if (reference["token"], reference["model"], reference["candidate_count"]) != (case["token"], MODEL, 1):
        raise ValueError(f"First-batch trajectory identity mismatch: {case['token']}")
    pos = reference["seeds"].index(SEED)
    inputs = observations(case, MODEL, driver.camera_ids)
    capture.sample.clear()
    start = monotonic()
    pred = driver.predict(PredictionInput(**inputs, inference_seed=SEED))
    elapsed = monotonic() - start
    payload = capture.sample.copy()
    if payload["reasoning_text"] != pred.reasoning_text:
        raise ValueError(f"Driver and SDK text differ: {case['token']}")
    payload["prompt_tokens"] = payload["expert_prefix_tokens"] - len(payload["continuation_ids"])
    if payload["prompt_tokens"] < 1 or payload["expert_prefix_tokens"] != payload["expert_kv_tokens"]:
        raise ValueError(f"Expert cache boundary differs: {case['token']}")
    output = trajectory(pred)
    delta = output - np.asarray(reference["plans"][pos])
    heading = (delta[:, 2] + math.pi) % (2 * math.pi) - math.pi
    forced = bool(driver.forced_candidates)
    forced_match = forced == reference["forced_action_token"][pos]
    exact = bool(np.array_equal(output, reference["plans"][pos]) and forced_match)
    return {**payload, "split": item["split"], "scene": case["token"], "model": MODEL, "seed": SEED,
            "reference": item["reference"], "baseline": item["baseline"], "candidate_count": 1,
            "reference_match": {"exact": exact, "xy_m": float(np.linalg.norm(delta[:, :2], axis=1).max()),
                                "heading_rad": float(np.abs(heading).max()), "forced_match": forced_match},
            "forced_action_marker": forced, "trajectory": output.tolist(),
            "navigation": inputs["navigation"].instruction_text,
            "observation_timestamp_us": int(inputs["ego_pose_history"][-1].timestamp_us),
            "policy_seconds": elapsed}


def run(plan_path, out, rank):
    plan = read(plan_path)
    if (plan["model"], plan["seed"], torch.cuda.device_count()) != (MODEL, SEED, 1) or not 0 <= rank < plan["ranks"]:
        raise ValueError("Invalid Edge replay, seed or assigned PPU")
    device = torch.cuda.get_device_properties(0)
    if "PPU" not in device.name:
        raise ValueError(f"Unexpected accelerator {device.name}")
    torch.set_num_threads(1)
    cases = plan["cases"][rank::plan["ranks"]]
    driver = load_model(MODEL)
    capture = Capture(driver)
    exact, with_text = 0, 0
    for i, item in enumerate(cases):
        path = out / f"{i:06}.json"
        if path.is_file():
            row = read(path)
            expected = (item["split"], item["case"]["token"], SEED, item["reference"])
            if (row["split"], row["scene"], row["seed"], row["reference"]) != expected:
                raise ValueError(f"Replay checkpoint belongs to another sample: {path}")
        else:
            row = one_case(driver, capture, item)
            write(path, row)
        exact += row["reference_match"]["exact"]
        with_text += bool(row["reasoning_text"].strip())
        if (i + 1) % 8 == 0 or i + 1 == len(cases):
            write(out / "LIVE.json", {"scenes": i + 1})
    write(out / "ACCEPTED.json", {"status": "accepted", "scenes": len(cases), "exact": exact,
                                  "with_text": with_text, "uuid": str(device.uuid)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    if any(not path.resolve().is_relative_to(WORK) for path in (args.plan, args.output)):
        parser.error("Use the task-local inputs and output")
    run(args.plan, args.output, args.rank)
