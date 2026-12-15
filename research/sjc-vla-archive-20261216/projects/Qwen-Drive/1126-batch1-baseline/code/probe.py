"""Compare the unmodified model, live read-only hooks and exact text replay."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit import MAIN_SEED, MODE, RecordedPolicy, SEEDS
from nav_input import load_scene
from navsim_inputs import MANIFEST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = json.loads(MANIFEST.read_text())
    cases = {k: data["rows"][rows[0]] for k, rows in data["indices"].items()}
    policy = RecordedPolicy("il", both=True)
    evidence = []
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    for split, case in cases.items():
        scene, _ = load_scene(case)
        prepared = policy.prepare(scene)
        policy.model.planning_expert = policy.experts["il"]
        live = policy.model.plan_from_inputs(prepared, mode=MODE, seed=MAIN_SEED)
        start = perf_counter()
        items, vectors = policy.recorded(scene, SEEDS, inputs=prepared, locations=((-1, "last"),))
        elapsed = perf_counter() - start
        assert np.array_equal(items["il", MAIN_SEED][0], live.trajectory)
        assert items["il", MAIN_SEED][1]["reasoning"] == live.reasoning
        native_ids = items["il", MAIN_SEED][1]["generated_token_ids"]
        with torch.profiler.profile(activities=activities) as trace:
            replay, replay_vectors = policy.recorded(scene, (MAIN_SEED,), inputs=prepared,
                                                     locations=((-1, "last"), (0, 0)), force=native_ids)
        if split == "TRAIN":
            names = sorted({event.name for event in trace.events() if event.device_type.name == "CUDA"})
            (args.output / "kernels.json").write_text(json.dumps(names, indent=2))
        loc, = vectors
        dims = {name: [list(t.shape), str(t.dtype)] for name, t in vectors[loc].items()}
        assert dims == {"h_post_block": [[2560], "torch.bfloat16"], "a_down_proj": [[9216], "torch.bfloat16"]}
        for name, tensor in vectors[loc].items():
            assert torch.equal(tensor, replay_vectors[loc][name])
        for head, expert in policy.experts.items():
            policy.model.planning_expert = expert
            if head == "rl":
                native_rl = policy.model.plan_from_inputs(prepared, mode=MODE, seed=MAIN_SEED)
                assert np.array_equal(items[head, MAIN_SEED][0], native_rl.trajectory)
                assert items[head, MAIN_SEED][1]["reasoning"] == native_rl.reasoning
            assert np.array_equal(items[head, MAIN_SEED][0], replay[head, MAIN_SEED][0])
            assert items[head, MAIN_SEED][1] == replay[head, MAIN_SEED][1]
            assert all("expert_noise" not in items[head, seed][1] for seed in SEEDS)
        evidence.append({"split": split, "token": scene.token, "dimensions": dims,
                         "sample": items["il", MAIN_SEED][1], "seconds_six_predictions": elapsed})
        print(split, scene.token, elapsed, flush=True)
    short, vectors = policy.recorded(scene, (MAIN_SEED,), locations=((-1, "last"),), max_new_tokens=3)
    for _, row in short.values():
        assert row["generation_stop"] == "length" and row["hit_length_limit"]
        assert row["appended_to_cache_token_ids"][-1] == row["turn_ending_token_ids"][-1]
    (args.output / "parity.json").write_text(json.dumps(
        {"results": evidence, "length_stop": short["il", MAIN_SEED][1],
         "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name()},
        indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
