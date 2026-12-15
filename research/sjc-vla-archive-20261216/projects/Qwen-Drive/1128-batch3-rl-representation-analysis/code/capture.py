"""Capture four read-only representations on the native forced replay path."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import time

from prepare import PROJECT, TASK, WORK, POSITIONS, read, write

BASELINE = PROJECT / "1126-batch1-baseline/code"


def capture_items(items):
    sys.path.insert(0, str(BASELINE))
    import numpy as np
    import torch
    from audit import CaptureTurn, RecordedPolicy, input_signature
    from nav_input import load_scene
    from common import prediction

    torch.set_num_threads(1)
    policy = RecordedPolicy("rl")
    tokenizer = policy.model.processor.tokenizer
    for token, info, output in items:
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"{token}.npz"
        if path.exists():
            continue
        scene, _ = load_scene(info["query"])
        inputs = policy.prepare(scene)
        assert input_signature(inputs) == info["input_hash"], token
        inputs = {key: value.to(policy.model.device) if torch.is_tensor(value) else value
                  for key, value in inputs.items()}
        vectors, receipts = [], {}
        for side, expected in info["turns"].items():
            ids = expected["closed_assistant_token_ids"]
            ending = expected["turn_ending_token_ids"]
            if side == "original" and "original_prediction" in info:
                original = prediction(**info["original_prediction"])
                assert original["closed_assistant_token_ids"] == ids
                forced = original["generated_token_ids"]
                limit = original["generation_token_limit"]
            else:
                forced = expected.get("generated_token_ids", ids[:-1])
                limit = expected.get("generation_token_limit", policy.model.config.max_reasoning_tokens)
            prompt = inputs["input_ids"].shape[1]
            tail = prompt + len(ids) - 1
            last = tail - len(ending)
            assert ending == [248046, 198] and ids[len(ids)-3:] == [13, 248046, 198], (token, side)
            if "positions" in info:
                assert list(info["positions"][side].values()) == [last, last + 1, tail], (token, side)
            prefix = [248068, 271, 248069, 271]
            assert ids[:len(prefix)] == prefix and last >= prompt + len(prefix), (token, side)
            body = ids[len(prefix):-len(ending)]
            assert tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False).strip() == expected["reasoning"].strip(), (token, side)
            locations = [(31, location) for location in range(prompt + len(prefix), tail + 1)]
            replay = CaptureTurn(policy.model, inputs, locations=locations, force=forced, max_new_tokens=limit)
            with torch.inference_mode():
                replay.prefill()
                for key in ("closed_assistant_token_ids", "mrope_anchor", "reasoning", "assistant_text"):
                    assert replay.turn[key] == expected[key], (token, side, key)
                states = torch.stack([replay.vectors[loc]["h_post_block"] for loc in locations]).float().cpu().numpy()
            assert states.shape == (len(body) + 2, 2560) and np.isfinite(states).all()
            mean = states[:-2].mean(axis=0, dtype=np.float32)
            if len(items) <= 2:
                np.testing.assert_allclose(mean, states[:-2].astype(np.float64).mean(axis=0), rtol=2e-6, atol=2e-6)
            vectors.append(np.vstack([mean, states[-3:]]))
            receipts[side] = {"body_tokens": len(body), "positions": [last, last + 1, tail],
                              "ending": ending, "anchor": expected["mrope_anchor"]}
            del replay
        temp = path.with_suffix(".partial.npz")
        np.savez_compressed(temp, vectors=np.stack(vectors), sides=list(receipts), positions=POSITIONS)
        write(path.with_suffix(".json"), {"token": token, "input_hash": info["input_hash"], "sides": receipts})
        temp.replace(path)
        print(f"{token} {' / '.join(receipts)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("dsw", "gate", "formal"))
    parser.add_argument("--rank", type=int)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = read(WORK / "manifest.json")
    rows = manifest["rows"]
    out = args.output or WORK / args.mode
    if args.mode == "dsw":
        sys.path.insert(0, str(PROJECT / "1127-batch2-rl-v1-text-correction/code"))
        capture_items([(t, rows[t], out / "main") for t in manifest["smoke"]])
        write(out / "acceptance.json", {"status": "accepted", "pairs": manifest["smoke"]})
        return
    workers = args.workers
    if args.rank is not None:
        sys.path.insert(0, str(PROJECT / "1127-batch2-rl-v1-text-correction/code"))
        if args.mode == "gate":
            token = manifest["smoke"][args.rank % 2]
            capture_items([(token, rows[token], out / f"rank-{args.rank}")])
        else:
            items = [(token, info, out / name) for name, dataset in (("main", rows), ("controls", manifest["controls"]))
                     for token, info in sorted(dataset.items())[args.rank::workers]]
            capture_items(items)
        return
    import numpy as np
    assert os.environ["COMPUTE_POOL_NODE"] == "dlcecowzv1nijwr0-master-0"
    assert Path("/usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libcudart.so.12.9.37").is_file()
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(devices)) == 16 and workers == 16
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(PROJECT.parent / "compute-pool"))
    from poollib.monitor import progress

    running = []
    try:
        for rank, device in enumerate(devices):
            command = [sys.executable, "-B", __file__, args.mode, "--rank", str(rank), "--output", str(out)]
            with (out / f"rank-{rank}.log").open("a") as log:
                child = subprocess.Popen(command, env=os.environ | {"CUDA_VISIBLE_DEVICES": device},
                                         stdout=log, stderr=subprocess.STDOUT)
            running.append(child)
        while any(p.poll() is None for p in running):
            if args.mode == "formal":
                progress(len(list((out / "main").glob("*.npz"))), len(rows), "paired-replay")
            time.sleep(5)
        if failed := [i for i, p in enumerate(running) if p.returncode]:
            raise RuntimeError(f"Failed worker ranks {failed}; see {out}/rank-*.log")
    finally:
        for child in running:
            if child.poll() is None:
                child.terminate()
        for child in running:
            child.wait()
    if args.mode == "gate":
        errors = []
        for rank in range(16):
            t = manifest["smoke"][rank % 2]
            actual = out / f"rank-{rank}" / f"{t}.npz"
            ref = WORK / "dsw/main" / f"{t}.npz"
            expected, observed = np.load(ref)["vectors"], np.load(actual)["vectors"]
            errors.append(float(np.max(np.abs(expected - observed))))
            np.testing.assert_array_equal(expected, observed)
            assert read(ref.with_suffix(".json")) == read(actual.with_suffix(".json"))
        write(out / "acceptance.json", {"status": "accepted", "cards": 16, "max_abs_errors": errors})
    else:
        assert {p.stem for p in (out / "main").glob("*.npz")} == rows.keys()
        assert {p.stem for p in (out / "controls").glob("*.npz")} == manifest["controls"].keys()
        progress(len(rows), len(rows), "paired-replay")
        write(out / "acceptance.json", {"status": "accepted", "pairs": len(rows),
                                       "controls": len(manifest["controls"]), "cards": 16})


if __name__ == "__main__":
    main()
