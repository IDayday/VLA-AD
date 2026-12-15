"""Generate K=16 native action samples from one real Qwen RL context per scene."""

import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

from navsim_native_bank import K, MANIFEST, ROOT
from navsim_native_bank_score import load_predictions
from qwen_cohort import digest, read, write_local
from qwen_runtime import QwenPilot, identity, torch


def infer(policy, case, manifest_sha):
    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    prepared = policy.prepare(case)
    expected = {"scene": case["scene"], "navigation_raw": case["navigation_raw"],
                "history_frame_tokens": case["history_frame_tokens"],
                "published_timestamps_us": case["history_timestamps_us"]}
    if any(prepared.observation[key] != value for key, value in expected.items()):
        raise ValueError("Qwen used different pre-focal observations")
    torch.cuda.synchronize()
    prepare_time = monotonic() - start
    text_started = monotonic()
    turn = policy.generate(prepared)
    torch.cuda.synchronize()
    text_time = monotonic() - text_started
    action_started = monotonic()
    actions = policy.plan_batch(prepared, turn, case["action_seeds"], head="rl")
    torch.cuda.synchronize()
    if len(actions) != K or len({a["expert_noise_sha256"] for a in actions}) != K:
        raise ValueError("Repeated noise or missing action in the fixed candidate batch")
    timing = {"preparation_s": prepare_time, "greedy_text_s": text_time, "action_batch_s": monotonic() - action_started,
              "total_s": monotonic() - start, "peak_torch_gib": torch.cuda.max_memory_allocated() / 2**30}
    return {"manifest_sha256": manifest_sha, "token": case["query"]["token"], "session": case["session"],
            "observation": prepared.observation, "turn": turn.receipt, "actions": actions, "timing": timing}


def run(limit):
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("Bind the single DSW device authorized for this stage")
    manifest_sha = digest(MANIFEST)
    roster = read(MANIFEST)["cases"][:limit]
    specification = {"manifest_sha256": manifest_sha, "runtime": identity(), "entry_sha256": digest(Path(__file__)),
                     "head": "rl", "mode": "reasoning_planning", "text": "greedy", "batch_k": K,
                     "basis": "same real four exposures and one text cache, independent action seeds only"}
    with (ROOT / "infer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind = ROOT / "inference-binding.json"
        if bind.is_file() and read(bind) != specification:
            raise ValueError("K=16 inference binding changed")
        write_local(bind, specification)
        policy = None
        started = monotonic()
        root = ROOT / "predictions"
        for i, case in enumerate(roster, 1):
            source = load_predictions(root, case, manifest_sha)
            if source is None:
                policy = QwenPilot("rl") if policy is None else policy
                receipt = infer(policy, case, manifest_sha)
                token = case["query"]["token"]
                write_local(root / f"{token}.json", receipt)
                print(f"K={K} {i}/{len(roster)} {token} {receipt['timing']['total_s']:.2f}s "
                      f"peak={receipt['timing']['peak_torch_gib']:.2f} GiB", flush=True)
            write_local(ROOT / "infer-state.json", {"processed": i, "total": len(roster), "terminal": False,
                        "elapsed_s": monotonic() - started})
        write_local(ROOT / "infer-state.json", {"processed": len(roster), "total": len(roster), "terminal": True,
                    "elapsed_s": monotonic() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args().limit)
