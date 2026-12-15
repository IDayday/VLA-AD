"""Native HUGSIM and resident Qwen execution on frozen continuous-gap states."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
from itertools import groupby
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import numpy as np

from qwen_cohort import PILOT, digest, read, write_local
from world_gap_shift_inputs import MANIFEST, ROOT, load_cases
from world_late_ramp import HEADS, case_digest
from world_motion_acceptance import validate_exposure, validate_inference, verify_vectors
from world_motion_inputs import WORLDS
from world_motion_qwen import completed
from world_motion_render import NativePoseRejected, render_motion
from world_view_inputs import require
from world_view_qwen import infer_pair, qwen_identity, valid_shared_focal, validate_exposures


RENDERED = ROOT / "rendered"
OUT = PILOT / "results/world-gap-shift"


def render_cases(cases):
    import qwen_hugsim as core
    from world_view_render import configure, start_environment
    import torch

    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind the explicitly assigned accelerator")
    configure(core, 0, "world-gap-shift")
    RENDERED.mkdir(parents=True, exist_ok=True)
    scratch_root = PILOT / "tmp/world-gap-shift/scenes"
    scratch_root.mkdir(parents=True, exist_ok=True)
    manifest_sha = digest(MANIFEST)
    for pair_id, rows in groupby(cases, key=lambda r: r["pair_id"]):
        environment = None
        with TemporaryDirectory(prefix=f"{pair_id}-", dir=scratch_root) as scratch:
            try:
                for case in rows:
                    target = RENDERED / case["id"]
                    identity = case_digest(case)
                    if target.exists():
                        failed = target / "RENDER_FAILED.json"
                        receipt = read(failed if failed.exists() else target / "RENDER.json")
                        require(receipt["case_sha256"] == identity and receipt["manifest_sha256"] == manifest_sha,
                                "Previously staged render request changed")
                        if not failed.exists():
                            require(receipt["frames_sha256"] == digest(target / "frames.zip"), "Previously staged frames changed")
                        print(f"{case['id']}: verified_existing", flush=True)
                        continue
                    if environment is None:
                        torch.cuda.reset_peak_memory_stats()
                        environment = start_environment(core, case, Path(scratch))
                    with TemporaryDirectory(prefix=f".{case['id']}-", dir=RENDERED) as temp:
                        staging = Path(temp) / "case"
                        staging.mkdir()
                        try:
                            receipt = render_motion(core, case, staging, environment)
                        except NativePoseRejected as issue:
                            (staging / "frames.zip").unlink(missing_ok=True)
                            write_local(staging / "RENDER_FAILED.json", {"case_id": case["id"], "pair_id": pair_id,
                                        "case_sha256": identity, "manifest_sha256": manifest_sha, "reason": str(issue)})
                            status = "native_prefix_excluded"
                        else:
                            write_local(staging / "RENDER.json", {**receipt, "case_sha256": identity,
                                        "manifest_sha256": manifest_sha, "design_name": "world-gap-shift"})
                            status = "endpoint_exact" if valid_shared_focal(receipt) else "endpoint_mismatch"
                        staging.replace(target)
                    environment = environment[0], 0.0, environment[2]
                    print(f"{case['id']}: {status}", flush=True)
            finally:
                if environment is not None:
                    environment[0].close()
        gc.collect()
        torch.cuda.empty_cache()


def run_qwen(cases):
    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind the explicitly assigned accelerator")
    from qwen_runtime import QwenPilot

    started = perf_counter()
    policy = QwenPilot("both")
    load_s = perf_counter() - started
    identity = {**qwen_identity(), "model_load_s_once_per_process": load_s}
    for case in cases:
        folder = RENDERED / case["id"]
        if (folder / "RENDER_FAILED.json").is_file() or not valid_shared_focal(read(folder / "RENDER.json")):
            print(f"{case['id']}: failed native geometry or focal checks", flush=True)
            continue
        receipt = read(folder / "RENDER.json")
        seeds = (case["reference_action_seed"],)
        if completed(folder, case, receipt, HEADS, seeds, identity["weights_revision"], True):
            print(f"{case['id']}: verified_existing", flush=True)
        else:
            infer_pair(case, folder, policy, HEADS, seeds, identity, worlds=WORLDS, repeated_current=True)
            print(f"{case['id']}: pair + fresh repeated-current", flush=True)


def audit_case(case):
    folder = RENDERED / case["id"]
    record = {"id": case["id"], "group": case["group"], "pair_id": case["pair_id"]}
    reject = folder / "RENDER_FAILED.json"
    if reject.is_file():
        return {**record, "status": "native_prefix_excluded", "reason": read(reject)["reason"]}
    try:
        render = read(folder / "RENDER.json")
        require(render["manifest_sha256"] == digest(MANIFEST) and render["case_sha256"] == case_digest(case)
                and render["frames_sha256"] == digest(folder / "frames.zip"), "Changed native render content")
        if not valid_shared_focal(render):
            return {**record, "status": "native_optical_excluded"}
        validate_exposure(render, case)
        with zipfile.ZipFile(folder / "frames.zip") as archive:
            validate_exposures(case, archive, render, WORLDS)
        paired, static = (read(folder / name) for name in ("ACTIONS.json", "REPEATED_CURRENT.json"))
        require(all(a["case_id"] == case["id"] and a["pair_id"] == case["pair_id"] for a in (paired, static)),
                "Receipt is not the frozen matched state")
        validate_inference(folder, paired, static, render)
        verify_vectors(folder / "VLM.npz", paired, 2)
        verify_vectors(folder / "VLM_REPEATED_CURRENT.npz", static, 1)
        require(all(row["seed"] == case["reference_action_seed"] for row in paired["actions"] + static["actions"]),
                "Action noise seed differs from the frozen original input")
        with np.load(folder / "VLM.npz", allow_pickle=False) as a, \
                np.load(folder / "VLM_REPEATED_CURRENT.npz", allow_pickle=False) as b:
            require(a["world"].tolist() == list(WORLDS) and b["world"].tolist() == ["repeated-current"],
                    "Unexpected embedding world order")
            require(all(v["h_post_block_bf16_bits"].dtype == np.uint16
                        and v["seed"].tolist() == [case["reference_action_seed"]] for v in (a, b)),
                    "Missing original BF16 hidden state or action seed")
            noise = a["common_expert_noise_float32"]
            require(noise.shape == (1, 50, 3) and np.isfinite(noise).all()
                    and np.array_equal(noise, b["common_expert_noise_float32"]), "Actual common expert noise changed")
        return {**record, "status": "complete", "above_history_visibility_threshold": render["temporal_history_visible"],
                "distinct_qwen_inputs": paired["visual_branches_have_distinct_processed_input"],
                "render_receipt_sha256": digest(folder / "RENDER.json"),
                "paired_actions_sha256": digest(folder / "ACTIONS.json"),
                "static_actions_sha256": digest(folder / "REPEATED_CURRENT.json")}
    except (OSError, KeyError, ValueError, TypeError, zipfile.BadZipFile) as issue:
        return {**record, "status": "verification_failed", "reason": str(issue)}


def accept(cases):
    with ThreadPoolExecutor(max_workers=2) as workers:
        rows = list(workers.map(audit_case, cases))
    counts = dict(Counter(r["status"] for r in rows))
    write_local(OUT / "acceptance.json", {"frozen_states": len(cases), "manifest_sha256": digest(MANIFEST),
               "counts": counts, "above_history_visibility_threshold": sum(r.get("above_history_visibility_threshold", False)
                                                                         for r in rows), "cases": rows})
    print(counts, flush=True)
    require("verification_failed" not in counts, "Incomplete continuous-gap acceptance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "infer", "accept"))
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    require(args.command != "accept" or args.cases is None, "Acceptance must cover the frozen denominator")
    {"render": render_cases, "infer": run_qwen, "accept": accept}[args.command](load_cases(args.cases))


if __name__ == "__main__":
    main()
