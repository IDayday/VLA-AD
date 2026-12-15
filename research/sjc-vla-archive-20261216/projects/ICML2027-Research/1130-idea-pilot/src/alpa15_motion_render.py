"""Render the missing native t−250 ms views and validate same-process focal parity."""

import argparse
import fcntl
import gc
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

from PIL import Image

from alpa15_motion_inputs import DT_US, PANEL, SUPPLEMENT, WORLDS, focal_time, inspect_source, selected
from qwen_cohort import PILOT, digest, read, write_local
from world_motion_inputs import normalize
from world_motion_render import native_actor
from world_view_inputs import CAMERAS, require
from world_view_render import array_sha, check_input, configure, detect_collision, renderer_metadata
from world_view_render import restore_ego, rigid_camera, start_environment, timed_observation


def render_one(core, entry, case, source, directory):
    import numpy as np

    environment, setup_s, runtime = start_environment(core, case, PILOT / "tmp/alpa15-motion-render/scenes" / case["id"])
    env = environment.unwrapped
    actor, = env.render_kwargs["dynamic_gaussians"]
    t0 = focal_time(case)
    steps = (case["decision_step"] - 1, case["decision_step"])
    started = perf_counter()
    exposures = []
    try:
        zipped = directory / "frames.zip"
        with zipfile.ZipFile(zipped, "x", compression=zipfile.ZIP_STORED) as sink:
            for step in steps:
                t = step * DT_US
                state = case["ego_states_prefix"][step]
                restore_ego(env, state, case["steering"] if t == t0 else 0.0)
                cameras, ego = rigid_camera(env), env.ego.tolist()
                matrices, boxes, ids, timings = {}, {}, {}, {}
                for world in WORLDS:
                    matrix, box = native_actor(env, actor, case["actor_boxes_prefix"][world][step], case["actor_asset_mount_height"])
                    matrices[world], boxes[world] = matrix.tolist(), box
                    check_input(env, state)
                    rc, distance = env.route_completion
                    require(not any(detect_collision(env)) and rc < 1 and distance <= 10,
                            f"Unexpected historical physical contact or off-route state: {world} step {step}")
                    require(rigid_camera(env) == cameras and env.ego.tolist() == ego, "Between-world camera changed")
                    images, timings[world] = timed_observation(env)
                    ids[world] = {name: array_sha(images[name]) for name in CAMERAS}
                    if t == t0:
                        previous = source["metadata"][t0]
                        require(previous["ego_se3"] == ego and previous["cameras"] == cameras
                                and previous["actor_se3_by_world"][world] == matrices[world]
                                and all(np.array_equal(images[name], source["frames"][world][t0][name]) for name in CAMERAS),
                                "Current native image or world pose does not reproduce the original capture")
                    else:
                        for name in CAMERAS:
                            buffer = BytesIO()
                            Image.fromarray(images[name]).save(buffer, format="PNG", compress_level=1)
                            sink.writestr(f"{world}/{name}/{t}.png", buffer.getvalue())
                exposures.append({"step": step, "time_us": t, "ego_se3": ego, "cameras": cameras,
                                  "actor_se3_by_world": matrices, "actor_boxes_by_world": boxes,
                                  "rgb_sha256": ids, "render_three_cameras_seconds": timings})
        return {"case_id": case["id"], "input_sha256": entry["input_sha256"], "pair_id": case["pair_id"],
                "source_receipt_sha256": source["receipt_sha256"], "frames_sha256": digest(zipped),
                "focal_replay_exact": True, "exposures": exposures, "setup_seconds": setup_s,
                "render_seconds": perf_counter() - started, "manifest_sha256": digest(PANEL),
                "runtime": renderer_metadata(runtime, case, core), "render_entry_sha256": digest(Path(__file__))}
    finally:
        environment.close()
        gc.collect()
        import torch

        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind an explicitly authorized device")
    roster = selected(args.cases or ())
    import qwen_hugsim as core

    configure(core, 0, "alpa15-motion-render")
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry, raw in roster:
        case = normalize(raw)
        folder = SUPPLEMENT / case["id"]
        with (SUPPLEMENT / f".{case['id']}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            source = inspect_source(raw)
            if source["state"] != "source_ready":
                rows.append({"id": case["id"], "state": source["state"], "reason": source.get("reason")})
                continue
            if folder.is_dir():
                result = read(folder / "RENDER.json")
                require(result["input_sha256"] == entry["input_sha256"] and result["source_receipt_sha256"] == source["receipt_sha256"]
                        and result["frames_sha256"] == digest(folder / "frames.zip"), "Existing native supplement changed")
            else:
                with TemporaryDirectory(prefix=f".{case['id']}-", dir=SUPPLEMENT) as stage:
                    temporary = Path(stage) / "ready"
                    temporary.mkdir()
                    try:
                        result = render_one(core, entry, case, source, temporary)
                    except ValueError as exc:
                        rows.append({"id": case["id"], "state": "render_rejected", "reason": str(exc)})
                        write_local(SUPPLEMENT / f"{case['id']}-error.json", rows[-1])
                        print(case["id"], "supplement rejected", flush=True)
                        continue
                    write_local(temporary / "RENDER.json", result)
                    temporary.replace(folder)
            rows.append({"id": case["id"], "state": "complete", "receipt": str(folder / "RENDER.json")})
            print(case["id"], "verified t−250ms and native focal parity", flush=True)
    write_local(SUPPLEMENT / "coverage.json", {"requested": len(roster), "cases": rows})


if __name__ == "__main__":
    main()
