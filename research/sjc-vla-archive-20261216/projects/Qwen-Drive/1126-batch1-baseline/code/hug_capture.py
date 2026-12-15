"""Record Qwen inference and lossless observations for HUGSIM replay."""

from contextlib import ExitStack
from io import BytesIO
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import traceback
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image
import torch

from audit import RecordedPolicy
from batch_contract import encode
from hugsim_actor import HUG_CAMERAS, History
from policy import CAMERA_VIEWS, FRAME_OFFSETS_US, HISTORY_OFFSETS_US


def rgb_path(camera, timestamp):
    return f"{camera}/{timestamp}.png"


def requested_times(history, now):
    return {view: [max((ts for ts, _ in history.images[camera] if ts <= now + offset),
                       default=history.images[camera][0][0]) for offset in FRAME_OFFSETS_US]
            for camera, view in zip(HUG_CAMERAS, CAMERA_VIEWS, strict=True)}


def serve(connection, head):
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("HUGSIM workers require one assigned PPU")
    device = torch.cuda.get_device_properties(0)
    policy = RecordedPolicy(head)
    connection.send({"status": "READY", "device": device.name, "uuid": str(device.uuid)})
    history = None
    with ExitStack() as output:
        while True:
            kind, *args = connection.recv()
            if kind == "QUIT":
                return
            if kind == "BEGIN":
                output.close()
                seed, scenario, directory = args
                index, history = 0, History()
                root = Path(directory)
                frames = output.enter_context(zipfile.ZipFile(root / "camera-frames.zip", "x"))
                trace = output.enter_context((root / "inference.jsonl").open("xb"))
                connection.send({"status": "BEGIN", "session_seed": seed})
                continue
            if kind == "END":
                output.close()
                history = None
                connection.send({"status": "END"})
                continue
            if kind != "STEP" or history is None:
                raise ValueError(f"Unexpected HUGSIM command {kind}")
            started = perf_counter()
            photos, info = args
            scene = history.scene(photos, info)
            timestamp = int(scene.token)
            times = requested_times(history, timestamp)
            for name in HUG_CAMERAS:
                encoded = BytesIO()
                Image.fromarray(photos[name]).save(encoded, format="PNG", compress_level=1)
                frames.writestr(rgb_path(name, timestamp), encoded.getvalue())
            (plan, turn), = policy.recorded(scene, (seed + index,))[0].values()
            points = plan[4:40:5, :2]
            control = np.column_stack((-points[:, 1], points[:, 0]))
            row = {"sample_id": f"hugsim/{scenario}/{head}/{seed}/{index}", "scene": scenario,
                   "split": "full436", "model": head, "seed": seed, "decision_step": index,
                   "timestamp_us": timestamp, "native_trajectory": plan.tolist(),
                   "submitted_trajectory": control.tolist(), "coordinate_frame": "right_forward",
                   "source_hz": 10, "submitted_hz": 2,
                   "input": {"source": "camera-frames.zip", "camera_timestamps_us": times,
                             "camera_entries": {view: [rgb_path(cam, ts) for ts in times[view]]
                                                for cam, view in zip(HUG_CAMERAS, CAMERA_VIEWS, strict=True)},
                             "ego_observation": {"ego_box": [float(x) for x in info["ego_box"]],
                                                 "timestamp": float(info["timestamp"]),
                                                 "ego_velo": float(info["ego_velo"]),
                                                 "accelerate": float(info["accelerate"]),
                                                 "command": int(info["command"])},
                             "ego_source_timestamps_us": [m[0] for m in history.motion],
                             "history_offsets_us": HISTORY_OFFSETS_US.tolist(), "nav_command": int(scene.nav_command),
                             "driving_command": scene.driving_command.tolist()}, **turn}
            trace.write(encode(row) + b"\n")
            trace.flush()
            connection.send({"status": "STEP", "plan": control, "choice": 0, "candidate_count": 1,
                             "inference_seed": seed + index, "forced_candidates": [],
                             "milliseconds": 1000 * (perf_counter() - started)})
            index += 1


if __name__ == "__main__":
    with Connection(int(sys.argv[2])) as pipe:
        try:
            serve(pipe, sys.argv[1])
        except EOFError:
            pass
        except Exception:
            pipe.send({"status": "FAILED", "error": traceback.format_exc()})
            raise
