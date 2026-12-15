"""Replay observed six-camera AlpaSim decisions without changing the formal driver."""

from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import statistics
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from audit_streams import CAMERAS, OUT, ROOT, TASK, rows, trace_for
from common import bind, once

sys.path.insert(0, str(TASK / "src/edge_external"))
from policy import G2, auxiliary, fingerprint
from alpasim_driver.models.alpamayo_base import build_ego_history


def snapshots(receipt):
    trace, asl, _, data = trace_for(receipt)
    entries = {r["t0_us"]: r for r in data}
    images = {}
    transport_hashes = {}
    poses = {}
    states = {}
    nav = None
    for kind, event in rows(asl):
        if kind == "driver_camera_image":
            photo = event.driver_camera_image.camera_image
            key = photo.logical_id, photo.frame_end_us
            if key not in images:
                with Image.open(BytesIO(photo.image_bytes)) as image:
                    images[key] = torch.from_numpy(np.array(image)).permute(2, 0, 1)
                transport_hashes[key] = sha256(photo.image_bytes).hexdigest()
        elif kind == "driver_ego_trajectory":
            ego = event.driver_ego_trajectory
            for pose, state in zip(ego.trajectory.poses, ego.dynamic_states, strict=True):
                poses[pose.timestamp_us] = pose
                states[pose.timestamp_us] = state
        elif kind == "navigation_instruction":
            nav = event.navigation_instruction.instruction_text
        elif kind == "driver_request":
            t0 = event.driver_request.time_now_us
            if t0 not in entries:
                raise ValueError(f"Unregistered request timestamp: {t0}")
            row = entries.pop(t0)
            observation = row["observation"]
            camera = observation["camera_slots"]
            offsets = observation["capture_offsets_us"]
            if nav != observation["nav"]:
                raise ValueError("Recorded navigation received before the request differs")
            image_ids = [(CAMERAS[i], t0 + off) for i, off in zip(camera, offsets, strict=True)]
            frame = torch.stack([images[k] for k in image_ids])[:, None]
            if "capture_sha256" in observation and [fingerprint(im) for im in frame] != observation["capture_sha256"]:
                raise ValueError("As-received AlpaSim camera tensor differs")
            xyz, rot, _ = build_ego_history([poses[t] for t in sorted(poses) if t <= t0], t0, 20, .1)
            ids = [4, 9, 14, 19]
            orient = rot[0, 0, ids].numpy()
            planar = np.column_stack((xyz[0, 0, ids, :2].numpy(), np.arctan2(orient[:, 1, 0], orient[:, 0, 0])))
            motion = states[t0]
            aux = auxiliary(planar, row["command"],
                            (motion.linear_velocity.x, motion.linear_velocity.y,
                             motion.linear_acceleration.x, motion.linear_acceleration.y))
            if fingerprint(aux) != observation["aux_sha256"]:
                raise ValueError(f"Real causal ego conditioning differs at {t0}")
            sample = {"image_frames": frame, "camera_indices": torch.tensor(camera),
                      "absolute_timestamps": torch.tensor(offsets), "nav_text": [nav],
                      "ego_history_xyz": xyz[0], "ego_history_rot": rot[0]}
            yield sample, aux, {**row, "camera_content": [transport_hashes[k] for k in image_ids]}
    if entries:
        raise ValueError(f"Missed native driver decisions in {trace}")


class ResizeCache:
    """Exact decoded RGB content and native resize options determine each cached value."""

    def __init__(self, original, *, use_transport=False):
        self.use_transport = use_transport
        self.frame_index = 0
        self.transport = None
        self.original = original
        self.values = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.key_seconds = 0.

    def bind(self, row):
        self.transport = row["camera_content"]
        self.frame_index = 0

    def check(self):
        if self.use_transport and self.frame_index != len(self.transport):
            raise ValueError("The native processor did not consume the bound capture order")

    def __call__(self, tensor, size, *args, **kwargs):
        started = perf_counter()
        if self.use_transport:
            content = self.transport[self.frame_index]
            self.frame_index += 1
        else:
            content = fingerprint(tensor)
        key = (content, tuple(tensor.shape), str(tensor.dtype), tuple(size), str(args), str(kwargs))
        self.key_seconds += perf_counter() - started
        if key in self.values:
            self.hits += 1
            self.values.move_to_end(key)
            return self.values[key]
        self.misses += 1
        value = self.original(tensor, size, *args, **kwargs)
        self.values[key] = value
        if len(self.values) > 192:
            self.values.popitem(last=False)
        return value


class ProjectedCache:
    """Probe per-image projected tensors without changing the language prompt or RoPE."""

    def __init__(self, original):
        self.original = original
        self.store = OrderedDict()
        self.content = None
        self.hits = 0
        self.misses = 0
        self.projected = None

    def bind(self, row):
        self.content = row["camera_content"]

    def __call__(self, pixels, grid, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        # Native images are packed consecutively, starting with one grid row per frame.
        layouts = [tuple(row) for row in grid.tolist()]
        if len(layouts) != len(self.content) or any(t != 1 for t, _, _ in layouts):
            raise ValueError("Expected single-frame vision grids in canonical message order")
        keys = [(*layout, content) for layout, content in zip(layouts, self.content, strict=True)]
        missing = [i for i, key in enumerate(keys) if key not in self.store]
        self.misses += len(missing)
        self.hits += len(keys) - len(missing)
        if missing:
            if len(missing) == len(keys):
                native = self.original(pixels, grid, **kwargs)
            else:
                counts = [t*h*w for t,h,w in layouts]
                chunks = torch.split(pixels, counts)
                native = self.original(torch.cat([chunks[i] for i in missing]),
                                       grid[missing], **kwargs)
            for i, value in zip(missing, native.pooler_output, strict=True):
                self.store[keys[i]] = value.clone()
        image_features = []
        for key in keys:
            self.store.move_to_end(key)
            image_features.append(self.store[key])
        while len(self.store) > 192:
            self.store.popitem(last=False)
        self.projected = image_features
        return BaseModelOutputWithPooling(pooler_output=tuple(image_features))


class Measurement:
    def __init__(self, model):
        self.model = model
        self.observed = {}
        self.timings = {}
        self.prepare = model.edge.prepare_sample
        self.forward = model.edge.forward
        self.visual = model.edge.vlm.visual
        self.image_features = model.edge.vlm.get_image_features
        self.projected = None
        self.before_hook = self.visual.register_forward_pre_hook(self.before_vision)
        self.after_hook = self.visual.register_forward_hook(self.after_vision)

    def close(self):
        self.before_hook.remove()
        self.after_hook.remove()

    def before_vision(self, module, args):
        torch.cuda.synchronize()
        self.started = perf_counter()

    def after_vision(self, module, args, output):
        torch.cuda.synchronize()
        self.timings["vision"] = perf_counter() - self.started
        self.vision_type = type(module).__name__

    def measure_prepare(self, sample, timestamp):
        start = perf_counter()
        result = self.prepare(sample, timestamp)
        self.timings["prepare"] = perf_counter() - start
        self.observed["processor"] = {key: fingerprint(value) for key, value in result[0]["tokenized_data"].items()}
        self.observed["history"] = {key: fingerprint(result[0][key]) for key in ("ego_history_xyz", "ego_history_rot")}
        return result

    def measure_forward(self, *args, **kwargs):
        start = perf_counter()
        result = self.forward(*args, **kwargs)
        torch.cuda.synchronize()
        self.timings["vlm"] = perf_counter() - start
        self.observed["feature"] = {key: fingerprint(result[key]) for key in ("z", "query")}
        return result

    def observe_image_features(self, *args, **kwargs):
        output = self.image_features(*args, **kwargs)
        self.projected = output.pooler_output
        return output

    def step(self, sample, aux, row, projection=None):
        self.observed.clear()
        self.timings.clear()
        self.projected = None
        image_method = self.observe_image_features if projection is None else projection
        with (patch.object(self.model.edge, "prepare_sample", self.measure_prepare),
              patch.object(self.model.edge, "forward", self.measure_forward),
              patch.object(self.model.edge.vlm, "get_image_features", image_method)):
            torch.cuda.synchronize()
            start = perf_counter()
            raw, _, slot = self.model.predict(sample, 0, aux, row["seed"])
            torch.cuda.synchronize()
            self.timings["total"] = perf_counter() - start
        values = self.projected if projection is None else projection.projected
        self.observed["projected_images"] = [fingerprint(value) for value in values]
        if "vision" not in self.timings:
            raise ValueError("The inference did not call the registered visual tower")
        raw = np.ascontiguousarray(raw)
        return {"timings": self.timings.copy(), "tensors": self.observed.copy(),
                "poses": raw.tolist(), "plan_sha256": fingerprint(raw), "slot": slot}


def medians(rows):
    return {key: statistics.median(row["timings"][key] for row in rows[1:])
            for key in rows[0]["timings"]}


def run():
    torch.set_num_threads(1)
    source, = (ROOT / "dsw-v2/rank-00/native-soft-mix/receipts").glob("*.json")
    from audit_streams import read

    audit = read(OUT / "audit.json")
    if not any(x["receipt"] == bind(source) and x["counts"]["ever_seen_exact_camera_jpeg"] > 0 for x in audit["sources"]):
        raise ValueError("No empirical exact reuse for the selected source")
    observations = list(snapshots(source))
    g2 = G2("native-soft-mix")
    from alpamayo2edge_sft import processor

    measure = Measurement(g2)
    # Reuse an identical pinned process, warmed kernels and captured inputs.
    try:
        measure.step(*observations[0])
        first = [measure.step(*r) for r in observations]
        cache = ResizeCache(processor.resize, use_transport=True)
        cached = []
        with patch.object(processor, "resize", cache):
            for frame in observations:
                cache.bind(frame[2])
                cached.append(measure.step(*frame))
                cache.check()
        projector = ProjectedCache(measure.image_features)
        projected = []
        for frame in observations:
            projector.bind(frame[2])
            projected.append(measure.step(*frame, projection=projector))
        # The reverse order checks drift across the single-device runs.
        again = [measure.step(*r) for r in observations]
    finally:
        measure.close()
    for anchor, left, middle, right in zip((r[2] for r in observations), first, cached, again, strict=True):
        if left["plan_sha256"] != anchor["plan_sha256"]:
            raise ValueError(f"Replayed real trajectory differs at {anchor['t0_us']}")
        if any(left[k] != entry[k] for entry in (middle, right) for k in ("tensors", "plan_sha256", "slot")):
            raise ValueError("Resize memoization changed model tensors or the physical trajectory")
        expected = anchor["observation"]
        if "tokens_sha256" in expected and (left["tensors"]["processor"] != expected["tokens_sha256"] or
                                            left["tensors"]["history"] != expected["history_sha256"]):
            raise ValueError("Replayed native processor tensors differ from original")
    projection_check = []
    for left, candidate in zip(first, projected, strict=True):
        diff = np.asarray(left["poses"], dtype=np.float64) - np.asarray(candidate["poses"], dtype=np.float64)
        projection_check.append({"equal_tensors": left["tensors"] == candidate["tensors"],
                                 "equal_slot": left["slot"] == candidate["slot"],
                                 "identical_plan": left["plan_sha256"] == candidate["plan_sha256"],
                                 "max_xy_m": float(np.linalg.norm(diff[:, :2], axis=-1).max())})
    result = {"status": "EXACT_REAL_ALPASIM_RESIZE_GATE_ACCEPTED", "frames": len(first), "receipt": bind(source),
              "vision_module": measure.vision_type, "cache":{"hits": cache.hits, "misses": cache.misses,
                                                              "key_seconds": cache.key_seconds},
              "median_warm": {"plain_first": medians(first), "resize_cache": medians(cached),
                              "plain_last": medians(again), "projected_cache": medians(projected)},
              "projected_cache": {"hits": projector.hits, "misses": projector.misses,
                                  "exact": all(d["equal_tensors"] and d["identical_plan"] for d in projection_check),
                                  "comparisons": projection_check},
              "plain_first": first, "cached": cached, "plain_last": again, "projected": projected}
    once(OUT / "resize-probe.json", result)
    print(result["status"], result["median_warm"], result["cache"], flush=True)


if __name__ == "__main__":
    run()
