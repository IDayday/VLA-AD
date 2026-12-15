"""Audit the released Qwen-Drive direct-planning VLM cache, without a planner."""
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import sqlite3
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import qwen_backbone as backbone
from qwen_backbone_pack import COUNTS, SOURCE, source_rows

TASK = backbone.TASK
VENDOR = backbone.VENDOR
INTEGRATION = backbone.PROJECT / "1125-qwen_drive_integration/code/policy.py"
OBSERVATION = backbone.PROJECT / "1126-batch1-baseline/code/nav_input.py"
QUERIES = backbone.PROJECT / "1126-batch1-baseline/resources/nav-queries.json"
DB_ROOT = Path("/mnt/data/nuplan-full/full_root/splits")
VLM_FIELDS = ("input_ids", "pixel_values", "image_grid_thw")
CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0")
SPLITS = ("TRAIN", "TUNE", "TEST", "NAVHARD")
SELECT = {"TRAIN": 6, "TUNE": 4, "TEST": 4, "NAVHARD": 6}


def native_path(path):
    root = TASK / "runtime"
    path = Path(path).resolve()
    if not path.is_relative_to(root) or path == root or not path.relative_to(root).parts[0].startswith("qwen_native"):
        raise ValueError("Use this task's runtime/qwen_native* directory")
    return path


def definitions(path, names, scope, *, parent=None):
    """Evaluate only the named upstream definitions, without its planner imports."""
    syntax = ast.parse(path.read_text(), filename=str(path))
    source = syntax.body
    if parent is not None:
        source, = [node.body for node in source if isinstance(node, ast.ClassDef) and node.name == parent]
    found = {}
    for node in source:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            found[node.name] = node
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    found[target.id] = node
    if set(found) != set(names):
        raise RuntimeError(f"Upstream implementation contract changed at {path}")
    exec(compile(ast.Module(body=list(found.values()), type_ignores=[]), str(path), "exec"), scope)


def observation_reference():
    scene = backbone.native_scene()
    scope = {n: getattr(scene, n) for n in ("CAMERA_VIEWS", "CameraFrame", "DrivingScene")}
    scope.update(np=np, Image=Image, Path=Path, lru_cache=lru_cache, pickle=pickle)
    definitions(INTEGRATION, ("FRAME_OFFSETS_US", "HISTORY_OFFSETS_US", "DRIVING_COMMAND", "NAV_COMMAND",
                              "yaw_from_quaternion", "interpolate", "local_history", "driving_scene"), scope)
    definitions(OBSERVATION, ("CAMERAS", "COMMANDS", "load_frames", "observations", "load_scene"), scope)
    if scope["CAMERAS"] != CAMERAS:
        raise RuntimeError("Upstream camera channels changed")
    return SimpleNamespace(**scope)


def join_inputs():
    by_split = defaultdict(dict)
    for query, item in backbone.read_json(QUERIES).items():
        for split in item["splits"]:
            key = item["token"]
            if key in by_split[split]:
                raise ValueError(f"Duplicate Qwen observation {split}/{key}")
            by_split[split][key] = dict(item, query=query)
    samples, summaries = {}, {}
    for split in SPLITS:
        observed = set()
        lengths = Counter()
        groups = defaultdict(list)
        roots = set()
        log_paths = set()
        for block in source_rows(split):
            for row in block:
                key = row["token"]
                case = by_split[split][key]
                if key in observed:
                    raise ValueError(f"Duplicate task token {split}/{key}")
                observed.add(key)
                lengths[len(key)] += 1
                for name in ("raw_path", "sensor_root", "frame_index", "log_name", "synthetic", "history_frame_tokens"):
                    if name in row and row[name] != case.get(name, False if name == "synthetic" else None):
                        raise ValueError(f"Identical token has different {name}: {split}/{key}")
                if not isinstance(key, str) or len(key) not in (16, 17) or bool(case.get("synthetic")) != (len(key) == 17):
                    raise ValueError(f"Invalid full scene token: {split}/{key}")
                roots.add(case["sensor_root"])
                log_paths.add(case["raw_path"])
                if not case.get("synthetic") or split == "NAVHARD":
                    groups[bool(case.get("synthetic"))].append(case)
        if observed != set(by_split[split]) or len(observed) != COUNTS[split]:
            raise ValueError(f"Qwen and task split identities differ at {split}")
        missing_roots = sorted(root for root in roots if not Path(root).is_dir())
        if missing_roots:
            raise FileNotFoundError(missing_roots)
        reps = []
        logs = set()
        # Hash selection is deterministic and samples independent logs. Reserve half
        # of NAVHARD for synthetic rows and preserve its full 17-character identity.
        per_group = SELECT[split] // len(groups)
        for group in groups.values():
            ordered = sorted(group, key=lambda v: hashlib.sha256(("native-v1/" + v["token"]).encode()).digest())
            taken = 0
            for case in ordered:
                log = case["log_name"]
                if log not in logs or case.get("synthetic"):
                    logs.add(log)
                    reps.append(case)
                    taken += 1
                if taken == per_group:
                    break
            if taken != per_group:
                raise ValueError(f"Insufficient independent log samples for {split}")
        samples[split] = reps
        summaries[split] = {"count": len(observed), "full_token_lengths": lengths, "image_roots": sorted(roots),
                            "raw_metadata_paths": len(log_paths),
                            "plan_sha256": backbone.sha(SOURCE / split / "plan.json")}
    return samples, summaries


def read_image_times(case, paths):
    if case.get("synthetic"):
        return None, "synthetic_render_has_no_native_camera_clock"
    name = case["log_name"] + ".db"
    matches = [DB_ROOT / subset / name for subset in ("trainval", "test") if (DB_ROOT / subset / name).is_file()]
    if not matches:
        return None, "nuplan_log_database_absent"
    if len(matches) != 1:
        raise ValueError(f"Could not bind immutable nuPlan camera metadata for {case['token']}")
    out = {}
    with closing(sqlite3.connect(matches[0].resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for camera, items in paths.items():
            out[camera] = []
            for item in items:
                row = db.execute(
                    "SELECT image.timestamp, image.filename_jpg, camera.channel FROM image JOIN camera "
                    "ON image.camera_token=camera.token WHERE image.token=?",
                    (bytes.fromhex(Path(item).stem),),
                ).fetchone()
                if row is None or row[2] != camera or Path(row[1]).name != Path(item).name:
                    raise ValueError(f"Cannot bind capture clock to image {item} at {camera}: {row!r}")
                out[camera].append(row[0])
    return out, str(matches[0])


def audit_scene(references, case, *, decode=False):
    start = perf_counter()
    scene, metadata = references.load_scene(case)
    latency = perf_counter() - start
    history, times, paths, selected, regular = references.observations(case)
    if metadata["camera_paths"] != paths or list(times[selected]) != metadata["camera_timestamps_us"]:
        raise ValueError("Qwen observation clock/path diverged")
    if any(index not in range(4) for index in selected) or selected[-1] != 3 or np.any(times[selected] > times[-1]):
        raise ValueError("Unexpected observation index outside visible temporal window")
    if references.HISTORY_OFFSETS_US[-1] != 0 or not np.array_equal(scene.history[-1], np.zeros(3)):
        raise ValueError("Ego history extends beyond or fails to anchor at the current pose")
    camera_paths = dict(zip(CAMERAS, (paths[view] for view in references.CAMERA_VIEWS), strict=True))
    resolutions = {}
    angles = {}
    for camera, items in camera_paths.items():
        resolutions[camera] = []
        angles[camera] = []
        for ix, item in zip(selected, items, strict=True):
            with Image.open(item) as image:
                if decode:
                    image.load()
                resolutions[camera].append(list(image.size))
            rotation = history[ix]["cams"][camera]["sensor2lidar_rotation"]
            axis = np.asarray(rotation)[:, 2]
            angles[camera].append(float(np.degrees(np.arctan2(axis[1], axis[0]))))
        bounds = {"CAM_F0": (-15, 15), "CAM_L0": (15, 100), "CAM_R0": (-100, -15)}
        if not all(bounds[camera][0] < value < bounds[camera][1] for value in angles[camera]):
            raise ValueError(f"Calibration yaw does not match {camera} for {case['token']}: {angles[camera]}")
    captures, clock_source = read_image_times(case, camera_paths)
    offsets = None if captures is None else {
        camera: [int(t - slot) for t, slot in zip(selected_times, times[selected], strict=True)]
        for camera, selected_times in captures.items()
    }
    absolute = None if captures is None else {
        camera: [int(t - times[-1]) for t in selected_times] for camera, selected_times in captures.items()
    }
    info = dict(token=case["token"], query=case["query"], log=case["log_name"], synthetic=bool(case.get("synthetic")),
                timestamp_offsets_us=(times - times[-1]).tolist(),
                selected_timestamp_offsets_us=(times[selected] - times[-1]).tolist(), selected_indices=selected,
                regular=regular, camera_clock_source=clock_source,
                capture_minus_slot_us=offsets, capture_minus_anchor_us=absolute,
                camera_optical_axis_yaw_deg=angles, decoded_dimensions=resolutions, image_paths=camera_paths,
                history_recipe=metadata["history_recipe"], ego_history_min_offset_us=-1500000,
                ego_history_max_offset_us=0, current_navigation=metadata["navigation"],
                observation_seconds=latency)
    return scene, info


class VLMWrapper:
    """Shape of the released conditional model used by the reference prefill."""
    def __init__(self, model):
        self.model = model

    def __call__(self, **kwargs):
        return self.model(**kwargs)


class NativeVLM:
    def __init__(self, cache, device):
        cache = native_path(cache)
        with patch.object(backbone, "runtime_path", native_path):
            self.bare = backbone.QwenBackbone(device, cache)
        self.model = self.bare.model
        self.processor = self.bare.inputs.processor
        self.device = self.bare.device
        self.layers = [i for i, kind in enumerate(self.model.config.text_config.layer_types)
                       if kind == "full_attention"]
        if not self.layers:
            raise ValueError("Released backbone has no expert-consumable full-attention layers")
        scope = dict(torch=torch)
        defs = ("_modality_ids", "_rope_positions", "_scene_cache", "_prefill")
        definitions(VENDOR / "modeling_qwen_drive.py", defs, scope, parent="QwenDriveForPlanning")
        self.reference = type("UpstreamPrefill", (), {name: scope[name] for name in defs})()
        self.reference.config = SimpleNamespace(vlm_config=self.model.config, full_attention_layers=self.layers)
        self.reference.vlm = VLMWrapper(self.model)

    def inputs(self, scene):
        cpu = self.processor(scene, with_reasoning=False, device="cpu")
        if cpu["image_grid_thw"].shape != (12, 3):
            raise ValueError("Expected all 12 native camera/time observations")
        return {name: cpu[name] for name in VLM_FIELDS}

    @torch.inference_mode()
    def extract(self, inputs, *, timed=False):
        modality = inputs["input_ids"].eq(self.model.config.image_token_id).long()
        handles = []
        if timed:
            before, after = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            handles = [self.model.visual.register_forward_pre_hook(lambda *_: before.record()),
                       self.model.visual.register_forward_hook(lambda *_: after.record())]
        try:
            output = self.model(**inputs, mm_token_type_ids=modality, use_cache=True)
        finally:
            for handle in handles:
                handle.remove()
        positions, _ = self.model.get_rope_index(inputs["input_ids"], mm_token_type_ids=modality,
                                                image_grid_thw=inputs["image_grid_thw"])
        past = output.past_key_values
        scene_cache = [(past.layers[i].keys.movedim(1, 2), past.layers[i].values.movedim(1, 2)) for i in self.layers]
        anchor = positions[..., -1]
        if timed:
            torch.cuda.synchronize(self.device)
        return scene_cache, anchor, (before.elapsed_time(after) / 1e3 if timed else None)


def validate_gpu(runner, scene, item):
    start = perf_counter()
    inputs = runner.inputs(scene)
    prepare = perf_counter() - start
    torch.cuda.reset_peak_memory_stats(runner.device)
    start = perf_counter()
    gpu = {name: value.to(runner.device) for name, value in inputs.items()}
    cache, anchor, visual = runner.extract(gpu, timed=True)
    prefill = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(runner.device)
    reserved = torch.cuda.max_memory_reserved(runner.device)

    official, official_anchor = runner.reference._prefill(gpu)
    checks = [[torch.equal(a, b) for a, b in zip(pair, ref, strict=True)]
              for pair, ref in zip(cache, official, strict=True)]
    if not all(all(row) for row in checks) or not torch.equal(anchor, official_anchor):
        raise RuntimeError(f"Native reference mismatch at {item['token']}")
    token_len = inputs["input_ids"].shape[-1]
    image_len = inputs["input_ids"].eq(runner.model.config.image_token_id).sum().item()
    image_grids = inputs["image_grid_thw"].tolist()
    merge = runner.model.config.vision_config.spatial_merge_size
    expected_counts = [time * (height // merge) * (width // merge) for time, height, width in image_grids]
    if image_len != sum(expected_counts):
        raise ValueError("The model input image spans disagree with official image grids")
    k = cache[0][0]
    expected_shape = (1, token_len, runner.model.config.text_config.num_key_value_heads,
                      runner.model.config.text_config.head_dim)
    if any(tensor.dtype != torch.bfloat16 or tensor.shape != expected_shape or not bool(torch.isfinite(tensor).all())
           for pair in cache for tensor in pair):
        raise ValueError("Unexpected released-cache layer shape, dtype, or value")
    stop = runner.bare.inputs.tokenizer.decode(inputs["input_ids"][0, -4:].tolist())
    item.update(total_tokens=token_len, image_tokens=image_len, text_and_control_tokens=token_len - image_len,
                image_grid_thw=image_grids, image_tokens_in_view_time_order=expected_counts,
                token_ids_sha256=hashlib.sha256(inputs["input_ids"].numpy().tobytes()).hexdigest(),
                input_close_assistant_tail=stop, cache_shape=list(k.shape),
                cache_payload_bytes=sum(tensor.nbytes for pair in cache for tensor in pair),
                expert_anchor=anchor.cpu().flatten().tolist(),
                exact_key_value_by_full_attention_layer=checks, exact_anchor=True,
                peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                input_processor_seconds=prepare, gpu_prefill_and_transfer_seconds=prefill,
                gpu_visual_seconds=visual)
    return item


def summarize(rows, total):
    warm = rows[1:]
    fields = ("observation_seconds", "input_processor_seconds", "gpu_prefill_and_transfer_seconds", "gpu_visual_seconds")
    totals = [sum(row[key] for key in fields[:3]) for row in warm]
    percentiles = {key: np.percentile([row[key] for row in warm], [50, 90]).tolist() for key in fields}
    percentiles["measured_single_worker_e2e"] = np.percentile(totals, [50, 90]).tolist()
    rate = len(warm) / sum(totals)
    median_bytes = int(np.median([row["cache_payload_bytes"] for row in rows]))
    return {"first_sample_excluded": rows[0]["token"], "warm_samples": len(warm), "seconds_p50_p90": percentiles,
            "single_worker_imagesets_per_second": rate,
            "extrapolated_16_card_hours_at_90_and_70_percent": [total / (16 * rate * x * 3600) for x in (.9, .7)],
            "extrapolated_total_uncompressed_cache_bytes": total * median_bytes,
            "max_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
            "max_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
            "estimated_cohort_rows": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("assets", "train-gpu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=TASK / "runtime/qwen_native_smoke/cache")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = TASK / "records"
    output = args.output.resolve()
    if output.parent != root or not output.name.startswith("qwen_native"):
        raise ValueError("Place receipts in records/qwen_native*")
    torch.set_num_threads(1)
    samples, totals = join_inputs()
    reference = observation_reference()
    receipt = {"mode": args.mode, "released_mode": "direct_planning",
               "source_sha256": {str(path): backbone.sha(path) for path in (Path(__file__), INTEGRATION, OBSERVATION,
                                  QUERIES, VENDOR / "scene.py", VENDOR / "modeling_qwen_drive.py")},
               "binding": backbone.binding(verify_weights=False), "split_inputs": totals, "rows": {}}
    if args.mode == "assets":
        for split in SPLITS:
            receipt["rows"][split] = [audit_scene(reference, case, decode=True)[1] for case in samples[split]]
    else:
        started = perf_counter()
        model = NativeVLM(args.cache, args.device)
        receipt.update(vlm_only_weight_count=model.bare.key_count, full_attention_layers=model.layers,
                       torch=str(torch.__version__), device=torch.cuda.get_device_name(model.device),
                       model_load_seconds=perf_counter() - started)
        rows = []
        for case in samples["TRAIN"]:
            scene, info = audit_scene(reference, case)
            rows.append(validate_gpu(model, scene, info))
            print(info["token"], info["total_tokens"], info["image_tokens"], info["gpu_prefill_and_transfer_seconds"], flush=True)
        receipt["rows"]["TRAIN"] = rows
        receipt["timings"] = summarize(rows, sum(COUNTS.values()))
    with output.open("x") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
