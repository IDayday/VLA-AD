"""Build a score-free index of naturally matched HUGSIM worlds and their first inputs."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import yaml

from feedback_data import save_arrays, save_json

TASK = Path(__file__).resolve().parents[1]
FIRST = TASK / "results/hugsim-contrast/first_inputs.npz"
POPULATION = Path("/mnt/workspace/Qwen-Drive/1126-batch1-baseline/resources/hugsim.json")
DATA = Path("/mnt/data/hugsim")
SOURCE = Path("/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/vendor/"
              "HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e")
OUT = TASK / "inputs/world-pairs"
CAMERAS = ("<FRONT VIEW>", "<FRONT LEFT VIEW>", "<FRONT RIGHT VIEW>")
NONVISUAL = ("ego_observation", "ego_source_timestamps_us", "history_offsets_us",
             "nav_command", "driving_command", "camera_timestamps_us", "camera_entries")
VISIBILITY_DELTA = 2
VISIBILITY_PIXELS = 32
VISIBILITY_COMPONENT = 16


def sha(path):
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def stable_id(value):
    return hashlib.sha256(value.encode()).hexdigest()


def actor_plan(row):
    a, b, height, yaw, speed, model, planner, args = row
    asset = DATA / "3DRealCar" / model
    dims = asset / "wlh.json"
    return {
        "yaml_ab_height_yaw_speed": list(map(float, (a, b, height, yaw, speed))),
        "model": model, "planner": planner, "args": args, "wlh_m": read_json(dims),
        "dimensions_source": str(dims), "dimensions_sha256": sha(dims),
        "model_checkpoint": str(asset / "gs.pth"),
    }


def classify(left, right):
    a, b = left["yaml"]["plan_list"], right["yaml"]["plan_list"]
    if a == b:
        return "identical_plans", []
    if len(a) > len(b):
        a, b = b, a
    if not a and len(b) == 1:
        return "empty_vs_single", [0]
    if len(b) == len(a) + 1:
        positions = [j for j in range(len(b)) if b[:j] + b[j + 1:] == a]
        if len(positions) == 1:
            return "common_plus_one", positions
    if len(a) == len(b):
        changes = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if len(changes) == 1 and a[changes[0]][5] == b[changes[0]][5]:
            return "same_asset_one_plan_changed", changes
    return "multiple_or_replaced_plans", []


def load_worlds():
    definitions = {row["scenario_id"]: row for row in read_json(POPULATION)}
    with np.load(FIRST, allow_pickle=False) as src:
        original = {key: src[key] for key in ("scenario", "reconstruction", "episode", "heads", "seeds",
                                               "trajectory", "ego", "first_line_sha256", "reasoning",
                                               "input_sha256", "expert_noise_sha256", "simulator_seed")}
    count = len(original["scenario"])
    if set(original["scenario"]) != set(definitions) or count != 436:
        raise ValueError("HUGSIM population changed")
    native_all = np.empty((count, 2, 3, 50, 3), dtype=np.float32)
    texts = np.empty((count, 2, 3), dtype=object)
    worlds = []
    for i, scenario in enumerate(original["scenario"]):
        entry = definitions[scenario]
        yaml_path = Path(entry["source"]["path"])
        if sha(yaml_path) != entry["source"]["sha256"]:
            raise ValueError(f"Changed HUGSIM YAML for {scenario}")
        cfg = yaml.safe_load(yaml_path.read_text())
        model_dir = DATA / "scenes" / entry["dataset"] / cfg["scene_name"]
        camera_cfg = SOURCE / "configs/sim" / f"{entry['dataset']}_camera.yaml"
        meta = {
            "index": i, "scenario": scenario, "reconstruction": original["reconstruction"][i],
            "dataset": entry["dataset"], "yaml_path": str(yaml_path), "yaml": cfg,
            "yaml_sha256": entry["source"]["sha256"], "model_dir": str(model_dir.resolve()),
            "scene_model": str(model_dir / "scene.pth"), "camera_cfg": str(camera_cfg),
            "reconstruction_cfg_sha256": sha(model_dir / "cfg.yaml"),
            "camera_cfg_sha256": sha(camera_cfg), "ground_parameters": str(model_dir / "ground_param.pkl"),
            "actors": [actor_plan(p) for p in cfg["plan_list"]],
            "simulator_seed": int(original["simulator_seed"][i]),
        }
        slots = []
        for h, head in enumerate(original["heads"].tolist()):
            head = head.decode()
            seeds = []
            for k, seed in enumerate(original["seeds"].tolist()):
                episode = Path(original["episode"][i, h, k])
                with (episode / "inference.jsonl").open("rb") as f:
                    raw = f.readline()
                observed_sha = hashlib.sha256(raw).hexdigest()
                if observed_sha != original["first_line_sha256"][i, h, k].decode():
                    raise ValueError(f"First decision changed at {episode}")
                row = json.loads(raw)
                obs = row["input"]
                native = np.asarray(row["native_trajectory"], dtype=np.float32)
                if ((row["scene"], row["model"], row["seed"], row["decision_step"]) != (scenario, head, seed, 0)
                        or native.shape != (50, 3) or not np.isfinite(native).all()
                        or not np.array_equal(native[4:40:5], original["trajectory"][i, h, k])):
                    raise ValueError(f"Unmatched first candidate at {episode}")
                if row["reasoning"] != original["reasoning"][i, h, k]:
                    raise ValueError(f"Changed text at {episode}")
                native_all[i, h, k] = native
                texts[i, h, k] = row["assistant_text"]
                seeds.append({
                    "sample_id": row["sample_id"], "trace_file": str(episode / "inference.jsonl"),
                    "first_line_sha256": observed_sha, "camera_zip": str(episode / obs["source"]),
                    "first_camera_entries": {view: obs["camera_entries"][view][-1] for view in CAMERAS},
                    "actor_pose_trace": str(episode / "data.pkl"), "text": row["reasoning"],
                    "assistant_text": row["assistant_text"],
                })
                values = {name: obs[name] for name in NONVISUAL}
                if h == k == 0:
                    meta["nonvisual"] = values
                elif values != meta["nonvisual"]:
                    raise ValueError(f"Initial nonvisual fields differ within {scenario}")
            slots.append(seeds)
        meta["sample_slots"] = slots
        meta["static_scene_points"] = str(Path(slots[0][1]["actor_pose_trace"]).with_name("scene.ply"))
        meta["drivable_ground_points"] = str(Path(slots[0][1]["actor_pose_trace"]).with_name("ground.ply"))
        worlds.append(meta)
        if (i + 1) % 100 == 0:
            print(f"first decisions {i + 1}/{count}", flush=True)
    return worlds, {**original, "native": native_all, "assistant_text": texts.astype(str)}


def match_worlds(worlds, original):
    groups = defaultdict(list)
    for world in worlds:
        groups[world["reconstruction"]].append(world)
    pairs = []
    for group in groups.values():
        for left, right in combinations(group, 2):
            left_plans, right_plans = left["yaml"]["plan_list"], right["yaml"]["plan_list"]
            if len(left_plans) > len(right_plans):
                left, right = right, left
            i, j = left["index"], right["index"]
            delta = {key: [left["yaml"][key], right["yaml"][key]] for key in sorted(left["yaml"])
                     if key not in ("mode", "plan_list") and left["yaml"][key] != right["yaml"][key]}
            nonvisual = [key for key in NONVISUAL if left["nonvisual"][key] != right["nonvisual"][key]]
            ego_delta = np.abs(original["ego"][i] - original["ego"][j])
            tags = []
            if delta:
                tags.append("yaml_non_actor_changed")
            if nonvisual or np.any(ego_delta):
                tags.append("first_nonvisual_changed")
            if left["model_dir"] != right["model_dir"] or left["camera_cfg_sha256"] != right["camera_cfg_sha256"]:
                tags.append("static_reconstruction_or_camera_changed")
            category, changed_indices = classify(left, right)
            if category == "identical_plans":
                tags.append("same_actor_configuration")
            pair = {
                "pair_id": stable_id(left["scenario"] + "|" + right["scenario"])[:16],
                "world_indices": [i, j], "control": left["scenario"], "treatment": right["scenario"],
                "reconstruction": left["reconstruction"], "dataset": left["dataset"],
                "classification": category, "changed_actor_indices": changed_indices,
                "config_exact": not tags, "exclusion_reasons": tags, "changed_yaml_fields": delta,
                "changed_nonvisual_fields": nonvisual, "initial_ego_abs_delta": ego_delta.tolist(),
                "simulator_seed_equal": left["simulator_seed"] == right["simulator_seed"],
                "action_noise_equal": (original["expert_noise_sha256"][i] ==
                                       original["expert_noise_sha256"][j]).tolist(),
            }
            if category == "empty_vs_single":
                pair["added_actor"] = right["actors"][0]
            pairs.append(pair)
    return pairs


@lru_cache(maxsize=12)
def read_rgb(path, entries):
    with zipfile.ZipFile(path) as archive:
        return tuple(cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
                     for name in entries)


def rgb_metrics(a, b):
    if a is None or b is None or a.shape != b.shape:
        raise ValueError("Camera images are missing or have changed geometry")
    diff = cv2.absdiff(a, b)
    height, width = diff.shape[:2]
    support = np.max(diff, axis=2)
    changed = support > VISIBILITY_DELTA
    yy, xx = np.nonzero(changed)
    count = len(xx)
    if count:
        _, _, components, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
        biggest = int(components[1:, cv2.CC_STAT_AREA].max())
        bbox = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
        rows = np.minimum(7, yy * 8 // height)
        cols = np.minimum(11, xx * 12 // width)
        heat = np.bincount(rows * 12 + cols, minlength=96)
        dense = np.sort(heat)[-4:].sum()
    else:
        biggest, bbox, dense = 0, None, 0
    return {
        "width": width, "height": height, "rgb_mae": float(diff.mean()),
        "changed_any_pixels": int(np.count_nonzero(support)), "changed_gt2_pixels": count,
        "changed_gt2_fraction": count / (width * height), "max_channel_delta": int(support.max()),
        "gt2_extent_xyxy": bbox, "largest_gt2_component_px": biggest,
        "top4_of_8x12_tile_support_fraction": float(dense / count if count else 0),
        "visible_rgb_change": count >= VISIBILITY_PIXELS and biggest >= VISIBILITY_COMPONENT,
    }, support


def world_images(world, h=0, seed_index=1):
    slot = world["sample_slots"][h][seed_index]
    return read_rgb(slot["camera_zip"], tuple(slot["first_camera_entries"][view] for view in CAMERAS))


def make_panel(a, b, support, names, path):
    rows = []
    for aa, bb, delta, text in zip(a, b, support, names, strict=True):
        preview = cv2.applyColorMap(np.minimum(delta.astype(np.int32) * 12, 255).astype(np.uint8),
                                   cv2.COLORMAP_INFERNO)
        panes = [cv2.resize(c, (360, 205), interpolation=cv2.INTER_AREA) for c in (aa, bb, preview)]
        row = np.concatenate(panes, axis=1)
        cv2.putText(row, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .56, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 91]):
        raise OSError(path)


def check_rgb(pairs, worlds, out):
    exact = [pair for pair in pairs if pair["classification"] == "empty_vs_single" and pair["config_exact"]]
    # Choose panels by input identity, with one ConstantPlanner and one AttackPlanner per dataset if present.
    groups = defaultdict(list)
    for pair in exact:
        groups[(pair["dataset"], pair["added_actor"]["planner"])].append(pair)
    panels = {min(group, key=lambda row: row["pair_id"])["pair_id"] for group in groups.values()}
    repeats = set()
    for i, pair in enumerate(exact, 1):
        lhs, rhs = [worlds[j] for j in pair["world_indices"]]
        left, right = world_images(lhs), world_images(rhs)
        stats = [rgb_metrics(a, b) for a, b in zip(left, right, strict=True)]
        rgb = dict(zip(CAMERAS, [x for x, _ in stats], strict=True))
        pair["rgb"] = rgb
        pair["rgb_visible"] = any(s["visible_rgb_change"] for s in rgb.values())
        pair["rgb_exact_all_views"] = all(s["changed_any_pixels"] == 0 for s in rgb.values())
        if pair["pair_id"] in panels:
            path = out / "panels" / f"{pair['pair_id']}.jpg"
            make_panel(left, right, [y for _, y in stats], CAMERAS, path)
            pair["panel_file"] = str(path)
            for world in (lhs, rhs):
                if world["index"] not in repeats:
                    repeat = [rgb_metrics(a, b)[0] for a, b in
                              zip(world_images(world), world_images(world, h=1, seed_index=0), strict=True)]
                    world["repeat_rgb_cross_seed"] = dict(zip(CAMERAS, repeat, strict=True))
                    repeats.add(world["index"])
        if i % 25 == 0:
            print(f"initial RGB {i}/{len(exact)}", flush=True)
    return exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    out = args.output
    worlds, original = load_worlds()
    pairs = match_worlds(worlds, original)
    core = check_rgb(pairs, worlds, out)
    save_json(out / "worlds.json", worlds)
    save_json(out / "pairs.json", pairs)
    index = np.asarray([row["world_indices"] for row in core], dtype=np.int32)
    physics = np.asarray([row["added_actor"]["planner"] == "ConstantPlanner" for row in core])
    save_arrays(
        out / "first_actions.npz", pair_id=np.asarray([p["pair_id"] for p in core]), world_index=index,
        head=original["heads"], seed=original["seeds"], scenario=original["scenario"][index],
        native=original["native"][index], submitted=original["trajectory"][index],
        text=original["reasoning"][index], assistant_text=original["assistant_text"][index],
        ego=original["ego"][index], noise_sha256=original["expert_noise_sha256"][index],
        rgb_visible=np.asarray([p["rgb_visible"] for p in core]), constant_actor=physics,
    )
    summary = {
        "selection": "Frozen scenario YAML, initial ego/navigation/camera metadata, first RGB; no scores",
        "candidate_bank_sha256": sha(FIRST), "population_sha256": sha(POPULATION),
        "worlds": len(worlds), "same_reconstruction_pairs": len(pairs),
        "by_pair_status": dict(Counter(f"{p['classification']}/{p['config_exact']}" for p in pairs)),
        "empty_vs_single_exact": len(core), "exact_core_reconstructions": len({p["reconstruction"] for p in core}),
        "constant_actor": int(physics.sum()), "visible_pairs": sum(p["rgb_visible"] for p in core),
        "visible_constant_pairs": sum(p["rgb_visible"] and p["added_actor"]["planner"] == "ConstantPlanner"
                                      for p in core),
        "pixel_exact_pairs": sum(p["rgb_exact_all_views"] for p in core),
        "cross_world_same_noise": sum(all(map(all, p["action_noise_equal"])) for p in core),
        "repeat_world_rgb_audits": len([w for w in worlds if "repeat_rgb_cross_seed" in w]),
        "visible_threshold": {"abs_rgb_gt": VISIBILITY_DELTA, "min_pixels": VISIBILITY_PIXELS,
                              "min_connected_component": VISIBILITY_COMPONENT},
        "files": {name: sha(out / name) for name in ("worlds.json", "pairs.json", "first_actions.npz")},
    }
    save_json(out / "acceptance.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
