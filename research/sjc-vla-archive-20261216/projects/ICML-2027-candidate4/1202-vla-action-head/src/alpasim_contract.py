"""The local paired AlpaSim eval875 binding and read-only cost evidence."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
from uuid import uuid4


TASK = Path(__file__).resolve().parents[1]
WORKSPACE = TASK.parents[1]
ALPA = WORKSPACE / "Alpamayo"
BASE = ALPA / "1121-first-baselines"
DRIVER = BASE / "recogdrive"
RECOG = BASE / "work/recogdrive"
QWEN = WORKSPACE / "Qwen-Drive/1126-batch1-baseline"
QWEN_INTEGRATION = QWEN.parent / "1125-qwen_drive_integration"
COMMON_PYTHON = ALPA / "public/envs/alpasim-common/bin/python"
DRIVER_PYTHON = RECOG / "env/bin/python"
ALPA_MANIFEST = ALPA / "public/manifests/nurec-26.01-eval875.csv"
OTHER_MANIFEST = QWEN / "resources/alpasim.json"
VERSIONS = ALPA / "public/manifests/versions.json"
DATA = ALPA / "public/alpasim/data"
USDZ = ALPA / "public/datasets/NuRec-26.01/all-usdzs"
TEMPLATE = BASE / "config/1.5"
IL_CHECKPOINT = RECOG / "models/IL.ckpt"
VLM = RECOG / "models/ReCogDrive-VLM-2B"
CAMERA = "camera_front_wide_120fov"
SEED = 20261122
REVISION = "ebbb8d5b433bcf072451a55e3d8b86c5ed7a9396"
SCENES = 875
STEPS = 199
WARMUP_US = 2_200_000
INTERVAL_US = 500_000
SIM_RPC_VERSIONS = ("0.3.0", "26.10.0", "0.2.0")
DRIVER_RPC_VERSIONS = {"native": "recogdrive-driver-0.151.0", "direct": "c4-direct-driver-0.151.0"}
DRIVER_SOURCES = (DRIVER / "recog_model.py", DRIVER / "alpasim_driver/main.py", DRIVER / "alpasim_driver/models/base.py")
PROFILES = {"sdk20": QWEN_INTEGRATION / "work/alpasim-sdk20", "sdk22": ALPA / "work/cache/gsplat-sdk22"}
GSPLAT = {"sdk20": PROFILES["sdk20"] / "gsplat-install/gsplat/lib/libgsplat_core.so",
          "sdk22": PROFILES["sdk22"] / "install/gsplat/lib/libgsplat_core.so"}


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write(path, result):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def task_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(TASK):
        raise ValueError(f"Expected a task-local AlpaSim output: {path}")
    relative = path.relative_to(TASK).parts
    if len(relative) < 2 or relative[0] not in {"records", "runtime"} or not relative[1].startswith("alpasim"):
        raise ValueError(f"Use this task's runtime/alpasim* or records/alpasim*: {path}")
    return path


def population(*, check_assets=False):
    with ALPA_MANIFEST.open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    ours = {row["clip_id"]: row for row in entries}
    second = read(OTHER_MANIFEST)
    theirs = {row["clip_id"]: row for row in second}
    if not (len(entries) == len(ours) == len(second) == len(theirs) == SCENES and ours == theirs):
        raise ValueError("Alpamayo and Qwen-Drive eval875 manifests differ")
    if {r["revision"] for r in ours.values()} != {REVISION} or len({r["uuid"] for r in ours.values()}) != SCENES:
        raise ValueError("Expected one release revision and 875 unique USDZ assets")
    if check_assets:
        for row in entries:
            asset = USDZ / f"{row['uuid']}.usdz"
            if asset.stat().st_size != int(row["bytes"]):
                raise ValueError(f"USDZ asset bytes disagree with manifest: {asset}")
    return ours


def pinned_sources(policy_module="policy"):
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", policy_module) is None:
        raise ValueError("--policy-module must name a Python file in this task's src directory")
    files = [ALPA_MANIFEST, OTHER_MANIFEST, VERSIONS, *DRIVER_SOURCES,
             BASE / "code/run_batch.py", BASE / "code/campaign.py", BASE / "code/aggregate_campaign.py",
             ALPA / "bin/report-metrics",
             ALPA / "config/nurec-ppu/native_services.py", ALPA / "config/nurec-ppu/alpasim_rpc.py",
             ALPA / "config/nurec-ppu/slang_ppu.py", DRIVER / "model-sha256.txt",
             QWEN_INTEGRATION / "bin/nurec-ppu", QWEN_INTEGRATION / "code/runtime.sh",
             WORKSPACE / "ReCogDrive/1115-cold_start_posttraining_comparison_batch22/manifests/ORIGINAL_MODELS_V1.json",
             *(TASK / "src" / name for name in ("features_data.py", "features_online.py", "raw_vlm.py", "action_head.py",
                                                  "direct_actor.py", f"{policy_module}.py")),
             *(TEMPLATE / name for name in ("generated-user-config-0.yaml", "generated-network-config.yaml",
                                            "controller-config.yaml", "driver-config.yaml", "eval-config.yaml"))]
    files += [TASK / "src" / filename for filename in ("alpasim_adapter.py", "alpasim_audit.py", "alpasim_contract.py",
                                                      "alpasim_run.py", "alpasim_run.sh", "alpasim_launch_driver.sh")]
    return {str(path): digest(path) for path in files}


def choose_cases(corpus, *, seed=SEED, shard=0, shards=1, limit=None):
    if seed not in (20261121, 20261122, 20261123) or not 0 <= shard < shards <= len(corpus):
        raise ValueError("Use a frozen campaign seed and valid shard coordinates")
    clips = sorted(corpus)[shard::shards]
    if limit is not None:
        if not 1 <= limit <= len(clips):
            raise ValueError("Smoke limit outside the frozen shard")
        clips = clips[:limit]
    return [{"clip_id": clip, "seed": seed} for clip in clips]


def percentile(values, fraction):
    values = sorted(values)
    position = fraction * (len(values) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def historical_cost(corpus):
    """Read the accepted original public-IL campaign timing receipts, without metric values."""
    paths = []
    times = {}
    versions = Counter()
    asl_bytes = 0
    existing_asls = 0
    for path in sorted((BASE / "work/formal").glob("*recog-il*/output/rank-*/receipts/*.json")):
        if not path.name.endswith(f"--{SEED}.json"):
            continue
        result = read(path)
        if (result["model"], result["seed"], result["navigation"], result["success"]) != ("recog-il", SEED, "recorded", True):
            continue
        clip = result["clip_id"]
        if clip not in corpus:
            continue
        if clip in times:
            raise ValueError(f"Duplicate original public-IL timing receipt for {clip}")
        seconds = float(result["seconds"])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid measurement in {path}")
        times[clip] = seconds
        paths.append(str(path))
        versions[(result["runtime"], result["renderer"], result["physics"], result["driver"])] += 1
        asl = Path(result["rollout_directory"]) / "rollout.asl"
        if asl.is_file():
            asl_bytes += asl.stat().st_size
            existing_asls += 1
    if set(times) != corpus.keys() or set(versions) != {(*SIM_RPC_VERSIONS, DRIVER_RPC_VERSIONS["native"])}:
        raise ValueError("Original public-IL timing receipts must cover the entire pinned eval875")
    scene_mean = statistics.mean(times.values())
    estimate = {"single_arm_device_hours": scene_mean * SCENES / 3600,
                "timings_historical_not_this_policy": True}
    for devices in (1, 16, 32):
        estimate[f"paired_wall_hours_{devices}_devices"] = {
            str(ratio): estimate["single_arm_device_hours"] * (1 + ratio) / devices
            for ratio in (0.75, 1.0, 1.25)
        }
    return {"sampled_unique_successful_main_seed_rollouts": len(times), "seconds_mean": scene_mean,
            "seconds_p50": percentile(times.values(), .5), "seconds_p90": percentile(times.values(), .9),
            "seconds_max": max(times.values()), "source_receipts": paths,
            "historical_asl_files": existing_asls, "historical_asl_bytes": asl_bytes,
            "source_rpc_versions": [{"versions": key, "scenes": value} for key, value in versions.items()],
            "estimate": estimate}


def audit(output):
    corpus = population(check_assets=True)
    versions = read(VERSIONS)
    if (versions["scenes"], versions["dataset_revision"], versions["scene_list_sha256"]) != (SCENES, REVISION, digest(ALPA_MANIFEST)):
        raise ValueError("Alpamayo frozen version receipt does not bind the same eval875 manifest")
    assets = {"usd_files": len(corpus), "total_bytes": sum(int(row["bytes"]) for row in corpus.values()),
              "event_start_field_counts": dict(Counter("AUTO" if row["event_t0_us"] == "AUTO" else "explicit" for row in corpus.values()))}
    if assets["total_bytes"] != versions["scene_bytes"]:
        raise ValueError("Frozen suite byte total differs from the individually checked assets")
    payload = {"status": "cpu_asset_preflight", "dataset_revision": REVISION, "main_seed": SEED, "population": assets,
               "steps_before_scene_window_clipping": STEPS, "warmup_us": WARMUP_US, "camera": CAMERA,
               "source_sha256": pinned_sources(), "versions": versions,
               "renderer_profile_roots": {key: str(path.resolve(strict=True)) for key, path in PROFILES.items()},
               "historical_cost": historical_cost(corpus)}
    write(task_path(output), payload)
    print(json.dumps({k: v for k, v in payload.items() if k not in {"source_sha256", "historical_cost"}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    audit(parser.parse_args().output)
