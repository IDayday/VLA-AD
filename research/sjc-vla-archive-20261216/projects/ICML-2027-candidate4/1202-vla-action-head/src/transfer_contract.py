"""Frozen scene, observation and renderer bindings for zero-transfer HUGSIM."""
from collections import Counter
from pathlib import Path
import json
import os
import shutil
import sys
import uuid

import yaml

from features_data import TASK, read_json
from features_online import MODEL_INFO
from features_pack import sha


WORKSPACE = TASK.parents[1]
DATA = Path("/mnt/data/hugsim")
PRIOR = WORKSPACE / "ReCogDrive/1104-hugsim_core_workflow_evaluation"
FROZEN = PRIOR / "frozen_code/r006"
PIN = "62c690d39fd90020e68a196bd8bcc1c4d4191f2e"
UPSTREAM = PRIOR / f"vendor/HUGSIM-{PIN}"
ALPA = WORKSPACE / "Alpamayo/1121-first-baselines"
ALPA_SIM_CODE = ALPA / "code/hugsim"
ALPA_RUNTIME = ALPA / "work/hugsim/runtime"
POPULATION = ALPA / "work/hugsim/population.json"
QWEN = WORKSPACE / "Qwen-Drive"
SECOND_POPULATION = QWEN / "1126-batch1-baseline/resources/hugsim.json"
SDK20 = QWEN / "1125-qwen_drive_integration/work"
CONTROLLERS = ("strict_upstream", "corrected_heading_v1")
SMOKE_SCENARIOS = ("kitti360/scene-10320_10520-easy-00", "nuscenes/scene-0013-hard-00")
STATE_KEYS = ("ego_box", "timestamp", "ego_velo", "accelerate", "ego_steer", "command")
MODEL_SEED = 20261008


def runtime_path(path):
    root = TASK / "runtime"
    path = Path(path).resolve()
    if not path.is_relative_to(root) or path == root or not path.relative_to(root).parts[0].startswith("transfer"):
        raise ValueError("Use a runtime/transfer* directory in this task")
    return path


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def cases():
    entries = read_json(POPULATION)
    if entries != read_json(SECOND_POPULATION) or len(entries) != 436:
        raise ValueError("Frozen 436-scenario populations differ")
    if len({row["scenario_id"] for row in entries}) != len(entries):
        raise ValueError("Duplicate scenario IDs")
    return sorted(entries, key=lambda row: row["scenario_id"])


def source_paths():
    return [
        POPULATION, SECOND_POPULATION, DATA / "DATA_PATHS.json", ALPA_RUNTIME / "manifest.json",
        FROZEN / "hg_loop.py", FROZEN / "hg_common.py", FROZEN / "hg_controller_diagnosis.py",
        FROZEN / "hg_observations.py", ALPA_SIM_CODE / "simulator.py", ALPA_SIM_CODE / "common.py",
        UPSTREAM / "sim/utils/sim_utils.py", UPSTREAM / "sim/utils/score_calculator.py",
        UPSTREAM / "sim/ilqr/lqr.py", UPSTREAM / "configs/sim/kinematic.yaml",
        *(UPSTREAM / "configs/sim").glob("*_camera.yaml"), *(DATA / "configs").glob("*_base.yaml"),
        TASK / "src/features_online.py", TASK / "src/features_native_il.py", MODEL_INFO,
        *(TASK / "src").glob("transfer_*.py"), *(TASK / "src").glob("transfer_*.sh"),
    ]


def file_ref(path):
    return {"path": str(path), "sha256": sha(path)}


def renderer_paths(cuda):
    lib = ALPA_RUNTIME / "syslibs/usr/lib/x86_64-linux-gnu"
    if cuda.startswith("13."):
        paths = {name: ALPA_RUNTIME / "native" / name
                 for name in ("gsplat", "simple_knn", "tinycudann", "tinycudann_bindings")}
    elif cuda.startswith("12."):
        paths = {name: SDK20 / root / "native" / name
                 for root, names in (("hugsim-sdk20", ("gsplat", "simple_knn")),
                                     ("alpasim-sdk20", ("tinycudann", "tinycudann_bindings")))
                 for name in names}
    else:
        raise ValueError(f"No local HUGSIM renderer binding for Torch CUDA {cuda}")
    for path in [*paths.values(), lib, ALPA_RUNTIME / "deps"]:
        if not path.is_dir():
            raise FileNotFoundError(path)
    return paths, lib


def audit_assets():
    entries = cases()
    by_dataset = Counter(row["dataset"] for row in entries)
    scene_roots = set()
    for row in entries:
        source = Path(row["source"]["path"])
        if not source.resolve().is_relative_to(DATA / "scenarios/compatible") or sha(source) != row["source"]["sha256"]:
            raise ValueError(f"Invalid compatible scene reference: {source}")
        if f"{source.parent.name}/{source.stem}" != row["scenario_id"]:
            raise ValueError(f"Scenario path does not match identity: {source}")
        serial = yaml.safe_load(source.read_text())
        if bool(serial["load_HD_map"]) != row["load_HD_map"]:
            raise ValueError(f"HD map flag changed: {source}")
        scene_roots.add(DATA / "scenes" / row["dataset"] / serial["scene_name"])
    if len(scene_roots) != 81:
        raise ValueError("Unexpected reconstruction count")
    for root in scene_roots:
        for name in ("cfg.yaml", "scene.pth", "ground_param.pkl", "meta_data.json"):
            asset = root / name
            if not asset.is_file() or asset.stat().st_size == 0:
                raise FileNotFoundError(asset)
    return {
        "source_data": str(DATA), "scenarios": len(entries), "reconstructions": len(scene_roots),
        "by_dataset": dict(sorted(by_dataset.items())), "map_required": sum(row["load_HD_map"] for row in entries),
        "bound_sources": [file_ref(path) for path in sorted(source_paths())],
        "fixed_smoke_scenarios": list(SMOKE_SCENARIOS),
    }


def simulator_environment(root, rank, needs_map):
    """Reuse the pinned simulator and current image-specific renderer wheel overlay."""
    import fcntl
    import torch

    paths, lib = renderer_paths(torch.version.cuda or "")
    sys.path[:0] = [str(ALPA_SIM_CODE), str(FROZEN)]
    import simulator

    private = root / f"worker-{rank:03d}"
    overlay = private / "overlay"
    native = overlay / "native"
    native.mkdir(exist_ok=True, parents=True)
    for link, source in [(native / name, source) for name, source in paths.items()] + [(overlay / "deps", ALPA_RUNTIME / "deps")]:
        if not link.exists():
            link.symlink_to(source, target_is_directory=True)
        if link.resolve() != source.resolve():
            raise ValueError(f"Renderer dependency binding changed: {link}")
    maps = root / "map-cache" if needs_map else private / "map-cache-unused"
    if needs_map:
        with (root / ".map-cache.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not maps.exists():
                temporary = root / f".maps-{uuid.uuid4().hex}"
                try:
                    shutil.copytree(DATA / "nusc_map_cache", temporary)
                    temporary.rename(maps)
                finally:
                    if temporary.exists():
                        shutil.rmtree(temporary)
    else:
        maps.mkdir(exist_ok=True)
    if not (overlay / "map_cache").exists():
        (overlay / "map_cache").symlink_to(maps, target_is_directory=True)
    (overlay / "no_raw_nuscenes").mkdir(exist_ok=True)
    simulator.RUNTIME = overlay
    simulator.simulator_environment(private / "scratch")
    return {"python": sys.version.split()[0], "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "renderer": {name: str(path.resolve()) for name, path in paths.items()},
            "libGL": str(lib), "hugsim_commit": PIN}
