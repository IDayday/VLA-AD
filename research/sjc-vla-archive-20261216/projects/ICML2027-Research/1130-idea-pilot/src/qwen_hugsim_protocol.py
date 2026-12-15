"""Freeze four HUGSIM reconstructions and their predeclared fork schedules."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from qwen_cohort import BATCH1, PILOT, digest, read, write_local


DATA = Path("/mnt/data/hugsim")
POPULATION = BATCH1 / "resources/hugsim.json"
MANIFEST = PILOT / "inputs/qwen-hugsim-forks.json"
SALT = "icml27-hugsim-fork-smoke-v1"
PREFIX = 8
WINDOW = 4
CONTINUATIONS = (20261201, 20261202)
DATASETS = ("kitti360", "nuscenes", "pandaset", "waymo")


def hashed(kind, *parts):
    return sha256(":".join((SALT, kind, *map(str, parts))).encode()).digest()


def u32(kind, *parts):
    return int.from_bytes(hashed(kind, *parts)[:4], "big")


def schedule(case, arm, step):
    if arm["kind"] == "native":
        return "native", "il", case["seed"] + step
    if step < PREFIX:
        return "prefix", "il", case["seed"] + step
    if step < PREFIX + WINDOW:
        return "window", arm["window_head"], case["seed"] + step
    return "continuation", "il", u32("continuation", case["scenario_id"], arm["continuation_seed"], step)


def freeze():
    selected = []
    population = read(POPULATION)
    by_dataset = defaultdict(lambda: defaultdict(list))
    for row in population:
        by_dataset[row["dataset"]][row["reconstruction"]].append(row)
    for dataset in DATASETS:
        reconstructions = by_dataset[dataset]
        reconstruction = min(reconstructions, key=lambda name: hashed("reconstruction", dataset, name))
        raw = min(reconstructions[reconstruction], key=lambda row: hashed("scenario", row["scenario_id"]))
        source = Path(raw["source"]["path"])
        if not source.resolve().is_relative_to(DATA / "scenarios/compatible") or digest(source) != raw["source"]["sha256"]:
            raise ValueError(f"Expected canonical compatible HUGSIM YAML at {source}")
        scenario = raw["scenario_id"]
        case = {"model": "qwen-fork", "controller": "corrected_heading_v1",
                "scenario": str(source), "scenario_id": scenario, "yaml_sha256": raw["source"]["sha256"],
                "seed": u32("session", scenario) % (2**32 - 400),
                **{key: raw[key] for key in ("dataset", "reconstruction", "mode", "load_HD_map")}}
        selected.append(case)
    arms = [{"kind": "fork", "arm_id": f"{head}-{tail}", "window_head": head, "continuation_seed": tail}
            for tail in CONTINUATIONS for head in ("il", "rl")]
    for case in selected:
        prefix = {case["seed"] + step for step in range(PREFIX + WINDOW)}
        tails = [schedule(case, arm, step)[2] for arm in arms[::2] for step in range(PREFIX + WINDOW, 400)]
        if set(tails) & prefix or len(set(tails)) != len(tails):
            raise ValueError(f"Seed collision in {case['scenario_id']}")
    value = {"salt": SALT, "selection": "SHA-256 reconstruction then YAML ID, one per dataset; no score input",
             "source_population": str(POPULATION), "source_sha256": digest(POPULATION),
             "controller": "corrected_heading_v1", "clock_s": 0.25, "prefix_steps": PREFIX,
             "window_steps": WINDOW, "episodes_expected": 4 * len(arms), "official_max_steps": 400,
             "cases": selected, "arms": arms}
    if MANIFEST.exists():
        if read(MANIFEST) != value:
            raise ValueError("Preserve the frozen HUGSIM manifest")
    else:
        write_local(MANIFEST, value)
    for case in selected:
        print(case["scenario_id"], case["reconstruction"], f"map={case['load_HD_map']}")


if __name__ == "__main__":
    freeze()
