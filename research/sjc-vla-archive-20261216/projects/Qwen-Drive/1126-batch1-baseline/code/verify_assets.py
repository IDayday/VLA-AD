"""Verify HUGSIM reconstruction identity and comparator binding metadata."""

from collections import Counter
from pathlib import Path

import yaml

from batch_contract import ALPAMAYO, BASELINE, RESOURCES, TASK, read, sha256, write


def main():
    hug_root = Path("/mnt/data/hugsim")
    population = read(RESOURCES / "hugsim.json")
    verified = set()
    for row in population:
        scene = Path(row["source"]["path"])
        data = yaml.safe_load(scene.read_text())
        model = hug_root / "scenes" / row["dataset"] / data["scene_name"]
        if sha256(scene) != row["source"]["sha256"] or not str(model).endswith(row["reconstruction"]):
            raise ValueError(f"HUGSIM case identity changed: {scene}")
        if model not in verified:
            expected = [model / name for name in ("cfg.yaml", "meta_data.json", "scene.pth")]
            if any(not p.is_file() for p in expected):
                raise FileNotFoundError(f"Incomplete HUGSIM reconstruction: {model}")
            verified.add(model)
    nav = read(RESOURCES / "nav-scoring.json")
    log_sets = {split: {row["log_name"] for row in nav[split]} for split in ("TRAIN", "TUNE", "TEST")}
    if log_sets["TRAIN"] & log_sets["TUNE"] or log_sets["TEST"] & (log_sets["TRAIN"] | log_sets["TUNE"]):
        raise ValueError("NAVSIM split leakage across logs")
    route = ALPAMAYO / "public/alpasim/data/nav/v5_anonymized/route_indices.json"
    controller = BASELINE / "config/1.5/controller-config.yaml"
    binding = read(RESOURCES / "asset-binding.json")
    if binding["source_sha256"][str(controller)] != sha256(controller):
        raise ValueError("AlpaSim controller changed after staging")
    write(TASK / "work/closed-input-audit.json", {
        "hugsim_scenarios": len(population), "reconstructions": len(verified),
        "hugsim_scenarios_by_dataset": dict(Counter(row["dataset"] for row in population)),
        "alpasim_v5_scenes": len(read(route)), "alpasim_route_sha256": sha256(route),
        "navsim_log_counts": {split: len(logs) for split, logs in log_sets.items()},
        "alpasim_controller_sha256": sha256(controller)})
    print(len(population), len(verified), len(read(route)))


if __name__ == "__main__":
    main()
