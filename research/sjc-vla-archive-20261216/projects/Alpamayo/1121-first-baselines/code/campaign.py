"""Pinned campaign inputs and offline staging for one 16-device batch."""

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import yaml


TASK = Path(__file__).resolve().parents[1]
PROJECT = TASK.parent
PUBLIC = PROJECT / "public"
DATA = PUBLIC / "alpasim/data"
USDZ = Path(os.environ.get("ALPASIM_SCENE_DIR", PUBLIC / "datasets/NuRec-26.01/all-usdzs"))
MODELS = ("1.5", "edge", "recog-il", "recog-rl")
SEEDS = (20261121, 20261122, 20261123)


def use_common_torch():
    sys.path.insert(0, str(PROJECT / "config/nurec-ppu"))
    from native_services import ensure_cpu_libraries

    ensure_cpu_libraries()


def manifest(name):
    with (PUBLIC / f"manifests/nurec-26.01-{name}.csv").open(newline="") as file:
        return {row["clip_id"]: row for row in csv.DictReader(file)}


def inventories():
    full = manifest("public913")
    filtered = manifest("eval875")
    if len(full) != 913 or len(filtered) != 875 or any(full.get(key) != row for key, row in filtered.items()):
        raise ValueError("Pinned public suites no longer agree")
    return full, filtered


def asset_path(row):
    return USDZ / f"{row['uuid']}.usdz"


def ready(row):
    try:
        return asset_path(row).stat().st_size == int(row["bytes"])
    except FileNotFoundError:
        return False


def write_json(path, value):
    part = path.with_suffix(path.suffix + ".tmp")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    part.replace(path)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def stage(output, model, cases, ranks, navigation, smoke_steps=None, *, edge_empty_geometry_nav=False):
    from alpasim_wizard.ego_hoods import generate_ego_hood_banks

    if output.exists():
        raise FileExistsError(output)
    if not output.is_relative_to(TASK / "work"):
        raise ValueError("Batch plans belong under the task work directory")
    if edge_empty_geometry_nav and (model, navigation) != ("edge", "geometry"):
        raise ValueError("Empty geometry navigation fallback is restricted to Edge geometry")
    full, filtered = inventories()
    keys = list(dict.fromkeys((case["clip_id"], case["seed"]) for case in cases))
    if not keys or len(keys) != len(cases) or ranks < 1:
        raise ValueError("Require unique cases and at least one assigned card")
    for clip, seed in keys:
        if seed not in SEEDS or clip not in full or (navigation == "recorded" and clip not in filtered):
            raise ValueError(f"Incompatible clip or seed for {navigation}: {(clip, seed)}")
        if not ready(full[clip]):
            raise FileNotFoundError(f"Asset is not staged: {clip}")

    output.parent.mkdir(parents=True, exist_ok=True)
    overrides_out = output.with_suffix(".hoods.yaml")
    hoods = DATA / "ego-textures/public_carline_transformed/banks"
    scene_rows = {clip: full[clip] for clip, _ in keys}
    overrides = generate_ego_hood_banks(
        [str(DATA / "ego-hood-transforms/public_carline.yaml")],
        str(DATA / "scenes/ego_textures/public_carline.yaml"), str(hoods),
        {clip: str(asset_path(row)) for clip, row in scene_rows.items()}, str(overrides_out),
    )
    if set(overrides) != set(scene_rows):
        raise RuntimeError("The official carline mapping did not cover every staged scene")

    template = TASK / "config" / (model if model in ("1.5", "edge") else "1.5")
    plan = {
        "model": model, "ranks": ranks, "navigation": navigation,
        "configs": {p.name: digest(p) for p in sorted(template.glob("*.yaml"))},
        "scenes": scene_rows, "hoods": overrides, "cases": cases,
    }
    if smoke_steps is not None:
        plan["smoke_steps"] = smoke_steps
    if edge_empty_geometry_nav:
        plan["edge_empty_geometry_nav"] = True
    write_json(output, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--navigation", choices=("recorded", "geometry"), default="recorded")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cases", type=Path, help="JSON list of clip_id and seed pairs")
    source.add_argument("--clips", nargs="+", help="Stage all specified clips for each --seed")
    source.add_argument("--first-ready", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--smoke-steps", type=int, choices=range(30, 199), metavar="30..198")
    parser.add_argument("--edge-empty-geometry-nav", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.cases:
        cases = json.loads(args.cases.read_text())
    else:
        full, filtered = inventories()
        candidates = filtered if args.navigation == "recorded" else full
        clips = args.clips if args.clips else [clip for clip, row in candidates.items() if ready(row)][:args.first_ready]
        cases = [{"clip_id": clip, "seed": seed} for clip in clips for seed in (args.seed or SEEDS)]
    stage(args.output.resolve(), args.model, cases, args.ranks, args.navigation, args.smoke_steps,
          edge_empty_geometry_nav=args.edge_empty_geometry_nav)


if __name__ == "__main__":
    main()
