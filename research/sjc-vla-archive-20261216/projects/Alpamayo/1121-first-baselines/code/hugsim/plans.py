"""Validate the historically frozen population and create paired HUGSIM plans."""

import argparse
from collections import Counter
from pathlib import Path

from common import CONTROLLERS, DATA, MODELS, PRIOR, SEEDS, WORK, digest, read, write


def population():
    reference = PRIOR / "resources/PREPARED_POPULATION.json"
    protocol = read(PRIOR / "resources/PROTOCOL.json")
    if digest(reference) != protocol["population"]["sha256"] or list(CONTROLLERS) != protocol["controller_modes"]:
        raise ValueError("Historical HUGSIM protocol or population drift")
    rows = read(reference)["scenarios"]
    names, files, reconstructions = set(), set(), set()
    for row in rows:
        path = Path(row["source"]["path"])
        if (not path.resolve().is_relative_to(DATA / "scenarios/compatible")
                or digest(path) != row["source"]["sha256"] or row["scenario_id"] in names
                or f"{path.parent.name}/{path.stem}" != row["scenario_id"]):
            raise ValueError(f"Invalid frozen HUGSIM scenario: {row}")
        files.add(path)
        names.add(row["scenario_id"])
        reconstructions.add(row["reconstruction"])
    if len(rows) != 436 or len(reconstructions) != 81 or files != set((DATA / "scenarios/compatible").glob("*/*.yaml")):
        raise ValueError("HUGSIM must cover the complete historical population")
    target = WORK / "population.json"
    if target.is_file() and read(target) != rows:
        raise ValueError("The task-local population changed")
    if not target.is_file():
        write(target, rows)
    return rows


def case(model, controller, row, repetition):
    return {"model": model, "controller": controller, "scenario_id": row["scenario_id"],
            "seed": repetition, "scenario": row["source"]["path"], "yaml_sha256": row["source"]["sha256"],
            "dataset": row["dataset"], "reconstruction": row["reconstruction"], "mode": row["mode"],
            "load_HD_map": row["load_HD_map"]}


def key(row):
    return row["model"], row["controller"], row["scenario_id"], row["seed"]


def matrix(rows, models=MODELS):
    return [case(model, controller, row, repetition) for row in rows for repetition in SEEDS
            for controller in CONTROLLERS for model in models]


def make_plan(name, rows, ranks, phase, jobs=()):
    models = {row["model"] for row in rows}
    if len(models) != 1 or len({key(row) for row in rows}) != len(rows) or (len(rows) < ranks and phase != "repair"):
        raise ValueError("A shard needs unique cases, one fixed actor model, and work on every assigned rank")
    path = WORK / "plans" / f"{name}.json"
    plan = {"id": name, "ranks": ranks, "phase": phase, "model": models.pop(), "eligible_jobs": sorted(jobs),
            "cases": rows}
    if path.is_file():
        if read(path) != plan:
            raise ValueError(f"Attempt to alter frozen plan {path}")
    else:
        write(path, plan)
    return path


def smoke_plans(rows, revision, models):
    example = next(row for row in rows if row["scenario_id"] == "kitti360/scene-10320_10520-easy-00")
    for model in models:
        yield make_plan(f"dsw-{model}-v{revision}", [case(model, c, example, SEEDS[0]) for c in CONTROLLERS], 1, "dsw")


def gate_pairs(rows):
    # Each device runs a second scene after its first, exercising render state reset.
    selected = []
    for domain in sorted({row["dataset"] for row in rows}):
        candidates = sorted((row for row in rows if row["dataset"] == domain),
                            key=lambda r: (not r["load_HD_map"], r["mode"] != "easy_00", r["scenario_id"]))
        first = candidates[0]
        second = next(r for r in candidates if r["reconstruction"] != first["reconstruction"])
        selected.extend((first, second))
    pairs = [(row, SEEDS[(i + offset) % len(SEEDS)]) for offset in (0, 1) for i, row in enumerate(selected)]
    return pairs + pairs[4:] + pairs[:4]


def gate_plan(rows, model, jobs, revision):
    half = 16
    pairs = gate_pairs(rows)
    # Two controller sets, each with different scenarios across the same rank.
    cases = [case(model, CONTROLLERS[i // half], row, repetition) for i, (row, repetition) in enumerate(pairs)]
    return make_plan(f"alpa1121-hugsim-{model}-gate-v{revision}", cases, 16, "gate", jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("population", "dsw"))
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    rows = population()
    print(len(rows), dict(Counter(row["dataset"] for row in rows)))
    if args.phase == "dsw":
        for path in smoke_plans(rows, args.revision, (args.model,) if args.model else MODELS):
            print(path)
