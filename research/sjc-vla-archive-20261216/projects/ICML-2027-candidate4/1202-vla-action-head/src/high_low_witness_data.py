"""Frozen TRAIN64 identity and output locations for the small ranking witnesses."""
import gzip
import json
from pathlib import Path

import numpy as np

from adaptive_metric_data import MENU, OLD, PROTOCOLS, TASK, box, load_design
from features_pack import sha


CONTRACT = TASK / "research/high-low-witness-contract.md"
CONTRACT_SHA256 = "d989bb38ac07289ed05f56f219e705549387d4aa6462acd87ae2da67138c05e2"
FULL = TASK / "runtime/high-low-witness-full"
SMOKE = TASK / "runtime/high-low-witness-smoke"
TOL = 1e-5
GUARD = 1e-8
GAP = .15
BAND = .05
DEGENERATE = 1e-9
SOURCE_NAMES = ("high_low_witness.py", "high_low_witness_data.py", "high_low_witness_verify.py",
                "adaptive_metric_data.py", "preference_feasibility.py")
CATEGORIES = ("single_edge", "two_same_low", "three_or_more_same_low", "multiple_lows",
              "global_feasible_at_tolerance", "unresolved")
YES = "infeasible"
NO = "feasible_at_tolerance"
UNKNOWN = "unresolved"


def read(path):
    return json.loads(Path(path).read_bytes())


def put(path, obj):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(f".{path.name}.part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def proof_rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def load_group(group=0, groups=1, smoke=False):
    if sha(CONTRACT) != CONTRACT_SHA256:
        raise ValueError("The registered high/low witness contract changed")
    jobs, source = load_design(limit_pairs=2 if smoke else None)
    old = {}
    with (OLD / "per-scene.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["size"] == 64 and row["method"] in ("v1_top", "v2_top"):
                key = row["row"], row["method"][:2]
                if key in old:
                    raise ValueError("Duplicate frozen top record")
                old[key] = row
    if len(old) != 4096:
        raise ValueError("Frozen top records do not cover the original TRAIN64 design")
    with np.load(MENU / "BANK.npz", allow_pickle=False) as data:
        bank = data["poses"].copy()
    pairs = sorted({j["pair_id"] for j in jobs})
    selected = set(pairs[group::groups])
    for job in jobs:
        historical = {v: old[job["row"], v] for v in PROTOCOLS}
        if any((r["token"], r["session"], r["pair_id"]) !=
               (job["token"], job["session"], job["pair_id"]) for r in historical.values()):
            raise ValueError("A historical top LP has an incorrect row identity")
        if len(np.unique(job["ids"])) != 64 or not np.isfinite(job["points"]).all():
            raise ValueError("Unexpected physical-menu identity")
        job["historical"] = historical
        job["poses"] = bank[job["ids"]]
    jobs = [j for j in jobs if j["pair_id"] in selected]
    if len(jobs) != 2 * len(selected):
        raise ValueError("Sharding separated a registered TRAIN pair")
    provenance = {"contract_sha256": CONTRACT_SHA256, "design": source,
                  "source_sha256": {f"src/{name}": sha(TASK / "src" / name) for name in SOURCE_NAMES},
                  "rows": [j["row"] for j in jobs], "pair_ids": sorted(selected),
                  "groups": groups, "group": group, "mode": "smoke" if smoke else "full",
                  "split": "TRAIN", "numerics": {"tol": TOL, "guard": GUARD, "gap": GAP, "top_band": BAND,
                                                   "degenerate_norm": DEGENERATE, "margin": 0.}}
    return jobs, provenance


def group_root(group=0, groups=1, smoke=False):
    return SMOKE if smoke else FULL / f"groups-{groups:02d}" / f"group-{group:02d}"


def action_detail(job, index):
    return {"menu_position": int(index), "original_slot": int(job["order"][index]), "bank_id": int(job["ids"][index]),
            "pose_ego_8x3": job["poses"][index].tolist(), "phi": job["points"][index].tolist(),
            "native_return": {v: float(q[index]) for v, q in job["scores"].items()}}
