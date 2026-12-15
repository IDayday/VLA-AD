"""Bind full project TRAIN cohorts and share the A targets across Edge backbones."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "edge_student"))
from data import PANEL, TASK, TRAIN, attach_fit, load, read, sha


OUT = TASK / "runtime/edge-full-controls"
SOURCE = OUT / "source-v1"
CONTRACT = TASK / "research/edge-full-controls.md"
BACKBONES = ("release", "sft-g2")
ROLES = {"fit": (72075, 85), "design": (6843, 22), "confirm": (6895, 23)}
FEATURE_ROOT = TASK / "runtime/edge_backbone"


def plan_root(bone):
    return FEATURE_ROOT / f"{bone}-formal-priority-plans" / "TRAIN"


def chunk_index(bone, tokens, original_indices):
    root = plan_root(bone)
    path = root / "plan.json"
    plan = read(path)
    if plan["split"] != "TRAIN" or plan["count"] != len(tokens) or plan["feature_shape"] != [132, 2048]:
        raise ValueError(f"Expected full causal TRAIN plan for {bone}")
    rows_by_token = dict(zip(tokens, range(len(tokens)), strict=True))
    coordinates = np.full((len(tokens), 2), -1, dtype=np.int32)
    for block_index, block in enumerate(plan["chunks"]):
        filename = root / f"{block['name']}.json"
        if sha(filename) != block["sha256"]:
            raise ValueError(f"Changed TRAIN chunk plan {filename}")
        rows = read(filename)
        if len(rows) != block["count"]:
            raise ValueError(f"Count changed for {filename}")
        for offset, row in enumerate(rows):
            corpus_row = rows_by_token[row["token"]]
            if coordinates[corpus_row, 0] != -1 or original_indices[corpus_row] != row["index"]:
                raise ValueError(f"Incorrect token/global-index identity in {filename}")
            coordinates[corpus_row] = (block_index, offset)
    if np.any(coordinates < 0):
        raise ValueError(f"Incomplete TRAIN feature index for {bone}")
    return coordinates, {"sha256": sha(path), "checkpoint": plan["checkpoint"]["variant"],
                         "chunks": plan["chunks"]}


def prepare_source():
    OUT.mkdir(parents=True, exist_ok=True)
    if SOURCE.exists():
        proof = read(SOURCE / "complete.json")
        if (proof["contract_sha256"] != sha(CONTRACT)
                or any(sha(SOURCE / key) != digest for key, digest in proof["files_sha256"].items())):
            raise ValueError("Existing full source binding changed")
        return proof
    panels = read(PANEL / "complete.json")
    sessions = load(TRAIN / "session.npy").astype(str)
    tokens = load(TRAIN / "token.npy").astype(str).tolist()
    indices = load(TRAIN / "index.npy")
    if len(set(tokens)) != 85813 or len(set(indices.tolist())) != 85813:
        raise ValueError("Need the unique complete project TRAIN identity arrays")
    roles = {name: np.flatnonzero(np.isin(sessions, panels["recordings"][name])) for name in ROLES}
    seen = set()
    for role, selection in roles.items():
        if (len(selection), len(set(sessions[selection]))) != ROLES[role] or seen.intersection(selection):
            raise ValueError(f"Unexpected full TRAIN role {role}")
        seen.update(selection.tolist())
    if len(seen) != 85813:
        raise ValueError("A, B and C do not partition project TRAIN")
    with TemporaryDirectory(dir=OUT, prefix=".source-") as scratch:
        stage = Path(scratch) / "bound"
        stage.mkdir()
        plan_evidence = {}
        for bone in BACKBONES:
            coordinates, evidence = chunk_index(bone, tokens, indices)
            np.save(stage / f"{bone}-rows.npy", coordinates, allow_pickle=False)
            plan_evidence[bone] = evidence
        for role, rows in roles.items():
            np.save(stage / f"{role}-rows.npy", rows, allow_pickle=False)
        np.save(stage / "token.npy", np.asarray(tokens, dtype="U16"), allow_pickle=False)
        np.save(stage / "index.npy", np.asarray(indices), allow_pickle=False)
        fit = roles["fit"]
        aux = np.asarray(load(TRAIN / "aux.npy")[fit], dtype=np.float32)
        np.save(stage / "fit-aux.npy", aux, allow_pickle=False)
        supervision = attach_fit(stage, [tokens[i] for i in fit], indices[fit], fit, aux)
        result = {"status": "FULL_TRAIN_IDENTITY_AND_A_TARGETS_BOUND",
                  "contract_sha256": sha(CONTRACT), "priority_roster_sha256": sha(PANEL / "complete.json"),
                  "supervision": supervision, "roles": {k: list(v) for k, v in ROLES.items()},
                  "plans": plan_evidence, "files_sha256": {p.name: sha(p) for p in sorted(stage.glob("*.npy"))}}
        (stage / "complete.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        stage.rename(SOURCE)
    return result


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    proof = prepare_source()
    print(json.dumps({key: proof[key] for key in ("status", "roles", "contract_sha256")}), flush=True)
