"""Index action-anchor caches and verify their seed, timestamps and coverage."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import struct
import sys

from anchor_batch import WORK, inspect_cache, verify
from campaign import PROJECT, SEEDS, digest, inventories, write_json


def read_fields(path, names):
    with path.open("rb") as file:
        size, = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
        fields = {}
        for name in names:
            start, end = header[name]["data_offsets"]
            file.seek(8 + size + start)
            data = file.read(end - start)
            if len(data) != end - start:
                raise ValueError(f"Incomplete field {name}: {path}")
            fields[name] = data
    return header["__metadata__"], fields


def dsw(model):
    plan = json.loads((WORK / f"dsw-{model}.json").read_text())
    folder = WORK / "dsw-v2" / model
    receipt = verify(plan, folder)
    anchors = 0
    for case in plan["cases"]:
        filename = case["rollout_uuid"] + ".safetensors"
        meta, fields = read_fields(folder / filename, ("hidden", "anchor_valid", "candidate_matches_asl"))
        _, first = read_fields(WORK / "dsw" / model / filename, ("hidden",))
        if (meta["hf_verified"] != "True" or fields["hidden"] != first["hidden"]
                or not all(fields["anchor_valid"]) or not all(fields["candidate_matches_asl"])):
            raise ValueError(f"DSW reference check failed: {filename}")
        anchors += len(fields["anchor_valid"])
    write_json(folder / "acceptance.json", dict(receipt, status="accepted", anchors=anchors,
                                               verified_against_hf_hidden_states=True,
                                               byte_identical_candidate_trajectories=anchors))


def final():
    full, filtered = inventories()
    required = {(model, clip, seed) for model in ("edge", "1.5") for clip in full for seed in SEEDS}
    source = {}
    for model in ("edge", "1.5"):
        for case in json.loads((WORK / f"source-{model}.json").read_text())["cases"]:
            key = case["model"], case["clip_id"], case["seed"]
            if key in source:
                raise ValueError(f"Duplicate source rollout: {key}")
            source[key] = case
    if source.keys() != required:
        raise ValueError("The original rollout inventory is incomplete")

    pool = PROJECT.parent / "compute-pool"
    sys.path.insert(0, str(pool))
    from poollib.common import read

    queue = pool / "pools/main"
    index, totals = {}, defaultdict(Counter)
    batches = []
    for accepted in sorted((WORK / "batches").glob("*/acceptance.json")):
        folder = accepted.parent
        p = WORK / "plans" / f"{folder.name}.json"
        plan = json.loads(p.read_text())
        acceptance = json.loads(accepted.read_text())
        execution = json.loads((folder / "execution.json").read_text())
        result = read(queue / "results" / p.name)
        if (acceptance["status"] != "accepted" or acceptance["step_limit"] != 0
                or acceptance["ranks"] != 16 or acceptance["rollouts"] != len(plan["cases"])
                or acceptance["model"] != plan["model"] or execution["plan_sha256"] != digest(p)
                or acceptance["task"] != execution["task"] or acceptance["node"] != execution["node"]
                or result["status"] != "COMPLETE" or result["task"] != execution["task"]
                or result["node"] != execution["node"] or result["returncode"] != 0):
            raise ValueError(f"Missing full-horizon compute acceptance: {folder}")
        batches.append(execution["task"])
        for r in plan["cases"]:
            key = r["model"], r["clip_id"], r["seed"]
            if source.get(key) != r or key in index:
                raise ValueError(f"Unexpected or duplicate cached rollout: {key}")
            path = folder / (r["rollout_uuid"] + ".safetensors")
            n = inspect_cache(path, r, 0)
            meta, fields = read_fields(path, ("inference_seed", "timestamp_us", "anchor_valid",
                                               "anchor_column", "candidate_matches_asl", "original_selected", "replay_selected"))
            if meta["asl"] != r["rollout_directory"] + "/rollout.asl":
                raise ValueError(f"Wrong source ASL: {path}")
            seeds = struct.unpack(f"<{n}q", fields["inference_seed"])
            times = struct.unpack(f"<{n}q", fields["timestamp_us"])
            if list(seeds) != list(range(key[2], key[2] + n)) or any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError(f"Wrong seed or time sequence: {path}")
            valid = sum(fields["anchor_valid"])
            if valid != int(meta["valid_anchors"]):
                raise ValueError(f"Wrong anchor mask: {path}")
            old = struct.unpack(f"<{n}q", fields["original_selected"])
            new = struct.unpack(f"<{n}q", fields["replay_selected"])
            k = 6 if key[0] == "edge" else 1
            if any(not 0 <= i < k for i in (*old, *new)):
                raise ValueError(f"Invalid candidate selection: {path}")
            mask = fields["anchor_valid"]
            positions = struct.unpack(f"<{n*k}q", fields["anchor_column"])
            if len(mask) != n*k or any(col < -1 or (flag and col < 0) for flag, col in zip(mask, positions)):
                raise ValueError(f"Invalid anchor positions: {path}")
            identical = fields["candidate_matches_asl"]
            if len(identical) != n*k or any(x > 1 for x in mask + identical):
                raise ValueError(f"Invalid candidate masks: {path}")
            counts = dict(rollouts=1, steps=n, valid_anchors=valid, candidate_slots=n*k,
                          missing_token=sum(col == -1 for col in positions),
                          unprocessed_token=sum(col >= 0 and not flag for col, flag in zip(positions, mask)),
                          identical_candidates=sum(identical),
                          same_selection=sum(a == b for a, b in zip(old, new)),
                          same_selected_candidate_and_trajectory=sum(
                              a == b and identical[step*k+a] for step, (a, b) in enumerate(zip(old, new))),
                          file_bytes=path.stat().st_size)
            index[key] = dict(model=key[0], clip_id=key[1], seed=key[2], rollout_uuid=r["rollout_uuid"],
                              file=str(path.relative_to(WORK)), **counts)
            group = "eval875" if key[1] in filtered else "excluded38"
            totals[f"{key[0]}/{key[2]}/{group}"].update(counts)
            totals[key[0]].update(counts)
    if index.keys() != required:
        raise ValueError(f"Coverage is {len(index)}/{len(required)}")
    write_json(WORK / "cache-index.json", [index[k] for k in sorted(index)])
    write_json(WORK / "summary.json", {"status": "accepted", "cases": len(index), "batches": batches,
                                      "models_and_scopes": totals})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dsw", "final"))
    options = parser.parse_args()
    if options.mode == "dsw":
        for name in ("edge", "1.5"):
            dsw(name)
    else:
        final()
