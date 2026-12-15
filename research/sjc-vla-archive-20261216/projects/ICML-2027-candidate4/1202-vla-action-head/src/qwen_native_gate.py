"""Audit both genuine 16-card native exports and their DSW common inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qwen_native import native_path
from qwen_native_pack import accepted, input_rows, jobs, load, read_json, sha, write_json

CHECKED = ("z", "mask", "aux", "grid", "spans", "suffix_start", "total_tokens", "prompt_digest")


def binding(plan, root):
    retained = {}
    for folder, item, profile, digest in jobs(plan, ["TRAIN"]):
        proof = accepted(root, item, profile, digest, hashes=True)
        if proof is None:
            raise FileNotFoundError(root / "TRAIN" / item["name"])
        path = root / "TRAIN" / item["name"]
        raw = input_rows(folder, item)
        tokens, indices = load(path / "token.npy"), load(path / "index.npy")
        if (tokens.tolist() != [r["token"] for r in raw] or indices.tolist() != [r["index"] for r in raw]):
            raise ValueError("Physical gate changed original native sample IDs")
        for i, key in enumerate(zip(tokens.tolist(), indices.tolist(), strict=True)):
            if key in retained:
                raise ValueError("Repeated untruncated key")
            retained[key] = (path, i)
    return retained


def parity(left, right, keys):
    comparisons, mismatch = 0, {}
    for key in keys:
        files = (left[key], right[key])
        for name in CHECKED:
            ai, bi = [load(path / f"{name}.npy")[i] for path, i in files]
            comparisons += 1
            if not np.array_equal(ai, bi):
                item = {"unequal_values": int(np.count_nonzero(ai != bi))}
                if name == "z":
                    a, b = [torch.from_numpy(x.copy()).view(torch.bfloat16).float().numpy() for x in (ai, bi)]
                    item.update(max_abs=float(np.abs(a-b).max()), rms=float(np.sqrt(np.square(a-b).mean())))
                mismatch[f"{key[0]}/{name}"] = item
    return {"keys": len(keys), "array_comparisons": comparisons, "bitwise": not mismatch, "mismatch": mismatch}


def launch_receipt(root, processes, count):
    valid = []
    for file in sorted(root.glob("launch-*/complete.json")):
        run = read_json(file)
        if run["profile"] == "bench" and run["processes"] == processes and not run["resumed_blocks"]:
            valid.append((file, run))
    if len(valid) != 1:
        raise ValueError("Expected one clean non-resumed timed run in each throughput directory")
    file, run = valid[0]
    if (run["rows"] != count or len(run["devices"]) != 16 or len(run["rank_rows"]) != 16 * processes
            or min(run["rank_rows"].values()) < 2 or run["warm_throughput_rows_s"] is None):
        raise ValueError("Native throughput run missed a physical device or genuine data")
    return {"receipt": str(file), "sha256": sha(file), **run}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan", "p1", "p2", "dsw-plan", "dsw", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    plan, p1, p2, dsw_plan, dsw, output = map(native_path, (args.plan, args.p1, args.p2, args.dsw_plan, args.dsw, args.output))
    d, a, b = binding(dsw_plan, dsw), binding(plan, p1), binding(plan, p2)
    if not d or not d.keys() <= a.keys() or a.keys() != b.keys():
        raise ValueError("Both 16-card gates must contain all DSW TRAIN keys and exactly the same additional cases")
    checks = {"dsw_p1": parity(d, a, d.keys()), "dsw_p2": parity(d, b, d.keys()),
              "p1_p2": parity(a, b, a.keys())}
    x, y = launch_receipt(p1, 1, len(a)), launch_receipt(p2, 2, len(b))
    passed = all(p["bitwise"] for p in checks.values())
    gain = y["warm_throughput_rows_s"] / x["warm_throughput_rows_s"]
    output.parent.mkdir(exist_ok=True, parents=True)
    result = {"passed": passed, "parity": checks, "p1": x, "p2": y, "warm_p2_over_p1": gain,
              "chosen_processes": (2 if gain >= 1.05 else 1) if passed else None}
    write_json(output, result)
    print(json.dumps(result), flush=True)
    if not passed:
        raise ValueError("DLC numerics differ from the pinned DSW or peer execution")


if __name__ == "__main__":
    main()
