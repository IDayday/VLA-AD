"""Verify the public/cohort boundary and convert old training sources in place."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT.parent / "1201-submission-study"
IN = ROOT / "inputs/learning"
OUT = ROOT / "results/learning"
ROSTER = ROOT / "inputs/fresh-menus/roster.json"
FRESH = ROOT / "results/fresh-menus"
LOCK = IN / "PREDICTIONS_LOCK.json"


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.temp")
    tmp.write_text(data)
    try:
        os.link(tmp, path)
    except FileExistsError:
        require(path.read_text() == data, f"Frozen output differs: {path}")
    finally:
        tmp.unlink()


def valid_public(p, roster):
    path = np.asarray(p["local_paths"], dtype=float)
    travel = np.asarray(p["displacement"], dtype=float)
    aliases = np.asarray(p["aliases"], dtype=int)
    eligible = np.asarray(p["eligible"], dtype=bool)
    c = p["canonical_slots"]
    require(p["slot_names"] == roster["slot_names"] and p["world_names"] == roster["world_names"], "Changed world or action order")
    require(path.shape == (10, 17, 3) and travel.shape == (6, 17) and np.isfinite(path).all() and np.isfinite(travel).all()
            and np.allclose(path[:, 0], 0, atol=1e-8) and (travel[:, 0] == 0).all() and p["dt_s"] == .25, "Invalid public trajectories")
    require(eligible.shape == aliases.shape == (10,) and (aliases >= 0).all() and (aliases <= np.arange(10)).all()
            and c == sorted(set(aliases)) and np.array_equal(aliases[aliases], aliases)
            and np.array_equal(eligible[aliases], eligible) and np.array_equal(path[aliases], path), "Invalid aliases or eligibility")


def valid_truth(value, p, public_sha):
    data = np.asarray(value["failure_grid"])
    require(value["all_equal"] and value["public_sha256"] == public_sha and value["id"] == p["id"]
            and value["recording"] == p["recording"] and value["split"] == p["split"]
            and value["world_names"] == p["world_names"] and value["slot_names"] == p["slot_names"]
            and data.shape == (6, 10) and np.isin(data, [0, 1]).all() and np.array_equal(data, data[:, p["aliases"]]),
            f"Invalid or unbound native targets for {p['id']}")
    return data.astype(np.int8)


def convert_old():
    roster = load(ROSTER)
    map_file = STUDY / "inputs/hug/recording-classes.json"
    require(digest(map_file) == roster["recording_binding_sha256"], "Old recording binding changed")
    entries = load(map_file)["rows"]
    dev = {r["recording"] for r in entries.values() if r["split"] == "development"}
    ids = sorted(i for i, r in entries.items() if r["recording"] in dev)
    require(len(dev) == 13 and len(ids) == 35 and ids == roster["old_train_ids"], "Old recording-level selection changed")
    receipt = {}
    for ident in ids:
        row = entries[ident]
        stem = STUDY / "inputs/cross-acquisition" / ident
        info_path = stem.with_suffix(".json")
        npz = stem.with_suffix(".npz")
        qwen = STUDY / "inputs/hug/controls" / (ident + ".npz")
        alpa = STUDY / "results/nuscenes/cross-hug/actions" / (ident + ".json")
        left_path = STUDY / "results/hug" / row["split"] / (ident + ".json")
        right_path = STUDY / "results/nuscenes/cross-hug/six-world" / (ident + ".json")
        info, left, right = load(info_path), load(left_path), load(right_path)
        bindings = {str(p.relative_to(STUDY)): digest(p) for p in [map_file, info_path, npz, qwen, alpa, left_path, right_path]}
        qwen_sha, alpa_sha, npz_sha = (bindings[str(p.relative_to(STUDY))] for p in [qwen, alpa, npz])
        require(npz_sha == info["file_sha"] and qwen_sha == info["qwen_sha"] and alpa_sha == info["alpa_sha"]
                and alpa_sha == right["binding"]["raw_actions_sha256"],
                f"Old source receipts disagree for {ident}")
        require(left["all_tables_agree"] and right["all_white_match"] and left["worlds"] == right["worlds"]
                and left["id"] == right["id"] == ident, f"Old native grid audit failed for {ident}")
        with np.load(npz, allow_pickle=False) as data:
            canon, alias = data["canonical"], data["alias"]
            pub = {"id": ident, "split": "train", "recording": row["recording"], "group": row["group"],
                   "corpus": left["dataset"], "dt_s": .25, "world_names": left["worlds"],
                   "slot_names": left["full_menu_names"] + right["raw_names"], "local_paths": data["local"][alias].tolist(),
                   "displacement": data["travel"].tolist(), "eligible": data["eligible"][alias].tolist(),
                   "aliases": canon[alias].tolist(), "canonical_slots": canon.tolist(), "source_sha256": bindings}
        left_bits = np.asarray(left["methods"]["exhaustive"]["values"])[:, left["alias"]]
        bits = np.concatenate([left_bits, np.asarray(right["values"])], axis=1)
        dest = IN / "old35/public" / (ident + ".json")
        truth_dest = IN / "old35/truth" / dest.name
        valid_public(pub, roster)
        save(dest, pub)
        outcome = {k: pub[k] for k in ("id", "split", "recording", "slot_names", "world_names")}
        outcome.update(failure_grid=bits.tolist(), all_equal=True, public_sha256=digest(dest), source_sha256=bindings)
        valid_truth(outcome, pub, digest(dest))
        save(truth_dest, outcome)
        receipt[ident] = {"public_sha256": digest(dest), "truth_sha256": digest(truth_dest)}
    save(IN / "old35/ACCEPTED.json", {"status": "accepted", "n": len(ids), "recordings": len(dev), "rows": receipt,
                                      "source_roster_sha256": digest(ROSTER)})


def fresh_paths(kind, split, roster):
    if kind == "truth" and split == "test":
        require(LOCK.is_file() and load(LOCK)["status"] == "accepted", "Test rows remain closed before blind prediction lock")
    root = FRESH / kind / split
    receipt = root / "ACCEPTED.json"
    expected = {r["id"]: r for r in roster["rows"] if r["split"] == split}
    seal = load(receipt)
    require(seal["status"] == "accepted" and seal["n"] == len(expected) and set(seal["rows_sha256"]) == set(expected)
            and seal["roster_sha256"] == digest(ROSTER), f"Unaccepted {kind}/{split} roster")
    verified = {}
    for ident, row in expected.items():
        f = root / (ident + ".json")
        require(digest(f) == seal["rows_sha256"][ident], f"Changed {kind}/{split} input: {ident}")
        verified[ident] = (f, row, seal["rows_sha256"][ident])
    return verified, receipt


def old_pairs(smoke=False):
    roster = load(ROSTER)
    receipt_path = IN / "old35/ACCEPTED.json"
    seal = load(receipt_path)
    require(seal["status"] == "accepted" and seal["n"] == 35 and seal["source_roster_sha256"] == digest(ROSTER),
            "Old development conversion is incomplete")
    result = []
    for ident in roster["old_train_ids"][:2] if smoke else roster["old_train_ids"]:
        fp = IN / "old35/public" / (ident + ".json")
        ft = IN / "old35/truth" / fp.name
        require(seal["rows"][ident] == {"public_sha256": digest(fp), "truth_sha256": digest(ft)}, f"Changed old training packet {ident}")
        p = load(fp)
        valid_public(p, roster)
        result.append((p, valid_truth(load(ft), p, digest(fp))))
    return result


def fresh_public(split, roster):
    paths, receipt = fresh_paths("public", split, roster)
    result = []
    for ident, (path, row, sha) in paths.items():
        p = load(path)
        require(p["id"] == ident and p["recording"] == row["recording"] and p["split"] == split, f"Public raster mismatch: {ident}")
        valid_public(p, roster)
        result.append((p, sha))
    return sorted(result, key=lambda pair: pair[0]["id"]), receipt


if __name__ == "__main__":
    require(sys.argv[1:] == ["convert-old"], "Expected convert-old")
    convert_old()
