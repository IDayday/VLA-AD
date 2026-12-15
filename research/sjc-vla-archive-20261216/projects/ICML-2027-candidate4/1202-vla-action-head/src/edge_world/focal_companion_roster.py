"""Bind the original 23-recording and separate 32-recording physical proposal panels."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from export import ROOT as WORLD, read, teacher, write_arrays, write_json

TASK = teacher.TASK
HOME = TASK / "runtime/edge-world-focal-companion"
OWN = TASK / "runtime/edge-own-support"
STUDY = TASK / "runtime/edge-priority-panel"
FRESH = TASK / "runtime/edge-tie-fresh/external"
PLAN = TASK / "research/edge-world-focal-companion.md"
CAUSAL_ROWS = TASK / "runtime/qwen_native_tiles_full_plan"
MODELS = (("release", 271011), ("release", 271012), ("sft-g2", 271011), ("sft-g2", 271012))
NAMES = tuple(f"{model}.{seed}" for model, seed in MODELS)
RECORDING_COUNTS = {"confirm": 23, "development": 32}
SCENES_PER_RECORDING = 4
SLOTS_PER_SCENE = 4


def bind(path):
    return {"path": str(path.relative_to(TASK)), "sha256": teacher.sha(path)}


def checked(ref):
    path = TASK / ref["path"]
    if teacher.sha(path) != ref["sha256"]:
        raise ValueError("Changed frozen focal companion input")
    return path


def hashed(token, group):
    return sha256(f"world-focal-companion-271732:{group}:{token}".encode()).digest()


def raw(split, tokens):
    needed = set(tokens)
    data, evidence = {}, {}
    for path in sorted((CAUSAL_ROWS / split).glob("chunk*.json")):
        for row in read(path):
            token = row["token"]
            if token in needed:
                if token in data:
                    raise ValueError("Duplicate raw camera frame identity")
                data[token] = {key: row[key] for key in ("token", "raw_path", "sensor_root", "frame_index", "index", "log_name")}
                evidence[str(path.relative_to(TASK))] = bind(path)
    if set(data) != needed:
        raise ValueError("Genuine camera row missing on a frozen held population")
    return [data[t] for t in tokens], evidence


def selected(tokens, recordings, label):
    selected = []
    for rec in sorted(set(recordings)):
        kept = np.flatnonzero(recordings == rec).tolist()
        if len(kept) < SCENES_PER_RECORDING:
            raise ValueError("An original recording is missing uniformly sampled observations")
        selected.extend(sorted(kept, key=lambda i: hashed(tokens[i], label))[:SCENES_PER_RECORDING])
    return selected


def freeze():
    root = HOME / "frozen.json"
    if root.is_file():
        x = read(root)
        if x["program"] != bind(Path(__file__)) or x["study"] != bind(PLAN):
            raise ValueError("Focal companion roster or preselection rule changed")
        return x
    HOME.mkdir(parents=True, exist_ok=True)
    panel_identity = read(STUDY / "complete.json")
    prior_confirm, fit = (STUDY / (s + ".json") for s in ("confirm", "fit"))
    if any(teacher.sha(s) != panel_identity["sha256"][k] for k, s in (("confirm", prior_confirm), ("fit", fit))):
        raise ValueError("The originally locked transfer study roster changed")
    first = np.array(read(prior_confirm))
    train = TASK / "runtime/corpus-raw/TRAIN"
    old, session = (np.load(train / (s + ".npy"), allow_pickle=False).astype(str) for s in ("token", "session"))
    mapping = dict(zip(old.tolist(), session.tolist(), strict=True))
    groups = np.array([mapping[t] for t in first])
    full = FRESH / "commands.npz"
    seal = read(FRESH / "sealed.json")
    if teacher.sha(full) != seal["commands"] or seal["rows"] != 2048 or seal["recordings"] != 32:
        raise ValueError("The earlier 32-recording external-to-FIT panel changed")
    with np.load(full, allow_pickle=False) as data:
        second = data["tokens"].astype(str)
        groups2 = data["sessions"].astype(str)
    fit_records = set(panel_identity["recordings"]["fit"])
    if (set(first) & set(second) or fit_records & set(groups) or fit_records & set(groups2) or set(groups) & set(groups2)):
        raise ValueError("FIT, confirmation, and development observations must be independent as originally defined")
    registered, manifests = [], {}
    for kind, split, tokens, recordings in (("confirm", "TRAIN", first, groups), ("development", "TUNE", second, groups2)):
        if len(set(recordings)) != RECORDING_COUNTS[kind]:
            raise ValueError("Lost an original locked recording")
        picks = selected(tokens, recordings, kind)
        physical, inputs = raw(split, tokens[picks].tolist())
        manifests[kind] = inputs
        for i, row in zip(picks, physical, strict=True):
            token = row["token"]
            registered.append({"kind": kind, "recording": str(recordings[i]), "original_panel_index": i, "raw": row,
                               "focal_slots": sorted(sorted(range(64), key=lambda k: hashed(token + ":" + str(k), "focal"))[:SLOTS_PER_SCENE])})
    engineering = OWN / "teacher-on-student/gate/DSW/complete.json"
    old_gate = read(engineering)
    fit_tokens = [proof["token"] for proof in old_gate["per_token"][:2]]
    fit_raw, fit_evidence = raw("TRAIN", fit_tokens)
    write_json(HOME / "held-rows.json", registered)
    write_json(HOME / "FIT-engineering-rows.json", [{"raw": v, "focal_slots": (0, 17, 39, 61)} for v in fit_raw])
    data = {"program": bind(Path(__file__)), "study": bind(PLAN), "original_confirm": bind(prior_confirm), "old_fit": bind(fit),
            "old_w4s_stored_gate": bind(engineering), "original_development": bind(full), "raw": manifests,
            "FIT_raw": fit_evidence, "held_rows": bind(HOME / "held-rows.json"), "FIT_engineering": bind(HOME / "FIT-engineering-rows.json"),
            "records_per_held": RECORDING_COUNTS, "scenes_per_recording": SCENES_PER_RECORDING, "focal_slots_per_scene": SLOTS_PER_SCENE,
            "models": NAMES, "each_counterfactual_only_one_focal_slot": True}
    write_json(root, data)
    return data


def confirm_actions():
    all_geometry = {}
    for bone, seed in MODELS:
        root = OWN / "confirm" / bone / f"winner-{seed}"
        raw = root / "actions.npz"
        proof = read(root / "complete.json")
        if teacher.sha(raw) != proof["actions_sha256"] or proof["role"] != "confirm" or proof["rows"] != 1536:
            raise ValueError("The original confirm physical student bank changed")
        with np.load(raw, allow_pickle=False) as values:
            all_geometry[f"{bone}.{seed}"] = (values["tokens"].tolist(), values["poses"], bind(raw))
    return all_geometry


def prepare():
    frozen = freeze()
    sys.path.insert(0, str(TASK / "src/edge_proposals"))
    import tie_fresh

    torch.set_num_threads(2)
    rows = read(checked(frozen["held_rows"]))
    dev = [r for r in rows if r["kind"] == "development"]
    base, _, pool_rows = tie_fresh.split_rows()
    original = checked(frozen["original_development"])
    with np.load(original, allow_pickle=False) as f:
        actual = f["poses"]
        choice = f["choices"]
        names = f["candidate_ids"][0].tolist()
        if f["tokens"].tolist() != base.tolist():
            raise ValueError("Development feature export lost signed source observation order")
    # The original development decoder emitted single choices in blocks of 32.
    dev_ids = [r["original_panel_index"] for r in dev]
    if [base[i] for i in dev_ids] != [r["raw"]["token"] for r in dev]:
        raise ValueError("Development panel reordering would change the observed student action")
    batches = sorted(set(i // 32 for i in dev_ids))
    cells = np.array([j for batch in batches for j in range(batch * 32, min(batch * 32 + 32, len(base)))])
    which = {int(i): j for j, i in enumerate(cells)}
    original_confirm = confirm_actions()
    results, identities = {}, {}
    feature_signatures = {}
    aux = np.load(TASK / "runtime/corpus-raw/TUNE/aux.npy", mmap_mode="r", allow_pickle=False)
    past = torch.from_numpy(np.array(aux[pool_rows[cells]], copy=True))
    for bone in sorted({b for b, _ in MODELS}):
        z, q, proof = tie_fresh.extract(bone, base[cells], pool_rows[cells])
        feature_signatures[bone] = proof
        for b, seed in MODELS:
            if b != bone:
                continue
            name = f"{b}.{seed}"
            model, stamp = tie_fresh.verify_grid(b, seed)
            model.eval()
            with torch.inference_mode():
                all_paths = np.concatenate([model(z[i:i + 32], q[i:i + 32], past[i:i + 32])[0].numpy() for i in range(0, len(z), 32)])
            truth = [j for j, label in enumerate(names) if label.startswith(name + ".")]
            captured = all_paths[np.array([which[j] for j in dev_ids])]
            for col in truth:
                obtained = captured[np.arange(len(captured)), choice[dev_ids, col]]
                target = actual[dev_ids, col]
                if not np.array_equal(obtained, target):
                    raise ValueError("Expanded 64-slot development bank changed previously issued native commands")
            memory, poses, bind_m = original_confirm[name]
            known = {key: i for i, key in enumerate(memory)}
            sources = {r["raw"]["token"]: captured[i] for i, r in enumerate(dev)}
            results[name] = np.stack([poses[known[r["raw"]["token"]]] if r["kind"] == "confirm" else sources[r["raw"]["token"]] for r in rows])
            identities[name] = {"student_original_weights": stamp["weights_sha256"], "prior_confirm_bank": bind_m,
                                "development_previously_issued_commands_checked_bitwise": len(truth) * len(dev)}
    path = HOME / "frozen-student-held-banks.npz"
    write_arrays(path, {"tokens": np.array([r["raw"]["token"] for r in rows]), **results})
    write_json(HOME / "frozen-student-held-banks.json", {"held_physical_inputs": bind(path), "sources": identities,
               "development_feature_plan_sha256": feature_signatures, "frozen_roster": bind(HOME / "frozen.json")})
    print(len(rows), len(dev), feature_signatures, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "students"))
    {"freeze": freeze, "students": prepare}[p.parse_args().phase]()
