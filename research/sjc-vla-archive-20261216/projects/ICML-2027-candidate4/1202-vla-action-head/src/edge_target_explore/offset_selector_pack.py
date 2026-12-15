"""Pack verified native label pairs and preserve the exact causal feature source."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import atomic_file, bind
from offset_selector_actor import BANK, causal_features
from offset_selector_train import PREVIOUS, ROLES, register

EXTERNAL = TASK / "runtime/edge-external/offset-native-IDM"
CAPTURES = TASK / "runtime/edge-source-recovery/captures"
ROSTERS = TASK / "runtime/edge-source-recovery/rosters"
ROLE_IDS = dict(zip(ROLES, "ABC", strict=True))


def certified(ref):
    path = TASK / ref["path"]
    if ref["sha256"] != digest(path):
        raise ValueError(f"An exact source readiness file changed: {path}")
    return path


def actual_capture(role, reference):
    receipt = certified(reference)
    report = read(receipt)
    count = {"fit": 2048, "design": 512, "confirm": 512}[role]
    if (receipt != CAPTURES / role / "complete.json" or report["rows"] != count
            or len(set(report["devices"])) != 16 or report["role"] != role):
        raise ValueError("Need the original 16 PPU true clean/moved causal observations")
    files = {}
    for key in ("z", "q", "aux", "gt"):
        asset = receipt.with_name(key+".npy")
        files[key] = certified({"path": str(asset), "sha256": report["files"][key]})
    return files


def describe_features(task):
    files, indices, commands = task
    torch.set_num_threads(1)
    x = {k: np.load(path, mmap_mode="r", allow_pickle=False) for k, path in files.items()}
    outputs = []
    for start in range(0, len(indices), 24):
        segment = indices[start:start+24]
        z = torch.from_numpy(x["z"][segment, 1]).view(torch.bfloat16)
        aux = torch.from_numpy(x["aux"][segment, 1])
        with torch.inference_mode():
            outputs.append(causal_features(z, commands[start:start+len(segment)], aux).numpy())
    return np.concatenate(outputs)


def natural(role):
    scope = ROSTERS / (role+".json")
    source = read(scope)
    if digest(scope) != read(scope.with_name(role+"-accepted.json"))["roster"]:
        raise ValueError("The source roster no longer identifies physical pair parents")
    actual = PREVIOUS / "source" / ROLE_IDS[role] / "accepted.json"
    stamp = read(actual)
    features = read(PREVIOUS / "features.json")["each"][ROLE_IDS[role]]
    history = {a["parent"] for a in source}
    recordings = {a["recording"] for a in source}
    with np.load(certified(stamp["packed"]), allow_pickle=False) as truth, np.load(certified(features), allow_pickle=False) as obs:
        if not np.array_equal(truth["tokens"], obs["tokens"]) or not np.array_equal(truth["sessions"], obs["sessions"]):
            raise ValueError("Natural source physical labels and causal features have different tokens")
        if set(obs["sessions"].tolist()) != recordings:
            raise ValueError("Natural/shifted source roles use a different recorded partition")
        keep = ~np.isin(truth["tokens"], sorted(history))
        array = {"natural_"+key: truth[source_key][keep] for key, source_key in (
            ("v1","v1"), ("idm","idm"), ("commands","commands"), ("tokens","tokens"), ("logs","sessions")
        )}
        array["natural_causal"] = np.concatenate((obs["geometry"][keep], obs["visual"][keep]), axis=-1)
    evidence = {"source_role": bind(scope), "original_natural": bind(actual), "original_natural_causal": features,
                "natural_count": len(array["natural_v1"]), "exact_parent_rows_removed": int((~keep).sum())}
    return array, evidence


def aggregate_pair(base, roles, col, authority):
    dossier = read(base / col / "complete.json")
    if (dossier["forecast"] != authority or dossier["human_penalty_filter_for_this_comparison"]
            or not dossier["source_native_IDM"] or dossier["exact_role"] != roles
            or dossier["kind"] != col):
        raise ValueError("Wrong initial-state supervision is not an otherwise identical native replay")
    rel = certified(dossier["actual_label_array"])
    with np.load(rel, allow_pickle=False) as label:
        order = label["source_index"]
        keep = label["available"]
        fields = label["metric_names"].tolist()
        if tuple(label["command_keys"]) != BANK or not np.isfinite(label["labels"][keep]).all():
            raise ValueError("Invalid native physical outcomes or released command order")
        return order, keep, 100 * label["labels"][:, :, fields.index("source_Diagnostic_noEC")], dossier


def pack(stage, role):
    root, authority = register(stage)
    folder = root / role
    folder.mkdir(parents=True, exist_ok=True)
    if stage not in ("first", "expanded"):
        raise ValueError("Only formal matched native source batches have this packing entry")
    upstream = EXTERNAL / "expanded"
    roster_path = upstream / "early-roster.json"
    parts = read(roster_path)["full"][role]
    receipt_file = certified(parts["source_forecast"])
    receipt = read(receipt_file)
    roster_proofs = {}
    indices, correct, wrong = [], [], []
    for part, required in parts["stages"].items():
        if stage == "first" and part != "early":
            continue
        source_path = upstream / role / part
        a, ok_a, true, true_proof = aggregate_pair(source_path, role, "true", parts["source_forecast"])
        b, ok_b, false, false_proof = aggregate_pair(source_path, role, "wrong", parts["source_forecast"])
        if a.tolist() != required or not np.array_equal(a, b):
            raise ValueError("Correct and wrong matched responses have different source positions")
        valid = ok_a & ok_b
        indices.extend(a[valid])
        correct.extend(true[valid])
        wrong.extend(false[valid])
        part_metrics = {"same_valid": int(valid.sum()), "expected": len(required)}
        for i in a[valid]:
            item = receipt["exact_rows"][i]["named_observation"]["moved"]["token"]
            actual = read(certified(true_proof["episode_receipts"][item]))
            control = read(certified(false_proof["episode_receipts"][item]))
            if (actual["exact_issued_command_sha256"] != control["exact_issued_command_sha256"]
                    or actual["source_index"] != i or control["source_index"] != i):
                raise ValueError("The wrong initial condition label changed the actual local command")
        for col in ("true", "wrong"):
            part_metrics[col] = bind(source_path / col / "complete.json")
        roster_proofs[part] = part_metrics
    ix = np.asarray(indices, dtype=np.int64)
    if len(set(ix)) != len(ix) or len(ix) < .9 * authority["requested_new_true_pairs"][role]:
        raise ValueError("Missing or duplicated physical observations in the matched source board")
    if tuple(receipt["observation_axes"]) != ("clean", "moved") or tuple(receipt["command_bank"]) != BANK:
        raise ValueError("No aligned clean/moved or exact executed trajectories")
    with np.load(certified(receipt["array"]), allow_pickle=False) as bank:
        if not np.array_equal(bank["source_index"][ix], ix):
            raise ValueError("Command bundle source indexes shifted")
        commands = bank["actual_se2"][ix, 1]
        dx, dy, rotation = bank["offset_in_clean_ego"][ix].T
    files = actual_capture(role, receipt["source_causal_capture"])
    local_demo = np.load(files["gt"], mmap_mode="r", allow_pickle=False)[ix, 1]
    if not np.isfinite(local_demo).all() or not np.isfinite(commands).all():
        raise ValueError("Missing true original maneuver or its measurement")
    angular = commands[..., 2] - local_demo[:, None, :, 2]
    recorded_behavior = np.linalg.norm(commands[..., :2] - local_demo[:, None, :, :2], axis=-1).mean(2)
    recorded_behavior += .5 * np.abs(np.arctan2(np.sin(angular), np.cos(angular))).mean(2)
    # Target is equivalent to choosing the closest local recorded trajectory. Units are fixed before fitting.
    recorded_behavior *= -2.
    args = []
    for pos in np.array_split(np.arange(len(ix)), 6):
        if len(pos):
            args.append((files, ix[pos], commands[pos]))
    with ProcessPoolExecutor(max_workers=len(args), mp_context=multiprocessing.get_context("spawn")) as workers:
        context = np.concatenate(list(workers.map(describe_features, args)))
    names = [receipt["exact_rows"][i] for i in ix]
    array, references = natural(role)
    asset = folder / "source-causality.npz"
    mutated = {
        "moved_causal": context, "moved_idm": np.asarray(correct), "parent_idm": np.asarray(wrong),
        "moved_commands": commands, "moved_tokens": np.asarray([x["named_observation"]["moved"]["token"] for x in names]),
        "moved_logs": np.asarray([x["recording"] for x in names]), "moved_shift_m": np.hypot(dy, 4*rotation).astype(np.float32),
        "moved_recorded_behavior_gain": recorded_behavior, "moved_longitudinal_m": dx, "moved_lateral_m": dy,
        "moved_yaw_rad": rotation, "moved_source_indices": ix,
    }
    if set(mutated["moved_logs"]) - set(array["natural_logs"]) or not np.isfinite(context).all():
        raise ValueError("Causal offset inputs are incomplete or out of their exact source recording partition")
    atomic_file(asset, lambda f: np.savez(f, **array, **mutated))
    unchanged(folder/"inputs.json", {"arrays": bind(asset), "external_forecasts": bind(receipt_file), "external_role_roster": bind(roster_path),
                                    "native_label_pairs": roster_proofs, "natural_physical_source": references,
                                    "same_issued_physical_world_and_parent_local_commands_checked": len(ix), "paired_recording_count": len(set(mutated["moved_logs"])),
                                    "longitudinal_quantiles": np.quantile(dx, [0,.1,.5,.9,1]).tolist(),
                                    "lateral_quantiles": np.quantile(dy, [0,.1,.5,.9,1]).tolist(),
                                    "angular_quantiles": np.quantile(rotation, [0,.1,.5,.9,1]).tolist(),
                                    "source_causal_capture": receipt["source_causal_capture"]})
    print(role, len(ix), len(set(mutated["moved_logs"])), references["natural_count"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("first", "expanded"))
    cli.add_argument("role", choices=ROLES)
    command = cli.parse_args()
    pack(command.stage, command.role)
