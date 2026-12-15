"""Replay fixed geometry and action controls for the source-frozen local nominee."""

import argparse
import subprocess
from unittest.mock import patch

import numpy as np

from credible_ties import distance
from local_consensus import average
from transfer_local import SOURCE, TASK
from transfer_new import digest, read, unchanged


ROOT = SOURCE / "control-audit"
REGISTER = TASK / "research/edge-local-controls.md"
NOMINEE = "behavior-pull-e80-r400"
OUTPUTS = ("same-epsilon-hard", "same-gate-winner-pull", "same-epsilon-ungated")
SPLITS = {"confirm": 6895, "TEST": 12146, "NAVHARD": 5912}


def gate(first, second):
    displacement = first - second
    distance = np.linalg.norm(displacement[..., :2], axis=-1).max(-1)
    yaw = np.abs(np.arctan2(np.sin(displacement[..., 2]), np.cos(displacement[..., 2]))).max(-1)
    return (distance <= 4) & (yaw <= 0.35)


def blend(initial, destination, active):
    fraction = active.astype(np.float32) / 3
    return average(np.stack((initial, destination), axis=1), np.column_stack((1 - fraction, fraction)))


def commands(poses, scores):
    proposals, direct = poses[:, :64], poses[:, 64]
    rows = np.arange(len(poses))
    utility = scores.mean(axis=-1)
    winner_idx = utility.argmax(axis=1)
    winner = proposals[rows, winner_idx]
    loss = (scores[rows, winner_idx][:, None] - scores).max(axis=-1)
    allowed = loss <= 0.008 + 1e-8
    behavior_cost = distance(proposals, direct[:, None]) + 1e-7 * (1 - utility)
    behavior_idx = np.where(allowed, behavior_cost, np.inf).argmin(axis=1)
    near = proposals[rows, behavior_idx]
    behavior_gate, winner_gate = gate(near, direct), gate(winner, direct)
    tracks = {NOMINEE: blend(near, direct, behavior_gate), OUTPUTS[0]: near,
              OUTPUTS[1]: blend(winner, direct, winner_gate),
              OUTPUTS[2]: blend(near, direct, np.ones(len(poses), dtype=bool))}
    return tracks, behavior_gate, winner_gate, behavior_idx, winner_idx


def local_home(split):
    base = "evaluations" if split == "confirm" else "official"
    return SOURCE / base / split


def source_c(refresh):
    base = TASK / "runtime/edge-dense-opportunity/cohorts/confirm"
    signature = base / "complete.json"
    proof = read(signature)
    original = read(local_home("confirm") / "exports.json")
    commands_path, prior_path = base / "commands.npz", base / "prior.npy"
    if (proof["feature_binding"] != original["source_binding"] or proof["rows"] != SPLITS["confirm"]
            or digest(commands_path) != proof["commands"] or digest(prior_path) != proof["files"]["prior"]):
        raise ValueError("The previous source C candidate assets changed")
    if not refresh:
        with np.load(commands_path, allow_pickle=False) as saved:
            return saved["tokens"].astype(str), saved["poses"], np.load(prior_path, mmap_mode="r"), signature
    import torch
    from local_native import Base, bound_train, past_state

    model, ids, _, feature = bound_train("sft-g2", "confirm", SOURCE / "frozen-policy.json")
    if feature != original["source_binding"]:
        raise ValueError("Regenerated C did not bind the same observations")
    torch.set_num_threads(6)
    base, state = Base(), past_state(ids)
    pos, pred = [], []
    with torch.inference_mode():
        for offset in range(0, len(ids), 48):
            take = np.arange(offset, min(offset + 48, len(ids)))
            stored = model.gather(take)
            poses, _, prior, _ = base(stored["z"], stored["query"], torch.from_numpy(state[take]))
            pos.append(poses.numpy())
            pred.append(prior.numpy())
    return model.tokens.astype(str), np.concatenate(pos), np.concatenate(pred), signature


def pool_assets(split):
    if split == "confirm":
        return source_c(False)
    from physical_eval import assets

    location = TASK / "runtime/edge-credible-ties/cohorts" / split / "complete.json"
    frozen = read(local_home(split) / "exports.json")
    if frozen["source_binding"] != digest(location):
        raise ValueError(f"The local target scorer inputs changed for {split}")
    tokens, poses, _, scores, _ = assets(split)
    return tokens, poses, scores, location


def differences(left, right):
    displacement = left - right
    xy = np.linalg.norm(displacement[..., :2], axis=-1)
    yaw = np.abs(np.arctan2(np.sin(displacement[..., 2]), np.cos(displacement[..., 2])))
    return {"bitwise": int((left.view(np.uint32) != right.view(np.uint32)).any(axis=(1, 2)).sum()),
            "physical": int(((xy > 1.e-6) | (yaw > 1.e-6)).any(axis=1).sum()),
            "max_xy_m": float(xy.max()), "max_wrapped_yaw_rad": float(yaw.max())}


def inspect(split):
    origin = local_home(split)
    receipt = read(origin / "exports.json")
    alias = receipt["aliases"][NOMINEE]
    previous = origin / f"{alias}.json"
    if digest(previous) != receipt["files"][alias] or receipt["bound"] != digest(SOURCE / "frozen-policy.json"):
        raise ValueError("The original overall nomination or its exported commands changed")
    expected = read(previous)
    inputs = pool_assets(split)
    tokens, poses, prior, signature = inputs
    if len(tokens) != SPLITS[split] or len(set(tokens)) != len(tokens) or set(tokens) != set(expected):
        raise ValueError(f"Different declared coverage for {split}")
    known = np.asarray([expected[k] for k in tokens], dtype=np.float32)
    tracks, behavior_gate, winner_gate, near, winner = commands(poses, prior)
    changed = differences(known, tracks[NOMINEE])
    if split == "confirm" and changed["bitwise"]:
        tokens, poses, prior, signature = source_c(True)
        if set(tokens) != set(expected) or len(tokens) != SPLITS[split]:
            raise ValueError("The regenerated C inputs changed population")
        known = np.asarray([expected[k] for k in tokens], dtype=np.float32)
        tracks, behavior_gate, winner_gate, near, winner = commands(poses, prior)
        changed = differences(known, tracks[NOMINEE])
    if changed["bitwise"]:
        raise ValueError(f"The original frozen output was not reconstructed {changed}")
    return tokens, tracks, signature, {
        "behavior_gate": int(behavior_gate.sum()), "winner_gate": int(winner_gate.sum()),
        "different_gate": int((behavior_gate != winner_gate).sum()),
        "different_reference": int((near != winner).sum()), "reconstructed_nominee": changed,
        "changes_from_nominee": {k: differences(known, tracks[k]) for k in OUTPUTS},
        "nominee_vs_epsilon_matched_hard": differences(known, tracks[OUTPUTS[0]])}


def export(split):
    policy = SOURCE / "frozen-policy.json"
    if read(policy)["single_nomination"] != NOMINEE:
        raise ValueError("The source overall nomination changed")
    lock = ROOT / "frozen-policy.json"
    unchanged(lock, {"status": "POST_V2_PRESPECIFIED_LOCAL_CONTROLS", "original": digest(policy),
                     "registered": digest(REGISTER), "nominee": NOMINEE, "controls": list(OUTPUTS)})
    tokens, tracks, signature, diagnostic = inspect(split)
    home = ROOT / ("evaluations" if split == "confirm" else "official") / split
    files = {}
    for arm in OUTPUTS:
        f = home / f"{arm}.json"
        unchanged(f, dict(zip(tokens.tolist(), tracks[arm].tolist(), strict=True)))
        files[arm] = digest(f)
    sig = {"files": files, "aliases": dict(zip(OUTPUTS, OUTPUTS, strict=True)), "rows": len(tokens),
           "bound": digest(lock), "source_binding": digest(signature)}
    if split == "confirm":
        from capture import arrays
        panel = home / "tokens.npz"
        if not panel.is_file():
            arrays(panel, tokens=tokens)
        with np.load(panel, allow_pickle=False) as saved:
            if not np.array_equal(saved["tokens"], tokens):
                raise ValueError("The C panel changed on a retry")
        sig["panel"] = digest(panel)
    unchanged(home / "exports.json", sig)
    unchanged(home / "geometry.json", {"rows": len(tokens), "export": digest(home / "exports.json"), **diagnostic})
    print(split, len(tokens), diagnostic, flush=True)


def score(split, protocol):
    import local_native
    import official
    native_launch = subprocess.run

    def bounded_launch(arguments, **kwargs):
        argv = list(arguments)
        if "--workers" in argv:
            index = argv.index("--workers") + 1
            argv[index] = str(min(24, int(argv[index])))
        return native_launch(argv, **kwargs)

    with patch.object(subprocess, "run", bounded_launch):
        if split == "confirm":
            local_native.ROOT = ROOT
            local_native.panel(split, protocol, False)
        else:
            official.ROOT = ROOT
            official.score(split, protocol)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("export", "score"))
    p.add_argument("split", choices=tuple(SPLITS))
    p.add_argument("--protocol", choices=("v1", "v2", "navhard"))
    args = p.parse_args()
    if args.operation == "export":
        export(args.split)
    else:
        score(args.split, args.protocol)
