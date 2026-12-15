"""Freeze recorded source populations, common actions and native logged labels before IDM scoring."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "src/edge_waymo"))
from common import bind, once, read, sha

ROOT = TASK / "runtime/edge-reactive-choice"
MENU = TASK / "runtime/edge-evening/menu"
CONTRACT = TASK / "research/edge-reactive-choice.md"
OLD = TASK / "runtime/edge-reactive-support/source/complete.json"
SEED = 271171
ARMS = ("drivor-mean", "drivor", "main", "soft-S", "six-components", "winner")
ROLES = {"A": ("fit", 1024), "B": ("design", 512), "C": ("confirm", 512)}
PILOT = 128


def source_labels(home, proof, tokens, verified, protocol):
    folder = home / f"native-{protocol}"
    root = read(folder / "complete.json")
    if (root["input_sha256"] != proof["commands_sha256"] or sha(folder / "complete.json") != verified["native_sha256"] or
            sha(folder / "metrics.npy") != root["files_sha256"]["metrics.npy"] or
            not np.array_equal(tokens, np.load(folder / "tokens.npy", allow_pickle=False).astype(str))):
        raise ValueError(f"Changed native logged label source {folder}")
    return np.load(folder / "metrics.npy", mmap_mode="r", allow_pickle=False), root["metric_names"]


def menu_for(role):
    split, _ = ROLES[role]
    home = MENU / split
    receipt = home / "complete.json"
    proof = read(receipt)
    commands, context = home / "commands.npz", home / "context.npy"
    if sha(commands) != proof["commands_sha256"] or sha(context) != proof["context_sha256"]:
        raise ValueError(f"Frozen physical commands differ {role}")
    with np.load(commands, allow_pickle=False) as f:
        tok = f["tokens"].astype(str)
        all_ids = f["candidate_ids"]
        expected_ids = np.broadcast_to(np.arange(len(proof["arms"])), all_ids.shape)
        if not np.array_equal(expected_ids, all_ids):
            raise ValueError(f"The menu columns have unstable arm IDs for {role}")
        indices = [proof["arms"].index(arm) for arm in ARMS]
        poses = f["poses"][:,indices]
    native = {}
    files = [bind(receipt)]
    for version in ("v1","v2"):
        verifier = home / f"{version}-verified.json"
        metric, names = source_labels(home, proof, tok, read(verifier), version)
        name = "score" if version == "v1" else "score_no_ec"
        native[version] = {"scores": 100 * np.asarray(metric[:,indices,names.index(name)], dtype=np.float64),
                           "metrics": np.asarray(metric[:,indices,:], dtype=np.float64), "names": names}
        files.append(bind(verifier))
    x = np.asarray(np.load(context, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    if poses.shape != (len(tok),len(ARMS),8,3) or x.shape != (len(tok),441) or len(set(tok)) != len(tok):
        raise ValueError(f"Invalid menu identity or shape {role}")
    return tok, poses, x, native, files


def buckets(tokens, sessions, role, eligible=None):
    order = sorted((i for i in range(len(tokens)) if eligible is None or eligible[i]),
                   key=lambda i: sha256(f"reactive-choice:{SEED}:{role}:{tokens[i]}".encode()).digest())
    indices = defaultdict(list)
    for i in order:
        indices[sessions[i]].append(i)
    rows = [i for block in indices.values() for i in block]
    ranks = {i: position for block in indices.values() for position,i in enumerate(block)}
    ranked = {i: k for k,i in enumerate(order)}
    return sorted(rows, key=lambda i: (ranks[i],ranked[i]))


def roster_slices(roles, source, groups):
    selected = []
    for r in roles:
        if r == "C":
            index = np.load(source / "confirm-rows.npy", allow_pickle=False)
            tokens = np.load(source / "token.npy", allow_pickle=False).astype(str)[index]
            sessions = np.array([groups[t] for t in tokens])
            rows = buckets(tokens, sessions, r)[:ROLES[r][1]]
            selected.append((r, tokens[rows], sessions[rows]))
    return selected


def prepare(selection):
    source = TASK / "runtime/edge-full-controls/source-v1"
    if not (source / "complete.json").is_file():
        raise ValueError(f"Missing accepted source grouping {source}")
    train = TASK / "runtime/corpus-raw/TRAIN"
    known = dict(zip(np.load(train / "token.npy", allow_pickle=False).astype(str),
                     np.load(train / "session.npy", allow_pickle=False).astype(str), strict=True))
    if selection == "AB":
        lock = {"status": "SOURCE_REACTIVE_CHOICE_FROZEN", "seed": SEED, "arms": list(ARMS),
                "pilot_per_role": PILOT, "contract": bind(CONTRACT), "prior_negative_gate": bind(OLD),
                "role_source": bind(source / "complete.json"), "membership": {}, "menu_bindings": {}}
        for role in ("A","B"):
            tokens, poses, x, label, files = menu_for(role)
            sessions = np.array([known[t] for t in tokens])
            order = buckets(tokens, sessions, role)
            needed = ROLES[role][1]
            if role == "A":
                scores = label["v2"]["scores"]
                hard = (scores[:,0] <= 90) | (scores.max(1)-scores[:,0] >= 4)
                keep = np.zeros(len(tokens),bool)
                keep[order[:needed//2]] = True
                hazard = buckets(tokens, sessions, role+"-hard", hard & ~keep)[:needed//2]
                keep[hazard] = True
                routine = order[:needed//2]
                supplemental = hazard + [i for i in order if not keep[i]][:needed//2-len(hazard)]
                ix = [i for pair in zip(routine,supplemental,strict=True) for i in pair]
            else:
                ix = order[:needed]
            if len(ix) != needed or len(set(ix)) != needed:
                raise ValueError("Incorrect frozen source membership")
            lock["membership"][role] = {"tokens": tokens[ix].tolist(), "sessions": sessions[ix].tolist()}
            lock["menu_bindings"][role] = files
        for role,tokens,sessions in roster_slices(["C"], source, known):
            lock["membership"][role] = {"tokens": tokens.tolist(), "sessions": sessions.tolist()}
        groups = [set(lock["membership"][r]["sessions"]) for r in ROLES]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("TRAIN/selection/confirmation recording overlaps")
        once(ROOT / "freeze.json", lock)
    else:
        lock = read(ROOT / "freeze.json")
    for role in ("A","B") if selection=="AB" else ("C",):
        toks, p, x, labels, files = menu_for(role)
        pop = lock["membership"][role]
        if role in lock["menu_bindings"] and files != lock["menu_bindings"][role]:
            raise ValueError("Source label bundle changed after freezing")
        where = {t:i for i,t in enumerate(toks)}
        ix = [where[t] for t in pop["tokens"]]
        directory = ROOT / role
        directory.mkdir(parents=True, exist_ok=True)
        archive = directory / "source.npz"
        if not archive.exists():
            temp=directory/"source-pending.npz"
            np.savez(temp,tokens=toks[ix],sessions=np.array(pop["sessions"]),poses=p[ix],context=x[ix],
                     log_v1=labels["v1"]["scores"][ix],log_v2=labels["v2"]["scores"][ix],
                     log_metrics=labels["v2"]["metrics"][ix], metric_names=np.array(labels["v2"]["names"]))
            temp.replace(archive)
        once(directory / "source.json", {"frozen":sha(ROOT/"freeze.json"),"inputs":files,"source":bind(archive),
                                         "frames":len(ix),"recordings":len(set(pop["sessions"]))})
        print(role,len(ix),len(set(pop["sessions"])),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roles",choices=("AB","C"))
    prepare(p.parse_args().roles)
