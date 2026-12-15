"""Freeze and measure the signed human-reference start correction on real source observations."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from anchor_explore import TASK, read, unchanged
from bc_expand import array, atomic_file, bind, mapper
from human_forward_prefix_actor import CONTROLS, LONGITUDINAL_VELOCITY_SLOT, PACKAGE, PrefixForward, ROLES, TAPER
from navhard_selector_actor import checked

sys.path.insert(0, str(TASK / "src/edge_external"))
import offset_native_cache as offset

PROGRAM = Path(__file__).resolve()
ACTOR = PROGRAM.with_name("human_forward_prefix_actor.py")
HOME = TASK / "runtime/edge-target-explore/human-forward-prefix"
LOCK = HOME / "frozen.json"
SOURCE = TASK / "runtime/edge-full-controls/source-v1"
PANELS = {"design": "B", "confirm": "C"}
OFFSET = TASK / "runtime/edge-external/offset-native-IDM/expanded"
KINDS = ("ordinary", "ordinary-low-speed", "offset-clean", "offset-moved")


def ordering(rows, tokens, sessions, name):
    def rank(value):
        return sha256(("human-prefix-271706:" + name + ":" + str(value)).encode()).digest()

    groups = defaultdict(list)
    for i in rows:
        groups[sessions[i]].append(int(i))
    for items in groups.values():
        items.sort(key=lambda i: rank(tokens[i]))
    ordered = sorted(groups, key=rank)
    return [i for j in range(max(map(len, groups.values()))) for log in ordered for i in groups[log][j:j + 1]]


def prepare():
    if LOCK.is_file():
        registered = read(LOCK)
        if registered["program"] != bind(PROGRAM) or registered["actor"] != bind(ACTOR):
            raise ValueError("The pre-registered source study changed")
        return registered
    fo = PACKAGE / "shared-models.json"
    p = OFFSET / "early-roster.json"
    early = read(p)
    tokens, sessions, aux = (array("TRAIN", name) for name in ("token", "session", "aux"))
    velocity = aux[:, LONGITUDINAL_VELOCITY_SLOT]
    ordinary_panel, offset_panel, populations = {}, {}, {}
    training_logs = {}
    for role in PANELS:
        chosen = np.load(SOURCE / (role + "-rows.npy"), allow_pickle=False)
        ordinary = ordering(chosen, tokens, sessions, role)[:256]
        remaining = chosen[(np.abs(velocity[chosen]) <= .5) & ~np.isin(chosen, ordinary)]
        slow = ordering(remaining, tokens, sessions, role + "-low")[:128]
        if (len(ordinary), len(slow)) != (256, 128):
            raise ValueError("Insufficient preplanned ordinary and low-speed training-source observations")
        ordinary_panel[role] = {"ordinary": ordinary, "ordinary-low-speed": slow,
                                "signed_source_rows": bind(SOURCE / (role + "-rows.npy"))}
        pth, moved = offset.roster(role)
        offset_panel[role] = {"paired_indices": early["full"][role]["stages"]["early"][:128], "roster": bind(pth),
                              "capture": bind(offset.SOURCE / "captures" / role / "complete.json")}
        training_logs[role] = set(sessions[chosen].tolist())
        populations[role] = {"ordinary_available": len(chosen), "low_speed_available": int((np.abs(velocity[chosen]) <= .5).sum()),
                             "ordinary_selection": "recording-balanced seeded draw", "low_speed_selection": "separate enriched draw, disjoint requests",
                             "SimScale_paired_available": len(moved)}
    if training_logs["design"] & training_logs["confirm"]:
        raise ValueError("The independent source recordings overlap")
    registered = {"plan": bind(TASK / "research/edge-human-forward-prefix.md"), "program": bind(PROGRAM), "actor": bind(ACTOR),
                  "common_forward": bind(PACKAGE / "run_shared.py"), "same_nine_weights": read(fo)["numeric_assets"],
                  "original_A_and_hard_B": {name: {"score_columns": list(rule.score_columns), "epsilon": rule.epsilon}
                                            for name, rule in ROLES.items()},
                  "original_time_seconds": np.arange(.5, 4.1, .5).tolist(), "path_taper": TAPER.tolist(),
                  "signed_start_gate": {"observed_vx_mps_ge": -.1, "hard_x_first_m_le": .02, "reference_x_first_m_ge": .10},
                  "treatment": {"zero_control_start_m": 0., "half_candidate_reference_fraction": .5, "frozen_hard_endpoint": True},
                  "ordinary_future": bind(TASK / "runtime/corpus-raw/TRAIN/gt.npy"), "offset_roster_freeze": bind(p),
                  "ordinary_frozen": ordinary_panel, "offset_frozen": offset_panel, "source_population": populations,
                  "source_first_only": True, "target_metrics_eligible_only_after_source_evidence": {"A": ["v1"], "B": ["v2", "navhard"]}}
    unchanged(LOCK, registered)
    return registered


def issue(model, features, auxiliary):
    output, gate, gamma, reference = model.bank(*features, auxiliary)
    for role in ROLES:
        physical = output[role]
        if not np.isfinite(physical).all():
            raise ValueError("Nonfinite corrected hard command")
        hard = physical[:, 0].view(np.uint32)
        for i in (1, 2):
            inactive = gamma[role][:, i] == 0
            if not np.array_equal(physical[inactive, i].view(np.uint32), hard[inactive]):
                raise ValueError("A no-op trigger must preserve the entire original command bitwise")
            live = ~inactive
            unclipped = live & (gamma[role][:, i] < 1.)
            expected = reference[unclipped, 0, 0] / 2 if i == 2 else 0.
            if not np.allclose(physical[unclipped, i, 0, 0], expected, rtol=0., atol=2e-7):
                raise ValueError("The actual changed first longitudinal waypoint violates the prescribed target")
        base = np.broadcast_to(physical[:, [0], -1, :], physical[:, :, -1, :].shape).view(np.uint32)
        if not np.array_equal(physical[:, :, -1, :].view(np.uint32), base):
            raise ValueError("Changed terminal pose bit pattern")
    return np.stack([output[role] for role in ROLES], axis=1), np.stack([gate[role] for role in ROLES], axis=1), np.stack([gamma[role] for role in ROLES], axis=1), reference


def nav_facts(keys):
    from human_v2_reactive import HARD, HOME as BASE

    a = TASK / "runtime/edge-target-explore/human-same-anchor-ab/initial/TEST/e10-a00.json"
    b = checked(read(BASE / "selection.json")["exact_roles"][HARD]["TEST"])
    expected = [read(p) for p in (a, b)]
    return np.array([[stock[t] for stock in expected] for t in keys], dtype=np.float32), {"A": bind(a), "B": bind(b)}


def smoke():
    frozen = prepare()
    torch.set_num_threads(1)
    model = PrefixForward(frozen["same_nine_weights"])
    fixture = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    with np.load(fixture, allow_pickle=False) as sample:
        keys = sample["tokens"].tolist()
        original, proof = nav_facts(keys)
        data = [torch.from_numpy(sample[k]) for k in ("z", "query", "aux")]
        for i in range(len(keys)):
            z, q, h = (d[i:i + 1] for d in data)
            issued = issue(model, (z, q), h)[0]
            if not np.array_equal(issued[0, :, 0].view(np.uint32), original[i].view(np.uint32)):
                raise ValueError("The disabled common correction changed A or B's official signed physical command")
    mapper_train = mapper("TRAIN")
    src = frozen["ordinary_frozen"]["design"]["ordinary-low-speed"][:32]
    aux = array("TRAIN", "aux")
    selected = mapper_train.gather(np.asarray(src))
    frames = []
    for i, row in enumerate(src):
        inp = selected["z"][i:i + 1], selected["query"][i:i + 1]
        _, gate, gamma, _ = issue(model, inp, torch.from_numpy(np.array(aux[row:row + 1], copy=True)))
        frames.append({"row": row, "trigger": gate[0].tolist(), "actually_corrected": (gamma[0] > 0).tolist()})
    unchanged(HOME / "real-smoke.json", {"checked_nav_fixture": bind(fixture), "both_hard_controls_bitwise": proof,
              "same_physical_last_pose_and_active_first_pose": True, "NAVTEST_frames": len(keys), "real_training_low_speed": frames})
    print("real source engineering", len(keys), len(src), np.sum([row["trigger"] for row in frames], axis=0).tolist(), flush=True)


def source_specs(role, frozen):
    nav = frozen["ordinary_frozen"][role]
    recovery = frozen["offset_frozen"][role]
    checked(nav["signed_source_rows"])
    checked(recovery["roster"])
    checked(recovery["capture"])
    return [(kind, i) for kind in KINDS[:2] for i in nav[kind]] + [
        (kind, i) for kind in KINDS[2:] for i in recovery["paired_indices"]]


def ordinary_inputs(items):
    index = mapper("TRAIN")
    observed = index.gather(np.array(items))
    aux = array("TRAIN", "aux")
    future = array("TRAIN", "gt")
    tokens, sessions = (array("TRAIN", k) for k in ("token", "session"))
    for j, i in enumerate(items):
        yield (observed["z"][j:j + 1], observed["query"][j:j + 1], torch.from_numpy(np.array(aux[i:i + 1], copy=True)),
               np.array(future[i], copy=True), str(tokens[i]), str(sessions[i]))


def offset_inputs(role, kind, items):
    side = "clean" if kind == "offset-clean" else "moved"
    folder = offset.SOURCE / "captures" / role
    files = read(folder / "complete.json")["files"]
    memo = {name: np.load(folder / (name + ".npy"), allow_pickle=False, mmap_mode="r") for name in ("z", "q", "aux", "gt")}
    _, rows = offset.roster(role)
    j = offset.SCOPES.index(side)
    for i in items:
        src = rows[i]
        z, query, aux = offset.model_inputs(memo, i, side)
        if np.float32(src["initial_states"][j]["speed"][0]) != aux.numpy()[0, LONGITUDINAL_VELOCITY_SLOT] or "gt" not in files:
            raise ValueError("Moved input signed longitudinal speed or own time-matched future lost the original source binding")
        yield z, query, aux, np.array(memo["gt"][i, j], copy=True), src[side]["token"], src["recording"]


def part(role, chunk):
    frozen = read(LOCK)
    torch.set_num_threads(1)
    agent = PrefixForward(frozen["same_nine_weights"])
    items = defaultdict(list)
    for order, kind, row in chunk:
        items[kind].append((order, row))
    data = []
    for kind, cases in items.items():
        indices = [i for _, i in cases]
        if kind in KINDS[:2]:
            stream = ordinary_inputs(indices)
        else:
            stream = offset_inputs(role, kind, indices)
        for (order, row), (z, q, aux, gt, token, recording) in zip(cases, stream, strict=True):
            poses, gate, gamma, reference = issue(agent, (z, q), aux)
            data.append((order, kind, row, token, recording, float(aux[0, LONGITUDINAL_VELOCITY_SLOT]),
                         gt, reference[0], poses[0], gate[0], gamma[0]))
    return data


def export(role):
    frozen = prepare()
    checked(frozen["ordinary_future"])
    recovery = offset.SOURCE / "captures" / role
    files = read(checked(frozen["offset_frozen"][role]["capture"]))["files"]
    for k in ("z", "q", "aux", "gt"):
        expected = {"path": str((recovery / (k + ".npy")).relative_to(TASK)), "sha256": files[k]}
        checked(expected)
    specs = source_specs(role, frozen)
    indexed = [(j, kind, i) for j, (kind, i) in enumerate(specs)]
    workers = 7
    chunks = [indexed[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        data = sorted(row for block in pool.map(partial(part, role), chunks) for row in block)
    if len(data) != len(specs) or [(r[1], r[2]) for r in data] != specs:
        raise ValueError("Actual source commands disagree with the fixed observation roster")
    folder = HOME / PANELS[role]
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "observed-source.npz"
    keys = ("strata", "indices", "tokens", "recordings", "speed", "recorded_poses", "reference", "commands", "trigger", "gamma")
    columns = {name: np.array([r[i] for r in data]) for i, name in enumerate(keys, 1)}
    atomic_file(p, lambda f: np.savez(f, **columns))
    unchanged(folder / "source-export.json", {"source": bind(LOCK), "source_bank": bind(p), "cases": len(data),
              "gt_used_for_labels_only": True, "all_six_heads_share_the_three_BC_reference": True})
    print(role, len(data), {k: columns["trigger"][columns["strata"] == k].sum(0).tolist() for k in KINDS}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "smoke", "export"))
    parser.add_argument("--role", choices=tuple(PANELS))
    args = parser.parse_args()
    if args.step == "export":
        export(args.role)
    else:
        {"freeze": prepare, "smoke": smoke}[args.step]()
