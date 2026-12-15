"""Bound joint rankings of five driving candidates from the four public probe bits."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import combinations, product
from pathlib import Path

import numpy as np

from motion_symbolic import BOUNDS, OUT as SYMBOLIC, PAD, ROBUST, SOURCE, TASK, State, corner_margins, digest, load, read, roster, write, z3
from motion_symbolic_audit import cross_solver


OUT = TASK / "results/motion-decision-identification"
EPS = 1e-8
SLOTS = tuple(range(2, 7))


def make_solver(state, pad):
    solver = z3.SolverFor("QF_LRA")
    solver.set(timeout=5000)
    for var, (lo, hi) in zip(state.var.values(), BOUNDS):
        solver.add(var >= float(lo), var <= float(hi))
    solver.add(*[state.get(w, a).expr(y, pad) for w, a, y in state.obs])
    return solver


def test_signature(state, world, bits, initial, solvers, file_prefix):
    observations = list(state.obs) + [(world, action, b) for action, b in zip(SLOTS, bits)]

    def verify(geometry):
        geometry = np.asarray(geometry)
        if np.any(geometry < BOUNDS[:, 0]) or np.any(geometry > BOUNDS[:, 1]):
            return None
        margin = min(-y * corner_margins(state.paths[a], state.speeds[w], geometry) for w, a, y in observations)
        if margin > 1e-8:
            return {"result": "witness", "theta": geometry.tolist(), "min_margin_m": margin}
        return None

    if initial is not None:
        witness = verify(initial)
        if witness:
            return witness
    for pad, solver in solvers.items():
        solver.push()
        solver.add(*[state.get(world, a).expr(y, pad) for a, y in zip(SLOTS, bits)])
        result = solver.check()
        witness = None
        if result == z3.sat:
            model = solver.model()
            witness = verify([float(model.eval(v, model_completion=True).as_fraction()) for v in state.var.values()])
        if pad == PAD and result == z3.unsat:
            obligation = "(set-logic QF_LIRA)\n" + solver.to_smt2()
            solver.pop()
            if cross_solver(obligation) != "unsat":
                raise ValueError("The two solvers disagree on a removed joint pattern")
            dest = OUT / "proofs" / (file_prefix + ".smt2.gz")
            with gzip.open(dest, "wt") as f:
                f.write(obligation)
            return {"result": "excluded", "proof": dest.name}
        solver.pop()
        if witness:
            return witness
    return {"result": "retained_numeric_boundary"}


def classify(row):
    source, _, _ = load(row["panel"])
    i = row["idx"]
    old = read(SYMBOLIC / "full" / (row["id"] + ".json"))
    assert old["sha256"] == row["sha256"]
    paths = source["paths"][i, :7]
    state = State(paths, source["speeds"][i], old["obs"])
    solvers = {pad: make_solver(state, pad) for pad in (PAD, -ROBUST, -PAD)}
    worlds = []
    for world in range(2):
        marginal = {c["a"]: c["pred"] for c in old["cells"] if c["a"] in SLOTS and c["w"] == world}
        intervals = [(-1, 1) if marginal[a] == 0 else (marginal[a],) for a in SLOTS]
        all_margins = np.stack([state.get(world, a).margins(state.points) for a in SLOTS])
        records = {}
        for bits in product(*intervals):
            pattern = "".join(str(int(y == 1)) for y in bits)
            initial = None
            if len(state.points):
                feasible = np.minimum(state.base_slack, np.min(-np.asarray(bits)[:, None] * all_margins, axis=0))
                best = int(np.argmax(feasible))
                if feasible[best] > 1e-8:
                    initial = state.points[best]
            ident = f'{row["id"]}-{world}-{pattern}'
            records[pattern] = test_signature(state, world, bits, initial, solvers, ident)
        if not any(r["result"] == "witness" for r in records.values()):
            raise ValueError("The compatible version space lacks a verified interior witness")
        worlds.append({"marginal": [marginal[a] for a in SLOTS], "patterns": records})
    distances = np.linalg.norm(np.diff(paths[2:, :, :2], axis=1), axis=2).sum(axis=1)
    output = {**row, "distances": distances.tolist(), "worlds": worlds}
    dest = OUT / "blind" / (row["id"] + ".json")
    write(dest, output)
    return row["id"], digest(dest)


def comparison_bank(patterns, distances):
    safe = np.array([[int(ch == "0") for ch in p] for p in patterns])
    rewards = safe * distances
    orders = []
    for a, b in combinations(range(5), 2):
        delta = rewards[:, a] - rewards[:, b]
        orders.append(set(np.where(delta > EPS, 1, np.where(delta < -EPS, -1, 0)).tolist()))
    optimal = np.all(rewards >= rewards.max(axis=1, keepdims=True) - EPS, axis=0)
    return orders, set(np.flatnonzero(optimal).tolist())


def analyze():
    receipt = read(OUT / "blind-lock.json")
    totals = {"pooled": Counter(), "blind54": Counter(), "crossing": Counter()}
    details = []
    for row in roster():
        pathname = OUT / "blind" / (row["id"] + ".json")
        assert digest(pathname) == receipt["case_sha256"][row["id"]]
        item = read(pathname)
        distances = np.asarray(item["distances"])
        with np.load(SOURCE / row["panel"] / "verified-contacts.npz") as f:
            assert f["id"][row["idx"]] == row["id"]
            actual = f["actual"][row["idx"], :, 2:7]
        for world, data in enumerate(item["worlds"]):
            patterns = data["patterns"]
            retained = [p for p in patterns if patterns[p]["result"] != "excluded"]
            truth = "".join(str(int(k == 1)) for k in actual[world])
            assert truth in retained
            base, base_win = comparison_bank(patterns, distances)
            joint, joint_win = comparison_bank(retained, distances)
            gold, gold_win = comparison_bank([truth], distances)
            assert base_win <= joint_win <= gold_win
            counts = Counter(worlds=1, pair_count=len(base), certain_winner_independent=bool(base_win),
                             certain_winner_joint=bool(joint_win), new_winner_worlds=bool(joint_win) and not bool(base_win))
            counts.update("pattern_" + r["result"] for r in patterns.values())
            added = []
            for j, (a, b) in enumerate(combinations(range(5), 2)):
                s0, s1 = base[j], joint[j]
                assert gold[j] <= s1 <= s0
                independent_order = not {-1, 1} <= s0
                joint_order = not {-1, 1} <= s1
                new = joint_order and not independent_order
                counts.update(independent_weak=independent_order, joint_weak=joint_order, added_weak=new,
                              independent_singleton=len(s0) == 1, joint_singleton=len(s1) == 1,
                              both_individually_ambiguous=data["marginal"][a] == data["marginal"][b] == 0)
                if new:
                    assert data["marginal"][a] == data["marginal"][b] == 0
                    added.append({"actions_zero_based": [a, b], "possible_order": sorted(s1), "real_order": sorted(gold[j])})
            details.append({"id": row["id"], "panel": row["panel"], "group": row["group"], "world": world,
                            "counts": dict(counts), "new_pairs": added, "joint_winners": sorted(joint_win)})
            totals["pooled"].update(counts)
            totals[row["panel"]].update(counts)
    write(OUT / "summary.json", {"totals": {k: dict(v) for k, v in totals.items()}, "worlds": details,
                                 "blind_lock_sha256": digest(OUT / "blind-lock.json")})
    print(totals["pooled"], flush=True)


def freeze(jobs):
    (OUT / "proofs").mkdir(parents=True, exist_ok=True)
    (OUT / "blind").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        cases = dict(workers.map(classify, roster()))
    write(OUT / "blind-lock.json", {"case_sha256": cases, "code_sha256": digest(Path(__file__)),
                                   "protocol_sha256": digest(TASK / "notes/decision-identification.md")})
    print("Locked", len(cases), "cases", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("freeze", "score"))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    freeze(args.jobs) if args.stage == "freeze" else analyze()
