"""Freeze the same held TRAIN sessions and reuse physical directions across tree cuts."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import os

import numpy as np
from scipy.cluster.hierarchy import cut_tree

from build_banks import Sources, ROOT, read, ref, write

PHYSICAL = ROOT.parent / "1106-il_v2_core_ablations_batch16/resources/PHYSICAL_INPUTS.json"


def session_fold(src, session):
    return int(src.original["folds"].get(session, int(sha256(session.encode()).hexdigest()[:8], 16) % 5))


def token_order(key, value):
    return (sha256(f"{key}|{value}".encode()).hexdigest(), value)


def freeze(out):
    src = Sources()
    physical = read(PHYSICAL)
    cases = read(physical["cases"]["path"])["cases"]
    sessions = defaultdict(list)
    for c in cases:
        if c["population"] == "TRAIN" and session_fold(src, c["session"]) == 0:
            sessions[c["session"]].append(c["global_index"])
    chosen = []
    count = 0
    for session in sorted(sessions, key=lambda s: token_order(2026111924, s)):
        chosen.append(session)
        count += len(sessions[session])
        if count >= 2048:
            break
    ids = sorted(i for s in chosen for i in sessions[s])
    tokens = {cases[i]["token"] for i in ids}
    assert all(not cases[i]["previous"] or cases[i]["previous"] in tokens for i in ids)
    candidates = [np.zeros(384, np.float32)]
    places = {candidates[0].tobytes(): 0}
    cuts = []
    for bank_file in sorted((ROOT / "libraries").glob("panel_*/COMPLETE.json")):
        meta = read(bank_file)
        with np.load(meta["library"]["path"], allow_pickle=False) as bank:
            k = meta["K"]
            tree = bank["tree"]
            n = len(tree) + 1
            height = [float(tree[n-k-1, 2]), float(tree[n-k, 2])]
            slots = []
            for delta in bank["delta"]:
                key = delta.tobytes()
                if key not in places:
                    places[key] = len(candidates)
                    candidates.append(delta.copy())
                slots.append(places[key])
        cuts.append(dict(method=meta["detail"]["method"], K=k, height=height,
                         arm_ids=slots, panel_bank=ref(bank_file), clusters=meta["groups"]))
    assert len(cuts) == 16 and {r["method"] for r in cuts} == {"average", "ward"}
    out.mkdir(parents=True, exist_ok=False)
    path = out / "DELTAS.npy"
    np.save(path, np.stack(candidates))
    write(out / "COMPLETE.json", dict(status="FROZEN_B23_HIERARCHY_TRAIN_PANEL",
          seed=2026111924, held_fold=0, sessions=chosen, scene_indices=ids, scenes=len(ids),
          distinct_candidates=len(candidates), delta=ref(path), cuts=cuts, complete_sessions=True,
          original_candidates=sum(len(c["arm_ids"])-1 for c in cuts), only_TRAIN=True))


def decide(manifest_path, results, out):
    from s0_feedback_v2 import common
    common.environment(f"hierarchy_decide/{os.getpid()}", "v2")
    from b13_v2_policy_math import oracle, compose
    from merge_s0 import edge_table

    manifest = read(manifest_path)
    cases = read(read(PHYSICAL)["cases"]["path"])["cases"]
    ids = manifest["scene_indices"]
    disk = {int(p.stem): p for p in results.glob("rank*/*.npz")}
    assert set(disk) == set(ids)
    records = []
    for i in ids:
        with np.load(disk[i], allow_pickle=False) as data:
            assert int(data["index"]) == i
            records.append({key: data[key] for key in ("terms", "states", "start_time")})
    to_local = {cases[i]["token"]: j for j, i in enumerate(ids)}
    previous = np.array([to_local[cases[i]["previous"]] if cases[i]["previous"] else -1 for i in ids])
    table = []
    result = out / "scores"
    result.mkdir(parents=True, exist_ok=False)
    for cut in manifest["cuts"]:
        arms = cut["arm_ids"]
        k = len(arms)
        terms = np.stack([r["terms"][arms] for r in records])
        edge = np.zeros((len(ids), 1, k, k), np.uint8)
        for i, p in enumerate(previous):
            if p >= 0:
                edge[i] = edge_table(records[i]["states"][arms], records[p]["states"][arms],
                                     float(records[i]["start_time"] - records[p]["start_time"]))
        base = compose(terms, edge, previous, np.zeros(len(ids), np.int64))
        assert np.max(np.abs(base[:,0] - [cases[i]["base_own"][0] for i in ids])) < 1e-8
        chosen, scores = oracle(terms, edge, previous)
        path = result / f"{cut['method']}_k{cut['K']}.npz"
        np.savez(path, indices=ids, selected=chosen, oracle=scores, base=base)
        table.append(dict(cut, oracle=float(scores.mean()), base=float(base.mean()), values=ref(path)))
    src = Sources()
    winners = []
    for method in ["average", "ward"]:
        group = [r for r in table if r["method"] == method]
        best = max(r["oracle"] for r in group)
        winner = min((r for r in group if r["oracle"] >= best - .10), key=lambda r: r["K"])
        k = winner["K"]
        canonical = ROOT / "libraries" / f"{method}_k32"
        if k != 32:
            with np.load(canonical / "LIBRARY.npz", allow_pickle=False) as library:
                tree = library["tree"]
            lab = cut_tree(tree, n_clusters=[k])[:,0]
            src.publish(f"{method}_k{k}", lab, {"method": method, "selected_from_train_panel": True}, tree=tree)
        winners.append(dict(method=method, bank=f"{method}_k{k}", K=k, oracle=winner["oracle"],
                            panel_oracle_gap=best-winner["oracle"], reuses_K32=k == 32))
    write(out / "COMPLETE.json", dict(status="FROZEN_B23_HIERARCHY_CUTS",
          winners=winners, all_cuts=table, same_TRAIN_panel=ref(manifest_path), uses_TUNE_or_TEST=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["freeze", "decide"])
    p.add_argument("out", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--results", type=Path)
    a = p.parse_args()
    if a.mode == "freeze":
        freeze(a.out)
    else:
        decide(a.manifest, a.results, a.out)
