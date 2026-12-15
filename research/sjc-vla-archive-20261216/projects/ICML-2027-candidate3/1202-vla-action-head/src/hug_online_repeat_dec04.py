"""Repeat ID-selected three-arm HUGSIM episodes on their original physical cards."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import os
import subprocess
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np

from dec04_node import NODE, require_pod
import hug_online_dec04 as online
import spatial_vlm_hug_run as spatial
import zero_hug_protocol as protocol
import zero_hug_run as native

SOURCE = online.RUNS / "full"
PLAN = online.RUNS / "full-plan.json"
ROOT = online.RUNS / "repeatability"
ROSTER = ROOT / "PANEL.json"
WORLD = 16
KEYS = ("camera_sha256", "input_state_sha256", "prefix_sha256", "menu_score_sha256",
        "choice", "native_plan", "submitted", "acceleration", "steer_rate", "ego_pose")


def register():
    from scipy.optimize import linear_sum_assignment

    plan = protocol.read(PLAN)
    placement = {i:(wave, rank, step) for wave in range(1, 29) for rank in range(WORLD)
                 for step, i in enumerate(spatial.assigned(plan, rank, WORLD, wave))}
    groups = defaultdict(list)
    for i, case in enumerate(plan["cases"]):
        key = f'c3-hug-replay-v1|{case["scenario_id"]}|{case["noise"]}'
        groups[case["reconstruction"]].append((hashlib.sha256(key.encode()).hexdigest(), i))
    assert len(placement) == len(plan["cases"]) == 2180 and len(groups) == 81
    chosen = []
    for group in sorted(groups):
        salt, index = min(groups[group])
        wave, rank, step = placement[index]
        chosen.append({"case":plan["cases"][index], "index":index, "wave":wave, "rank":rank,
                       "order":list(online.order(index, WORLD)), "selection_sha256":salt, "within_wave":step})
    assert set(r["rank"] for r in chosen) == set(range(16))
    domains = sorted({r["case"]["dataset"] for r in chosen})
    slot = [d for d in domains for _ in range(4)]
    ordered = sorted(chosen, key=lambda r: r["selection_sha256"])
    costs = np.full((16, 16), 1000, dtype=np.int64)
    picks = {}
    for ordinal, row in enumerate(ordered):
        for col, domain in enumerate(slot):
            coord = row["rank"], col
            if row["case"]["dataset"] == domain and coord not in picks:
                costs[coord] = ordinal
                picks[coord] = row
    ranks, assigned = linear_sum_assignment(costs)
    assert max(costs[ranks, assigned]) < 1000
    fallback = [picks[r, c] for r, c in zip(ranks, assigned)]
    assert len({r["case"]["reconstruction"] for r in fallback}) == 16
    protocol.write(ROSTER, {"status":"FROZEN_ID_ONLY_PANEL", "plan":protocol.fingerprint(PLAN),
                           "rule":"lowest SHA-256 of c3-hug-replay-v1|scenario_id|noise per reconstruction",
                           "fallback_rule":"minimum total digest rank, one case per original rank, four per domain",
                           "panels":{"81":chosen,"16":fallback}}, immutable=True)


def panel(name):
    receipt = protocol.read(ROSTER)
    assert receipt["plan"] == protocol.fingerprint(PLAN)
    rows = receipt["panels"][name]
    assert len(rows) == int(name) and len({r["case"]["reconstruction"] for r in rows}) == len(rows)
    assert {r["rank"] for r in rows} == set(range(WORLD))
    return rows


def source_binding():
    coverage = SOURCE / "COVERAGE.json"
    release = SOURCE / "RELEASE.json"
    proof = protocol.read(coverage)
    outcome = protocol.read(release)
    assert (proof["status"], proof["pairs"], proof["episodes"], proof["plan_sha256"]) == (
        "PASS_HUGSIM_STREAMING_COVERAGE", 2180, 6540, protocol.digest(PLAN))
    assert outcome["status"] == "PASS" and outcome["coverage"] == protocol.fingerprint(coverage)
    return {"coverage":protocol.fingerprint(coverage), "release":protocol.fingerprint(release)}


def receipt(out, row, original):
    sha = protocol.digest(PLAN)
    wave = row["wave"] if original else 0
    stage = out / "proof" / f"wave-{wave:02d}"
    rank = stage / f'rank-{row["rank"]:02d}'
    audit = protocol.read(rank / f'pair-{row["index"]:04d}.json')
    device = protocol.read(rank / "DEVICE.json")
    folder = native.pair_root(out, row["case"])
    path = folder / "PAIR.json"
    rec = protocol.read(path)
    assert device["plan_sha256"] == rec["plan_sha256"] == sha
    assert device["device"] == rec["device"]
    assert rec["case"] == row["case"] and rec["index"] == row["index"]
    assert rec["execution_order"] == row["order"] and protocol.digest(path) == audit["pair_sha256"]
    assert set(rec["episodes"]) == set(online.ARMS) and rec["status"] == "COMPLETE_SAME_DEVICE_HUGSIM_PAIR"
    return folder, rec, device


def worker(args):
    require_pod()
    rank = args.rank
    rows = sorted((r for r in panel(args.panel) if r["rank"] == rank),
                  key=lambda r: (r["wave"], r["within_wave"]))
    assert rows
    original_devices = [receipt(SOURCE, r, True)[2] for r in rows]
    assert len({d["device"]["accelerator_identity"] for d in original_devices}) == 1
    cold = native.gpu_identity(args.slot)
    assert {k:original_devices[0]["device"][k] for k in cold} == cold

    def assigned(config, worker_rank, world, wave):
        assert worker_rank == rank and wave == 0 and world == WORLD
        assert all(config["cases"][r["index"]] == r["case"] for r in rows)
        return [r["index"] for r in rows]

    with patch.object(spatial, "assigned", assigned):
        online.worker(args, PLAN, ROOT / args.panel, WORLD)


def launch(name):
    require_pod()
    source = source_binding()
    rows = panel(name)
    for ref in protocol.read(PLAN)["sources"]:
        protocol.assert_file(ref)
    out = ROOT / name
    slots = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(slots)) == len(slots) == WORLD
    stage = out / "proof/wave-00"
    stage.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    children = []
    for rank, slot in enumerate(slots):
        cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "worker", "--panel", name,
               "--rank", str(rank), "--slot", slot]
        with (stage / f"rank-{rank:02d}.log").open("a") as log:
            children.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                             env={**os.environ, "CUDA_VISIBLE_DEVICES":slot}))
    errors = {rank:code for rank, proc in enumerate(children) if (code := proc.wait())}
    if errors:
        raise RuntimeError(f"Repeated HUGSIM worker errors {errors}. See {stage}")
    checked = {}
    identities = set()
    for row in rows:
        _, original, before = receipt(SOURCE, row, True)
        _, repeated, after = receipt(out, row, False)
        stage_rank = stage / f'rank-{row["rank"]:02d}'
        done = protocol.read(stage_rank / "PASS.json")
        assert done["status"] == "PASS" and row["index"] in done["indices"]
        assert before["device"] == after["device"]
        assert {k:v for k,v in before["runtime"].items() if k != "map_cache"} == {
            k:v for k,v in after["runtime"].items() if k != "map_cache"}
        identities.add(after["device"]["accelerator_identity"])
        checked[str(row["index"])] = {"original":original["episodes"],"repeat":repeated["episodes"]}
    assert len(identities) == WORLD
    protocol.write(out / "COVERAGE.json", {"status":"PASS", "node":NODE, "ids":checked,
                                          "episodes":len(checked)*3,"panel":protocol.fingerprint(ROSTER),
                                          "source":source,"wall_seconds":monotonic()-start,
                                          "outcomes_used_for_acceptance":False}, immutable=True)


def episode(folder, rec, arm):
    ref = rec["episodes"][arm]
    complete = folder / ref["path"]
    assert complete.is_relative_to(folder) and protocol.digest(complete) == ref["sha256"]
    proof = protocol.read(complete.with_name("BLIND.json"))
    traces = complete.with_name("DECISIONS.json")
    metrics = complete.with_name("OFFICIAL_METRICS.json")
    assert protocol.digest(traces) == proof["assets"]["DECISIONS.json"]
    assert protocol.digest(metrics) == proof["assets"]["OFFICIAL_METRICS.json"]
    trace = protocol.read(traces)
    assert len(trace) == proof["frames"]
    return trace, protocol.read(metrics)["hdscore"]


def compare(name):
    out = ROOT / name
    rows = panel(name)
    coverage = out / "COVERAGE.json"
    verified = protocol.read(coverage)
    assert verified["status"] == "PASS" and verified["episodes"] == 3*len(rows)
    assert verified["source"] == source_binding() and verified["panel"] == protocol.fingerprint(ROSTER)
    audit = []
    for row in rows:
        origdir, before, _ = receipt(SOURCE, row, True)
        repdir, after, _ = receipt(out, row, False)
        assert verified["ids"][str(row["index"])] == {"original":before["episodes"], "repeat":after["episodes"]}
        summaries = {}
        for arm in online.ARMS:
            old, old_score = episode(origdir, before, arm)
            new, new_score = episode(repdir, after, arm)
            assert old[0]["timestamp_us"] == new[0]["timestamp_us"]
            difference = {k:next((i for i, (a,b) in enumerate(zip(old,new)) if a[k]!=b[k]),None) for k in KEYS}
            summaries[arm] = {"hdscore_original":old_score, "hdscore_repeat":new_score,
                              "first_disagreement_step":difference, "original_steps":len(old),"repeated_steps":len(new)}
        audit.append({"index":row["index"],"case":row["case"],"arms":summaries})
    draws = np.random.default_rng(20261204).integers(0,len(audit),size=(4096,len(audit)))
    scores = np.asarray([[[a["arms"][arm][f"hdscore_{k}"] for arm in online.ARMS]
                          for k in ("original","repeat")] for a in audit])
    change = scores[:,1,:] - scores[:,0,:]
    ci = lambda x: np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist()
    arms = {}
    for j,arm in enumerate(online.ARMS):
        values = change[:,j]
        first = {key: Counter("all_common_steps_match" if r["arms"][arm]["first_disagreement_step"][key] is None
                              else str(r["arms"][arm]["first_disagreement_step"][key]) for r in audit) for key in KEYS}
        arms[arm] = {"original_mean":float(scores[:,0,j].mean()), "repeat_mean":float(scores[:,1,j].mean()),
                     "delta_mean":float(values.mean()), "delta_mean_ci95":ci(values),
                     "absolute_delta_mean":float(np.abs(values).mean()), "absolute_delta_mean_ci95":ci(np.abs(values)),
                     "absolute_delta_p50":float(np.median(np.abs(values))),
                     "absolute_delta_p90":float(np.quantile(np.abs(values),.9)),
                     "exact_hdscore_matches":int(np.count_nonzero(values==0)),
                     "first_divergence_counts":first}
    effect = {arm:{"original":float((scores[:,0,j]-scores[:,0,0]).mean()),
                   "repeat":float((scores[:,1,j]-scores[:,1,0]).mean()),
                   "repeat_minus_original_contrast_ci95":ci(change[:,j]-change[:,0])}
              for j,arm in enumerate(online.ARMS) if j}
    protocol.write(out / "RESULTS.json", {"status":"PASS", "coverage":protocol.fingerprint(coverage),
                                          "panel_scope":name,"arm_statistics":arms,"online_effect":effect,
                                          "per_case":audit,"bootstrap_cluster":"one episode set per reconstruction"},
                   immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register","launch","worker","compare"))
    parser.add_argument("--panel", choices=("81","16"), default="81")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--slot")
    args = parser.parse_args()
    args.wave = 0
    if args.action == "register":
        register()
    elif args.action == "worker":
        worker(args)
    else:
        (launch if args.action == "launch" else compare)(args.panel)
