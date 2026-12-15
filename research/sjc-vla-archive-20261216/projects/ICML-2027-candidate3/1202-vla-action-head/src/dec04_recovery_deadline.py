"""Time the base and reconstructed actions in the same real request after a state loss."""
import hashlib
import time
from collections import Counter

import numpy as np

from dec04_interrupted_memory import DEST, chains
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha


PANEL = DEST / "TUNE-dev"
OUT = DEST / "deadline-dsw"
REG = ROOT / "notes/recovery-deadline-dec04.md"
BUDGETS = (500, 750, 1000)


def panel():
    support = PANEL / "support.npz"
    if sha(support) != read(PANEL / "support.json")["support_sha256"]:
        raise ValueError("The registered development emissions changed")
    with np.load(support) as a:
        s = {k: a[k] for k in a.files}
    order = sorted(range(len(s["edges"])), key=lambda e: hashlib.sha256(
        ("dec04-recovery-deadline/" + s["token"][s["edges"][e, 1]]).encode()).digest())
    uniform = order[:24]
    distinct = [e for e in order[24:] if s["r01"][s["edges"][e, 1]] != s["base_slot"][s["edges"][e, 1]]][:12]
    if len(uniform) != 24 or len(distinct) != 12:
        raise ValueError("Deadline development panel lacks enough eligible edges")
    return s, [("uniform", e) for e in uniform] + [("differences", e) for e in distinct]


def score_pairs(s):
    path = PANEL / "rewards.npz"
    if sha(path) != read(PANEL / "rewards.json")["rewards_sha256"]:
        raise ValueError("Native reward table changed")
    with np.load(path) as d:
        for key in ("token", "edges", "edge_index", "old_slot", "new_slot"):
            np.testing.assert_array_equal(d[key], s[key])
        scores = {(int(e), int(i), int(j)): float(v) for e, i, j, v in
                  zip(d["edge_index"], d["old_slot"], d["new_slot"], d["pair_score"], strict=True)}
    chosen = s["base_slot"].copy()
    for _, path in chains(len(chosen), s["edges"]):
        for e in path:
            i, j = s["edges"][e]
            chosen[j] = s["t01"][e, chosen[i]]
    return scores, chosen


def measure():
    import torch
    from credit_inertia_agentinput_export import load_request, requests
    from recovering_driving_agent import RecoveringDrivingAgent

    class TimedAgent(RecoveringDrivingAgent):
        def emit(self, entry, prior=False):
            output = super().emit(entry, prior)
            if not prior:
                self.when_base_ready = time.perf_counter_ns()
                self.base_action = int(output[0])
            return output

    s, samples = panel()
    OUT.mkdir(exist_ok=True)
    roster = [{"cohort": kind, "edge": e, "token": str(s["token"][s["edges"][e, 1]])} for kind, e in samples]
    atomic_json(OUT / "roster.json", {"registration": sha(REG), "requests": roster})
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    catalog = {r["token"]: r for r in requests("TUNE-dev")}
    inputs = {row["token"]: load_request(catalog[row["token"]])[0] for row in roster}
    agent = TimedAgent(beta=.01, runtime=OUT / "runtime")
    agent.initialize()
    for row in roster[:2]:
        agent.discard_memory()
        agent.compute_trajectory(inputs[row["token"]])
    rows = []
    for index, seq in enumerate((roster, reversed(roster))):
        for row in seq:
            token = row["token"]
            agent.discard_memory()
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            trajectory = agent.compute_trajectory(inputs[token])
            done = time.perf_counter_ns()
            if not start < agent.when_base_ready <= done:
                raise ValueError("Incorrect timing milestones")
            np.testing.assert_array_equal(trajectory.poses, agent.tracker.vocabulary[agent.previous_action].astype(np.float32))
            rows.append({**row, "repeat": index, "base_action": agent.base_action, "reconstruction_action": agent.previous_action,
                         "base_ms": (agent.when_base_ready-start)/1e6, "reconstruction_ms": (done-start)/1e6})
    atomic_json(OUT / "timings.json", {"status": "PASS", "registration": sha(REG), "roster": sha(OUT/"roster.json"),
               "device": torch.cuda.get_device_name(0), "torch_version": str(torch.__version__), "rows": rows})


def summarize():
    s, _ = panel()
    rewards, intact = score_pairs(s)
    log = read(OUT/"timings.json")
    if log["registration"] != sha(REG) or log["roster"] != sha(OUT/"roster.json"):
        raise ValueError("Timing study registration differs")
    result = {}
    for kind, count in (("uniform", 24), ("differences", 12)):
        rows = [r for r in log["rows"] if r["cohort"] == kind]
        if len(rows) != 2*count or len({r["token"] for r in rows}) != count:
            raise ValueError("Incomplete paired measurements")
        raw_matches = []
        for r in rows:
            e = r["edge"]
            i, j = s["edges"][e]
            old = int(intact[i])
            values = {}
            for name in ("base", "reconstruction"):
                slots = np.flatnonzero(s["ids"][j] == r[name+"_action"])
                values[name] = rewards.get((e, old, int(slots[0]))) if len(slots) == 1 else None
            r["native_pair_scores"] = values
            raw_matches.append(r["reconstruction_action"] == int(s["ids"][j, s["r01"][j]])
                               and r["base_action"] == int(s["ids"][j, s["base_slot"][j]]))
        times = {name: np.quantile([r[name+"_ms"] for r in rows], [.5,.95]).tolist() for name in ("base","reconstruction")}
        result[kind] = {"requests": count, "observations": len(rows), "median_p95_ms": times,
                        "matching_archived_pair_actions": sum(raw_matches), "deadlines": {}}
        for limit in BUDGETS:
            support = Counter()
            effects = []
            for r in rows:
                source = "reconstruction" if r["reconstruction_ms"] <= limit else "base" if r["base_ms"] <= limit else "no_new_command"
                support[source] += 1
                vals = r["native_pair_scores"]
                if source != "no_new_command" and vals[source] is not None and vals["base"] is not None:
                    effects.append(vals[source] - vals["base"])
                    support["different_eligible_actions"] += int(source=="reconstruction" and r["base_action"]!=r["reconstruction_action"])
            result[kind]["deadlines"][str(limit)] = {"counts": dict(support), "native_pairs": len(effects),
                    "mean_observed_minus_base_points_on_joint_support": 100*float(np.mean(effects)) if effects else None}
    atomic_json(OUT/"PASS.json", {"status":"PASS", "device":log["device"], "timings":sha(OUT/"timings.json"),
               "registration":sha(REG), "timing_origin":"official sensor input already decoded", "by_cohort":result})
    print(result, flush=True)


if __name__ == "__main__":
    measure()
    summarize()
