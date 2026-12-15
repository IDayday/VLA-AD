"""Force two native command alternatives at a matched late-reversal decision."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import hug_counterfactual as replay
from hug_control_audit import CTRL, NOMINEE, RECENT, ROOT
from local_locomotion import chords
from transfer_new import digest, read, unchanged


OUT = ROOT / "late-reversal"
REGISTER = replay.TASK / "research/edge-hug-late-reversal-probe.md"
PARENT = RECENT / CTRL / NOMINEE / "full/episodes" / NOMINEE
STRONG = ROOT / "paired-compact-nominee.json"
HARD = "same-epsilon-hard"
DIRECT = "drivor-mean"
PRESET = "behavior-pull-e80-r400"


def select():
    a = read(STRONG)
    if (a["episodes"] != 436 or a["identical_initial_observation"] != 436
            or a["metrics"]["hdscore"]["ci95"][1] >= 0):
        raise ValueError("The strong-direct native evidence does not admit this diagnosis")
    eligible = []
    for row in a["scenario_rows"]:
        if not row["control"]["completed_90p"] or row["nominee"]["completed_90p"]:
            continue
        case = PARENT / row["scenario"]
        p = case / "EDGE_TRACE.json"
        if digest(p) != row["trace_receipts"][0] or digest(case/"COMPLETE.json") != row["native_receipts"][0]:
            raise ValueError("Changed previously accepted nominal scene")
        trace = read(p)["steps"]
        action = np.asarray([step["native_plan"] for step in trace],dtype=np.float32)
        speed = np.asarray([step["aux"][16] for step in trace])
        sign = (chords(action)[0][:,:2] < -.02).any(1)
        indices = [j for j in range(4,len(speed)) if sign[j] and (speed[j:min(j+8,len(speed))]<-.10).any()]
        if not indices:
            continue
        eligible.append({"scenario": row["scenario"], "reconstruction": row["reconstruction"], "source": row["dataset"],
                         "difficulty": row["mode"], "step": indices[0], "native_reference":row["native_receipts"][0],
                         "native_reference_trace":row["trace_receipts"][0]})
    order=lambda r:(r["step"],r["source"],r["difficulty"],r["scenario"])
    eligible.sort(key=order)
    picked, used, sources = [], set(), set()
    for diversify in (True, False):
        for r in eligible:
            if r["reconstruction"] in used or (diversify and r["source"] in sources):
                continue
            picked.append(r); used.add(r["reconstruction"]); sources.add(r["source"])
            if len(picked)==8:break
        if len(picked)==8:break
    if len(picked)<2:
        raise ValueError("Fewer than two actual late-reversal reconstructions meet the locked criterion")
    unchanged(OUT / "selected.json", {"status":"SELECTED_FIXED_DIVERGENCES", "audit":digest(STRONG), "study":digest(REGISTER),
              "cases":picked,"total_eligible":len(eligible),"nominee_after_both":PRESET,"forced":[HARD,DIRECT]})
    print(len(eligible),[(p["scenario"],p["step"]) for p in picked[:2]],flush=True)


def configure():
    replay.OUT = OUT
    replay.RESEARCH = REGISTER
    replay.HARD = NOMINEE
    replay.COMMON = PRESET
    replay.CONTROL = HARD
    replay.GATED = DIRECT
    replay.HOME = replay.HOME / "isolated"

    main_trace = replay.simulator_run.trace_simulator

    @contextmanager
    def old_prefix(simulator, actor):
        import gymnasium

        case = next(x for x in read(OUT/"selected.json")["cases"] if x["scenario"]==actor.scenario)
        _, fixed = replay.original_reference(case)
        with main_trace(simulator, actor):
            make = gymnasium.make
            request = actor.request

            def observed(expected, *args):
                reply = request(expected, *args)
                k = len(actor.steps)-1
                if expected=="STEP" and k<case["step"]:
                    historic=fixed["steps"][k]
                    plan=np.asarray(historic["control_waypoints"],dtype=np.float32)
                    for key in ("native_plan","control_waypoints"):
                        reply["trace"][key]=historic[key]
                    reply["plan"]=plan
                return reply

            def environment(*args, **kwargs):
                env=make(*args,**kwargs)
                native_step=env.step

                def applied(action):
                    k=len(actor.applied)
                    if k<case["step"]:
                        action={name:fixed["applied"][k][name] for name in ("acc","steer_rate")}
                    return native_step(action)

                env.step=applied
                return env

            gymnasium.make=environment
            actor.request=observed
            try:
                yield
            finally:
                gymnasium.make=make
                actor.request=request

    replay.simulator_run.trace_simulator = old_prefix


def run(stage):
    configure()
    replay.launch(stage)
    p = OUT / stage / "paired.json"
    report = read(p)
    a = read(STRONG)
    by_episode={r["scenario"]:r for r in a["scenario_rows"]}
    rows=[]
    for row in report["cases"]:
        r=dict(row)
        comparison=r.pop("scores_hard_and_gated")
        r["forced_scores"]={HARD:comparison[0],DIRECT:comparison[1]}
        r["original_nominee"]={k:by_episode[r["case"]["scenario"]]["nominee"][k] for k in ("hdscore","rc","nc","dac","ttc","c","pdms")}
        rows.append(r)
    unchanged(OUT/stage/"accepted-reversal-diagnostic.json",{"status":report["status"],"branches":[HARD,DIRECT],
              "native_pair":digest(p),"study":digest(REGISTER),"statistics":"target-selected exploratory native interventions",
              "episodes":rows})


def motion():
    home = OUT / "probe"
    proof = home / "accepted-reversal-diagnostic.json"
    result = read(proof)
    rows = []
    for episode in result["episodes"]:
        case = episode["case"]
        scen, pivot = case["scenario"], case["step"]
        historic_trace = PARENT / scen / "EDGE_TRACE.json"
        if digest(historic_trace) != case["native_reference_trace"]:
            raise ValueError("Changed original observation trace")
        historic = read(historic_trace)
        branches = {"original": historic}
        recorded_hashes = {}
        for tag, arm, sha in zip(("hard", "gated"), (HARD, DIRECT), episode["native_receipts"], strict=True):
            root = home / "episodes" / scen / tag
            if digest(root / "COMPLETE.json") != sha:
                raise ValueError("Changed native intervention receipt")
            p = root / "EDGE_TRACE.json"
            branches[arm] = read(p)
            recorded_hashes[arm] = digest(p)
        identity = {}
        windows = {}
        horizon = min(8, *(len(trace["steps"])-pivot-1 for trace in branches.values()))
        if horizon < 1:
            raise ValueError("Native continuation absent at the branching step")
        for arm, trace in branches.items():
            obs = trace["steps"]
            identity[arm] = {}
            for field in replay.IDENTITY_FIELDS:
                matched = [obs[i][field] == historic["steps"][i][field] for i in range(pivot+1)
                           if field in obs[i] and field in historic["steps"][i]]
                identity[arm][field] = {"recorded_steps": len(matched), "matched_steps": sum(matched)}
            action = trace["applied"][pivot]
            speed = np.asarray([s["aux"][16] for s in obs[pivot+1:pivot+horizon+1]])
            plan = np.asarray(obs[pivot]["native_plan"], np.float32)[None]
            fore, _ = chords(plan)
            windows[arm] = {"steps": len(obs), "speed_next_decisions_m_s": speed.tolist(),
                            "negative_speed_count": int((speed < -.10).sum()),
                            "pivot_forecast_first_two_m": fore[0,:2].astype(float).tolist(),
                            "pivot_acceleration_m_s2": action["acc"], "pivot_steer_rate": action["steer_rate"]}
        rows.append({"scenario": scen, "pivot": pivot, "native_receipts": episode["native_receipts"],
                     "historical_and_replayed_identity": identity, "replay_traces": recorded_hashes,
                     "common_observed_horizon": horizon, "motion": windows})
    unchanged(home / "motion-audit.json", {"branches": digest(proof), "episodes": rows})
    print([(r["scenario"], r["motion"]) for r in rows], flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("select","probe","expand","motion"))
    a=parser.parse_args()
    if a.action=="select":
        select()
    elif a.action=="motion":
        motion()
    else:
        run(a.action)
