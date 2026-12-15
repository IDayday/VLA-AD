"""Compare prior base selections and prior issued actions in native HUGSIM."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
import os
import subprocess
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np

import dec04_node
import hug_online_dec04 as stream
import hug_online_repeat_dec04 as repeat
import spatial_vlm_hug_run as spatial
import zero_hug_protocol as protocol
import zero_hug_run as native

HERE = Path(__file__).resolve()
ROOT = stream.RUNS / "prior-source"
BETAS = {"tracked": 0., "prior-base-001": .01, "prior-issued-001": .01}
ARMS = tuple(BETAS)
SOURCE_ARM = dict(zip(stream.ARMS, ("tracked", "prior-issued-001", "prior-base-001")))


class PriorPolicy(stream.StreamingPolicy):
    def begin(self, scenario, noise, arm):
        super().begin(scenario, noise, arm)
        self.previous_base = None
        self.previous_actual = None

    def step(self, image, info, step):
        from zero_hug_actor import to_hugsim

        last_base = self.previous_base
        last_actual = self.previous_actual
        if self.online_arm == "prior-base-001" and last_actual is not None:
            old, pose, _, _ = last_actual
            submitted = to_hugsim(self.tracker.vocabulary[last_base], "action_head", .1)
            self.previous_issued = old, pose, last_base, submitted
        response = super().step(image, info, step)
        response["previous_base"] = last_base
        response["previous_actual"] = last_actual[2] if last_actual is not None else None
        response["reference_kind"] = self.online_arm if response["reference"] else None
        if BETAS[self.online_arm]:
            self.previous_base = response["base_choice"]
            self.previous_actual = self.previous_issued
        return response


class PriorActor(stream.StreamingActor):
    def __init__(self, plan, private):
        with patch.object(stream, "HERE", HERE):
            super().__init__(plan, private)


def stage_for(scope):
    return ROOT / scope / "proof/wave-00"


def config_for(scope):
    return ROOT / f"{scope}-plan.json"


def register():
    for scope, name, source_scope in (("single", None, "single"), ("gate", "16", "gate"), ("full", "81", "full")):
        source = stream.RUNS / f"{source_scope}-plan.json"
        body = protocol.read(source)
        if name is None:
            prior = [{"case":body["cases"][0], "rank":0, "order":list(stream.order(0, 1))}]
        else:
            prior = sorted(repeat.panel(name), key=lambda r: (r["rank"], r["wave"], r["within_wave"]))
        body.update(cases=[r["case"] for r in prior], ranks=[r["rank"] for r in prior],
                    orders=[[SOURCE_ARM[arm] for arm in r["order"]] for r in prior],
                    policies=list(ARMS), betas=BETAS, development_target_results_read=False,
                    sources=[*body["sources"], protocol.fingerprint(HERE), protocol.fingerprint(repeat.ROSTER)],
                    reference_semantics={"prior-base-001":"base winner computed under own previous full observation",
                                         "prior-issued-001":"actually issued winner on own branch"},
                    original_plan=protocol.fingerprint(source))
        protocol.write(config_for(scope), body, immutable=True)


def inspect_pair(folder, pair, world, plan):
    from tracking_geometry import load_vocabulary
    from zero_hug_actor import to_hugsim

    bank = native._get_vocabulary(load_vocabulary)
    row = pair["index"]
    assert pair["execution_order"] == plan["orders"][row] and pair["case"] == plan["cases"][row]
    first, support = set(), {}
    for arm, beta in BETAS.items():
        ref = pair["episodes"][arm]
        path = (folder / ref["path"]).resolve()
        assert path.is_relative_to(folder) and protocol.digest(path) == ref["sha256"]
        package = protocol.read(path.with_name("BLIND.json"))
        trace_file = path.with_name("DECISIONS.json")
        assert package["assets"]["DECISIONS.json"] == protocol.digest(trace_file)
        assert package["policy"] == arm and package["case"] == pair["case"]
        assert package["plan_sha256"] == pair["plan_sha256"] and package["device"] == pair["device"]
        assert package["controller"] == plan["controller"]
        assert package["traffic_seed"] == protocol.traffic_seed(pair["case"]["scenario_id"])
        assert any(package["terminal"][key] for key in ("terminated", "truncated", "step_cap"))
        trace = protocol.read(trace_file)
        assert 1 <= len(trace) == package["frames"] <= plan["step_cap"]
        first.add(tuple(trace[0][k] for k in ("camera_sha256", "input_state_sha256", "prefix_sha256",
                                             "menu_score_sha256", "calibration_sha256", "choice")))
        split = 0
        for i, current in enumerate(trace):
            chosen = current["choice"]
            expected = beta > 0 and i > 0
            assert current["step"] == i and current["reference"] == expected
            assert current["seed"] == protocol.action_seed(pair["case"]["scenario_id"], i, pair["case"]["noise"])
            assert len(set(current["shortlist"])) == 64 and chosen in current["shortlist"]
            np.testing.assert_array_equal(current["native_plan"], bank[chosen])
            np.testing.assert_array_equal(current["submitted"], to_hugsim(bank[chosen], "action_head", .1))
            assert np.isfinite([current["acceleration"], current["steer_rate"]]).all()
            if i:
                assert current["timestamp_us"] - trace[i-1]["timestamp_us"] == stream.STEP_US
            if expected:
                previous = trace[i-1]
                last_base, last_actual = previous["base_choice"], previous["choice"]
                target = last_base if arm == "prior-base-001" else last_actual
                assert (current["previous_tick"], current["previous_action"], current["reference_kind"]) == (i-1, target, arm)
                assert (current["previous_base"], current["previous_actual"]) == (last_base, last_actual)
                assert current["previous_timestamp_us"] == previous["timestamp_us"]
                projected = to_hugsim(bank[target], "action_head", .1)
                rotated = stream.residual(projected, np.asarray(previous["ego_pose"]), np.asarray(current["ego_pose"]))
                np.testing.assert_allclose(current["previous_residual_current_ego"], rotated, rtol=0, atol=1e-9)
                if plan["scope"] != "full":
                    assert current["dense_match"] is True
                if target == last_actual:
                    np.testing.assert_array_equal(projected, previous["submitted"])
                split += not np.array_equal(to_hugsim(bank[last_base], "action_head", .1), previous["submitted"])
            else:
                assert current["previous_action"] == -1 and chosen == current["base_choice"]
                assert current["previous_actual"] is None and current["previous_base"] is None
        if plan["scope"] != "full":
            projection = protocol.read(path.with_name("PROJECTION.json"))
            assert "0" in projection and max(p["max_error_pixels"] for p in projection.values()) < .001
        support[arm] = {"frames":len(trace), "prior_used":len(trace)-1 if beta else 0,
                        "prior_base_and_issued_control_points_differ":split,
                        "changed":sum(t["choice"] != t["base_choice"] for t in trace)}
    assert len(first) == 1
    return support, {}


def worker(args):
    scope = args.scope
    rank = args.rank
    world = 1 if scope == "single" else 16
    plan = config_for(scope)
    body = protocol.read(plan)
    if world > 1:
        dec04_node.require_pod()
        prior = stream.RUNS / "full" / f"proof/wave-01/rank-{rank:02d}/DEVICE.json"
        expected = protocol.read(prior)["device"]
        current = native.gpu_identity(args.slot)
        assert current == {k:expected[k] for k in current}

    def assignment(config, given_rank, given_world, wave):
        assert wave == 0 and given_world == world
        return [i for i, owner in enumerate(config["ranks"]) if owner == given_rank]

    with ExitStack() as stack:
        for module, name, new in ((spatial,"POLICIES",ARMS), (spatial,"blind_episode",inspect_pair),
                                  (spatial,"SpatialActor",PriorActor), (spatial,"assigned",assignment),
                                  (native,"policy_order",lambda i, w: body["orders"][i])):
            stack.enter_context(patch.object(module,name,new))
        spatial.worker(plan, ROOT / scope, rank, world, args.slot, 0)


def launch(scope):
    world = 1 if scope == "single" else 16
    plan = config_for(scope)
    body = protocol.read(plan)
    slots = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(slots)) == len(slots) == world
    if world > 1:
        dec04_node.require_pod()
        prerequisite = "single" if scope == "gate" else "gate"
        prior = protocol.read(stage_for(prerequisite) / "PASS.json")
        assert prior["status"] == "PASS" and prior["scope"] == prerequisite
        assert prior["plan_sha256"] == protocol.digest(config_for(prerequisite))
    for ref in body["sources"]:
        protocol.assert_file(ref)
    stage = stage_for(scope)
    stage.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    children = []
    for rank, slot in enumerate(slots):
        cmd = [sys.executable, "-B", "-u", str(HERE), "worker", "--scope", scope,
               "--rank", str(rank), "--slot", slot]
        with (stage / f"rank-{rank:02d}.log").open("a") as log:
            children.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                             env={**os.environ, "CUDA_VISIBLE_DEVICES":slot}))
    errors = {i:code for i, child in enumerate(children) if (code := child.wait())}
    if errors:
        raise RuntimeError(f"HUGSIM history controls failed on ranks {errors}")
    support = {arm:Counter() for arm in ARMS}
    indices, identities = [], set()
    for rank in range(world):
        folder = stage / f"rank-{rank:02d}"
        end = protocol.read(folder / "PASS.json")
        device = protocol.read(folder / "DEVICE.json")
        assert end["status"] == "PASS" and end["plan_sha256"] == device["plan_sha256"] == protocol.digest(plan)
        indices.extend(end["indices"])
        identities.add(device["device"]["accelerator_identity"])
        for index in end["indices"]:
            row = protocol.read(folder / f"pair-{index:04d}.json")
            assert row["index"] == index
            for arm in ARMS:
                support[arm].update(row["coverage"][arm])
    assert sorted(indices) == list(range(len(body["cases"]))) and len(identities) == world
    assert all(support[arm]["prior_base_and_issued_control_points_differ"] > 0 for arm in ARMS[1:])
    protocol.write(stage / "PASS.json", {"status":"PASS", "scope":scope, "pairs":len(indices),
                                         "episodes":len(indices)*3,"world":world,"indices":sorted(indices),
                                         "plan_sha256":protocol.digest(plan), "support":support,
                                         "wall_seconds":monotonic()-started,"outcomes_used_for_acceptance":False},
                   immutable=True)


def report():
    stage = stage_for("full")
    gate_path = stage / "PASS.json"
    gate = protocol.read(gate_path)
    config = config_for("full")
    assert (gate["status"],gate["pairs"],gate["episodes"],gate["plan_sha256"]) == ("PASS",81,243,protocol.digest(config))
    plan = protocol.read(config)
    rows = []
    for i, case in enumerate(plan["cases"]):
        issue = native.pair_root(ROOT/"full",case)
        pair = protocol.read(issue/"PAIR.json")
        receipt = stage / f'rank-{plan["ranks"][i]:02d}' / f"pair-{i:04d}.json"
        assert protocol.read(receipt)["pair_sha256"] == protocol.digest(issue/"PAIR.json")
        outcomes = {}
        for arm in ARMS:
            trace, hd = repeat.episode(issue,pair,arm)
            complete = protocol.read(issue/pair["episodes"][arm]["path"])
            outcomes[arm] = {"hdscore":hd,"terminal":complete["terminal"],"frames":len(trace)}
        rows.append({"case":case,"outcomes":outcomes})

    def statistics(panel):
        scores = np.array([[r["outcomes"][arm]["hdscore"] for arm in ARMS] for r in panel])
        samples = np.random.default_rng(20261204).integers(0,len(panel),size=(4096,len(panel)))
        delta = {}
        for i,j in ((0,1),(0,2),(1,2)):
            diff = scores[:,j]-scores[:,i]
            bounds = np.quantile(diff[samples].mean(axis=1),[.025,.975]).tolist()
            delta[f"{ARMS[j]} - {ARMS[i]}"] = {"delta":float(diff.mean()),"ci95":bounds}
        return {"n":len(panel),"arm_means":dict(zip(ARMS,scores.mean(axis=0).tolist())),
                "paired":delta,
                "terminal_counts":{a:dict(Counter(k for r in panel for k,flag in r["outcomes"][a]["terminal"].items() if flag))
                                   for a in ARMS}}

    domains = sorted({r["case"]["dataset"] for r in rows})
    protocol.write(ROOT/"full"/"RESULTS.json", {"status":"PASS","coverage":protocol.fingerprint(gate_path),
        "primary":"prior-issued-001 - prior-base-001 in native HD-Score", "bootstrap":"4096 paired reconstruction draws",
        "all":statistics(rows),"by_domain":{domain:statistics([r for r in rows if r["case"]["dataset"]==domain]) for domain in domains},
        "per_case":rows},immutable=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","launch","worker","actor","report"))
    p.add_argument("--scope",choices=("single","gate","full"))
    p.add_argument("--rank",type=int)
    p.add_argument("--slot")
    p.add_argument("--fd",type=int)
    p.add_argument("--plan",type=Path)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    if args.action == "actor":
        with patch.object(stream,"BETAS",BETAS), patch.object(stream,"StreamingPolicy",PriorPolicy):
            stream.serve(args.fd,args.plan,args.output)
    elif args.action == "worker":
        worker(args)
    elif args.action == "launch":
        launch(args.scope)
    else:
        (register if args.action == "register" else report)()
