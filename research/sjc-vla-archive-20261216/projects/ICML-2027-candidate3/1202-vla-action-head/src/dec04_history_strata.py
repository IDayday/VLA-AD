"""Attribute frozen World4Scorer replanning scores by true consecutive history length."""
from pathlib import Path
import sys

import numpy as np

from pack_labels import atomic_json
from residual_panel import ROOT, read, sha
from tracking_geometry import activate_runtime
from credit_inertia_formal_data import population

sys.path.insert(0, str(ROOT / "src/native"))
import paired_native as native


RESUME = ROOT / "evidence/resume-1204"
DATA = ROOT / "cache/world4scorer-public/full"
NAMES = ("base", "window-1", "window-2", "window-3", "online")


def frozen_results():
    opened = read(RESUME / "native-audit/world4scorer-opened/opened-v2.2.json")
    routing = DATA / "predictions/routing.npz"
    if sha(routing) != opened["coverage"]["routing_sha256"]:
        raise ValueError("The routing decisions changed after the native scores were opened")
    with np.load(routing) as r:
        tokens = r["token"].tolist()
        names = r["names"].tolist()
        slots = dict(zip(names, r["action_id"].T, strict=True))
        support = r["online_has_reference"]
    specs = {s["name"]: s for s in opened["sources"]}
    native.verify(specs["base"]["seal"])
    seal = read(Path(specs["base"]["seal"]["path"]))
    predictions = {p["name"]: p for p in seal["policies"]}
    frames, poses = {}, {}
    for name in NAMES:
        spec = specs[name]
        frame = native.load_scores(spec, tokens, tokens, native.score.V2_FIELDS, False).loc[tokens]
        pred = predictions[name]
        if sha(Path(pred["path"])) != pred["predictions_sha256"]:
            raise ValueError(f"Changed trajectory bundle for {name}")
        with np.load(pred["path"]) as z:
            np.testing.assert_array_equal(z["token"], tokens)
            np.testing.assert_array_equal(z["action_id"], slots[name])
            poses[name] = z["poses"]
        np.testing.assert_array_equal(frame["action_id"], slots[name])
        np.testing.assert_allclose(frame["score"].mean(), spec["expected"]["score"], atol=1e-12, rtol=0)
        frames[name] = frame
    return opened, tokens, support, frames, poses, slots


def population_masks(tokens, support, frame):
    from navsim.common.enums import SceneFrameType
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping

    table = frame[["log_name", "start_time"]].reset_index()
    table["frame_type"] = SceneFrameType.ORIGINAL
    prev = infer_start_adjacent_mapping(table)
    schedule = ROOT / "cache/agentinput-memory-edges-v1/TEST"
    if sha(schedule / "table.npz") != read(schedule / "PASS.json")["digest"]:
        raise ValueError("Independent sensor edge table changed")
    with np.load(schedule / "table.npz") as s:
        ids = s["token"]
        edge_map = {ids[b]: ids[a] for a,b in s["edges"]}
    if edge_map != prev:
        raise ValueError("Official clock and independently audited sensor graph disagree")
    has_previous = np.array([t in prev for t in tokens])
    np.testing.assert_array_equal(has_previous, support)
    depth = {}
    for row in table.sort_values(["log_name", "start_time"]).itertuples():
        pred = prev.get(row.token)
        depth[row.token] = depth[pred] + 1 if pred is not None else 0
    depth = np.array([depth[t] for t in tokens])
    chain = DATA / "mechanism/audited-chains.npz"
    mechanism = read(RESUME / "native-audit/world4scorer-mechanism-verified.json")
    if sha(chain) != mechanism["mechanism_sources"][str(chain.relative_to(ROOT))]:
        raise ValueError("Frozen three-edge audit changed")
    with np.load(chain) as z:
        chain_tokens = z["token"].tolist()
        checked = dict(zip(chain_tokens,z["certified_transition"].tolist(),strict=True))
    if set(chain_tokens) != {t for t,d in zip(tokens,depth,strict=True) if d >= 3}:
        raise ValueError("Three-edge diagnostics and official scheduling refer to different requests")
    exact = np.array([checked.get(t, False) for t in tokens])
    masks = {"root":depth==0, "one_edge":depth==1, "two_edges":depth==2,
             "three_or_more_exact":(depth>=3)&exact, "three_or_more_discrepant":(depth>=3)&~exact}
    np.testing.assert_array_equal(sum(masks.values()), np.ones(len(tokens), dtype=int))
    if (len(prev), int(exact.sum()), int(masks["three_or_more_discrepant"].sum())) != (10040,6700,176):
        raise ValueError("Subgroups do not recover prior audit counts")
    return masks, prev


def compare(mask, frames, poses, slots, sessions, pairs):
    scores = {name: frames[name]["score"].to_numpy()[mask] for name in NAMES}
    physical = {name: np.all(poses[name][mask] == poses["online"][mask], axis=(1,2)) for name in NAMES}
    agreement = {name: slots[name][mask] == slots["online"][mask] for name in NAMES}
    cluster = sessions[mask]
    results = {}
    for name in NAMES:
        if (agreement[name] & ~physical[name]).any():
            raise ValueError("Equal current menu slots produced inconsistent physical commands")
        results[name] = {"mean_epdms":float(scores[name].mean()),
                         "same_poses_as_online":int(physical[name].sum()),
                         "same_slot_as_online":int(agreement[name].sum())}
    contrasts = {}
    for arm,control in pairs:
        v = lambda name: np.column_stack((scores[name], physical[name].astype(float)))
        contrasts[arm+"_minus_"+control] = native.contrasts(
            [v(arm)], [v(control)], cluster, ("score","physical_agreement"), 10000, 20261204)
    return {"requests":int(mask.sum()), "recordings":len(set(cluster)),
            "native_log_segments":len(set(frames["base"]["log_name"].to_numpy()[mask])),
            "policies":results, "paired":contrasts}


def command_pair_effect(tokens, prev, masks, frames, poses):
    """Check whether the scorer still distinguishes identical current commands."""
    index = {t:i for i,t in enumerate(tokens)}
    fields = [f for f in native.score.V2_FIELDS if f not in ("score","two_frame_extended_comfort")]
    online_local = frames["online"][fields].to_numpy()
    online_score = frames["online"]["score"].to_numpy()
    results = {}
    for name in ("window-1","window-2","window-3"):
        now = np.all(poses[name] == poses["online"], axis=(1,2))
        before = np.array([now[index[prev[t]]] if t in prev else True for t in tokens])
        delta = frames[name]["score"].to_numpy() - online_score
        local = frames[name][fields].to_numpy()
        np.testing.assert_allclose(local[now], online_local[now], atol=2e-12, rtol=0)
        np.testing.assert_allclose(delta[now&before], 0, atol=2e-12, rtol=0)
        diffs = (np.abs(delta)>2e-12) & now
        results[name] = {}
        for group,mask in masks.items():
            results[name][group] = {"same_current":int((mask&now).sum()),
                "same_current_and_predecessor_or_reset":int((mask&now&before).sum()),
                "same_current_different_score":int((mask&diffs).sum()),
                "full_stratum_epdms_difference_due_to_matched_current_rows":float(np.where(now,delta,0)[mask].mean())}
    return results


def main():
    activate_runtime("v2.2", ROOT/"cache/dec04-history-strata")
    old, tokens, support, frames, poses, slots = frozen_results()
    masks, prev = population_masks(tokens, support, frames["base"])
    source = {r["token"]:r["session"] for r in population("TEST")}
    sessions = np.array([source[t] for t in tokens])
    if len(set(sessions)) != old["bootstrap_units"]:
        raise ValueError("Source recording IDs disagree with the released inference procedure")
    native_logs = frames["base"]["log_name"].to_numpy()
    if any(len(set(sessions[native_logs==log])) != 1 for log in set(native_logs)):
        raise ValueError("An official log segment crosses source recording boundaries")
    pairs = (("window-3","window-1"),("window-3","online"))
    strata = {name:compare(mask, frames, poses, slots, sessions, pairs) for name,mask in masks.items()}
    overall = compare(np.ones(len(tokens),bool), frames, poses, slots, sessions, pairs)
    for name in NAMES:
        expected = overall["policies"][name]["mean_epdms"]
        weighted = sum(s["requests"]*s["policies"][name]["mean_epdms"] for s in strata.values())/len(tokens)
        np.testing.assert_allclose(weighted, expected, atol=2e-13, rtol=0)
        if sum(s["policies"][name]["same_poses_as_online"] for s in strata.values()) != overall["policies"][name]["same_poses_as_online"]:
            raise ValueError("Physical agreement counts do not reassemble")
    for arm,control in pairs:
        key = arm+"_minus_"+control
        np.testing.assert_allclose(overall["paired"][key]["score"]["difference"],
                                   old["paired"][key]["score"]["difference"],atol=2e-13,rtol=0)
    result = {"status":"PASS","source":sha(RESUME/"native-audit/world4scorer-opened/opened-v2.2.json"),
              "arms":list(NAMES),"units":"native score fractions; exact physical agreement is an integer count",
              "edge_definition":"original NAVTEST frames, official per-recording start-time adjacency, verified independently for every predecessor",
              "interpretation":"post hoc stratification of frozen policies; native row scores retain incoming-policy history, even when a predecessor belongs to another stratum",
              "bootstrap":"10,000 recording-cluster draws within each reported stratum, paired arms, fixed policies",
              "edges":len(prev),"by_history":strata,"overall":overall,
              "identical_current_command":command_pair_effect(tokens,prev,masks,frames,poses)}
    atomic_json(RESUME/"world4-history-strata.json", result)
    for name,s in strata.items():
        print(name,s["requests"],s["recordings"],s["policies"]["window-3"],flush=True)


if __name__ == "__main__":
    main()
