"""Assemble only requested reconstructions; features are computed per-world before stacking."""

import hashlib
import json
from pathlib import Path

import numpy as np

from motion_observed import analytic_scores, ego_features, plan_summary
from world_action_menu import longitudinal_menu

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK / "inputs/world-motion"
OUT = TASK / "results/motion-within-pair"
SIDES = ("slow", "fast")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    part.replace(path)


def one_native(receipt, vectors, name):
    index, = np.flatnonzero(vectors["world"] == name)
    row, = [item for item in receipt["actions"] if item["head"] == "rl" and item["world"] == name]
    time = receipt["inference_s"] if name == "repeated-current" else receipt["inference_s"][name]
    cost = [time["preprocess_s"], time["greedy_language_s"], time["action_head_s"]["rl"]]
    return vectors["h_post_block_float32"][index], plan_summary(row), cost


def one_track(track, flow):
    if track["found"]:
        box = track["focal_box"]
        z = np.clip([60. if v is None else v for v in track["depth_m"]], 0, 80)
        count = sum(v is not None for v in track["depth_m"])
        static = [1,z[-1],(box[0]+box[2])/1600,(box[1]+box[3])/900,
                  (box[2]-box[0])/800,(box[3]-box[1])/450]
        speed = [track["speed_last2_mps"], track["speed_linear_mps"], track["speed_quadratic_mps"]]
        motion = [count,*z[:3],*np.clip(speed,-12,24)]
    else:
        static = [0,35,0,0,0,0]
        motion = [0,35,35,35,0,0,0]
    video = [*motion,*flow["valid"],*flow["scale"],*flow["speed_estimates_mps"],flow["terminal_speed_mps"]]
    return np.array(static), np.array(video)


def load(profile, folds):
    file = "manifest.json" if profile == "constant" else "equal-endpoints.json"
    cases = [c for c in read(ROOT/file)["cases"] if c["fold"] in folds]
    wanted = {c.get("parent_id", c["id"]) for c in cases}
    payoffs = {y["id"]: y["h4"] for y in read(TASK/"results/world-motion/common-menu.json")["rows"]
               if y["id"] in wanted}
    records = []
    missing = []
    for case in cases:
        cid, parent = case["id"], case.get("parent_id",case["id"])
        directory = ROOT/"rendered"/cid
        paths = [directory/n for n in ("ACTIONS.json","VLM.npz","REPEATED_CURRENT.json",
                                       "VLM_REPEATED_CURRENT.npz","RENDER.json")]
        detection = TASK/"results/world-ssdlite/motion"/(cid+".json")
        optical = TASK/"results/motion-flow-ssdlite"/(cid+".json")
        absent = [p.name for p in [*paths,detection,optical] if not p.is_file()]
        if absent:
            missing.append((cid,absent))
            continue
        rec, stat, render = (read(paths[k]) for k in (0,2,4))
        assert rec["case_id"] == stat["case_id"] == render["case_id"] == cid
        assert render["current_rgb_exact"] and (profile == "constant" or render["first_rgb_exact"])
        assert rec["vlm_vectors_sha256"] == digest(paths[1]) and stat["vlm_vectors_sha256"] == digest(paths[3])
        assert rec["frames_sha256"] == stat["frames_sha256"] == render["frames_sha256"]
        tracks = read(detection)["worlds"]
        flows = read(optical)["worlds"]
        current, vision = zip(*(one_track(tracks[w]["track"],flows[w]) for w in SIDES))
        assert np.array_equal(current[0],current[1])
        ego = ego_features(case)
        common = np.r_[ego,current[0]]
        with np.load(paths[1]) as f:
            hidden, plans, timing = zip(*(one_native(rec,f,w) for w in SIDES))
        with np.load(paths[3]) as f:
            center_h, center_p, center_t = one_native(stat,f,"repeated-current")
        ctl = longitudinal_menu(np.r_[0.,0.,0.,ego[:2]],16)
        travel = np.array([(ego[0]+.25*np.cumsum(u[:,0])).sum()*.25 for u in ctl])
        native = [np.abs(travel-p[-1]).argmin() for p in plans]
        rules = []
        for j in (6,-1):
            rules.append([analytic_scores(ego[0],cur[1],v[j] if cur[0] else ego[0]).argmax()
                          for cur,v in zip(current,vision)])
        result = payoffs[parent]
        records.append(dict(id=cid,parent=parent,group=case["group"],fold=case["fold"],
                            hidden=hidden,plan=plans,h0=center_h,p0=center_p,vision=vision,
                            static=common,timing=timing,center_timing=center_t,native=native,
                            tracker=rules[0],flow=rules[1],scores=result["score"],contact=result["contact"]))
    if missing:
        raise FileNotFoundError(f"{profile} folds {folds}: {len(missing)}/{len(cases)} unavailable: {missing[:3]}")
    data = {key:np.asarray([row[key] for row in records]) for key in records[0]}
    if not all(np.isfinite(v).all() for v in data.values() if np.issubdtype(v.dtype,np.number)):
        raise ValueError("Nonfinite model input or payoff")
    return data


def subset(data,mask):
    return {k:v[mask] for k,v in data.items()}


def native_menu(data):
    """Change only executable candidates, their derived nominal paths and their scored outcomes."""
    root = TASK/"results/world-motion"
    chosen = set(data["parent"])
    if (ROOT/"native-menu-features.json").is_file() and (root/"qwen-menu.json").is_file():
        specs = {k:v for k,v in read(ROOT/"native-menu-features.json").items() if k in chosen}
        labels = {v["id"]:v for v in read(root/"qwen-menu.json")["rows"] if v["id"] in chosen}
    else:
        # Each source reconstruction has an immutable per-case receipt before aggregate publication.
        receipts={k:read(root/"qwen-menu-cases"/(k+".json")) for k in chosen}
        specs={k:{"local_candidate_xy_m":v["local_candidate_xy_m"]} for k,v in receipts.items()}
        labels={k:{"h4":v["h4"]} for k,v in receipts.items()}
    copied=dict(data)
    new_static=[]; native=[]; rules=[]; reward=[]; contact=[]
    for i,parent in enumerate(data["parent"]):
        nominal=np.asarray(specs[parent]["local_candidate_xy_m"])
        new_static.append(np.r_[data["static"][i],nominal[:,[4,8,12,16],:].reshape(-1)])
        path_length=np.linalg.norm(np.diff(nominal,axis=1),axis=-1).sum(1)
        native.append([np.abs(path_length-p[-1]).argmin() for p in data["plan"][i]])
        ego=data["static"][i,0]
        detected,gap=data["static"][i,6:8]
        rules.append([[analytic_scores(ego,gap,z[j] if detected else ego,nominal).argmax()
                       for z in data["vision"][i]] for j in (6,-1)])
        reward.append(labels[parent]["h4"]["score"])
        contact.append(labels[parent]["h4"]["contact"])
    copied.update(static=np.array(new_static),native=np.array(native),tracker=np.array(rules)[:,0],
                  flow=np.array(rules)[:,1],scores=np.array(reward),contact=np.array(contact))
    return copied
