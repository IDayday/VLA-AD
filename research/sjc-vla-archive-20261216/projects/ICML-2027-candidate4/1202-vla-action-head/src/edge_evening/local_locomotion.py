"""Audit and project only the flagged commands of the original 94/92 policy."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from transfer_local import SOURCE, TASK
from transfer_new import digest, read, unchanged


BASE = SOURCE
ROOT = TASK / "runtime/edge-local-locomotion"
REGISTER = TASK / "research/edge-local-locomotion-gate.md"
MAIN = "behavior-pull-e80-r400"
DIRECT = "drivor-mean"
ARMS = ("base", "signed", "nonnegative")
SIZES = {"fit": (72075, 85), "design": (6843, 22), "confirm": (6895, 23)}
PARTS = 4
BACKWARD = -.02
FORWARD_SUM = .5
MARGIN = .10


def bind():
    source = BASE / "frozen-policy.json"
    lock = read(source)
    if (lock["single_nomination"], lock["rows"], lock["full_source_extended_comfort"]) != (MAIN, 6843, 5675):
        raise ValueError("Changed original full-recording nominal source selection")
    p = ROOT / "freeze.json"
    core = TASK / "delivery/edge-g2-94-92/policy.json"
    physical = Path(__file__).with_name("physical.py")
    data = {"registration": digest(REGISTER), "nomination": digest(source), "physical": digest(physical), "base_actor": digest(core),
            "thresholds": {"negative_segment_m": BACKWARD, "forward_reference_sum_m": FORWARD_SUM, "noninferiority_points": MARGIN},
            "sizes": {k: list(v) for k, v in SIZES.items()}}
    if p.is_file():
        if {k: v for k, v in read(p).items() if k != "registered_utc"} != data:
            raise ValueError("Changed pre-analysis geometry or frozen action")
    else:
        unchanged(p, {"registered_utc": datetime.now(timezone.utc).isoformat(), **data})


def chords(poses):
    prev = np.concatenate((np.zeros_like(poses[:, :1]), poses[:, :-1]), 1)
    delta = poses - prev
    yaw = delta[..., 2]
    mid = prev[..., 2] + .5 * np.arctan2(np.sin(yaw), np.cos(yaw))
    c, s = np.cos(mid), np.sin(mid)
    return delta[..., 0]*c + delta[..., 1]*s, -delta[..., 0]*s + delta[..., 1]*c


def triggers(original, anchor):
    longitudinal, lateral = chords(original)
    target, _ = chords(anchor)
    backward = longitudinal < BACKWARD
    front = (target >= BACKWARD).all(1) & (target.sum(1) > FORWARD_SUM)
    return longitudinal, lateral, target, backward.any(1) & front


def diagnose(longitudinal, lateral, anchor, mask, sessions):
    neg, refneg = longitudinal < BACKWARD, anchor < BACKWARD
    return {"rows": len(mask), "recordings": len(set(sessions)), "triggered": int(mask.sum()),
            "triggered_recordings": len(set(sessions[mask])), "original_negative_scenes": int(neg.any(1).sum()),
            "original_negative_segments": int(neg.sum()), "original_initial_negative_scenes": int(neg[:, 0].sum()),
            "reference_negative_scenes": int(refneg.any(1).sum()),
            "reference_forward_scenes": int(((~refneg.any(1)) & (anchor.sum(1) > FORWARD_SUM)).sum()),
            "original_negative_by_segment": neg.sum(0).tolist(),
            "original_min_segment_quantiles_m": np.quantile(longitudinal.min(1), [0,.01,.05,.5,1]).tolist(),
            "absolute_lateral_quantiles_m": np.quantile(np.abs(lateral).ravel(), [.5,.9,.99,1]).tolist()}


def cohort(split):
    root = BASE / "evaluations" / split
    export = root / "exports.json"
    signed = read(export)
    panel = root / "tokens.npz"
    freeze = BASE / "frozen-policy.json"
    design = read(freeze)
    bound = design["registered"] if split == "design" else digest(freeze)
    if (signed["bound"] != bound or signed["panel"] != digest(panel)
            or (split == "design" and design["source"] != digest(export))):
        raise ValueError("The original native per-state forecast changed")
    paths = []
    with np.load(panel, allow_pickle=False) as d:
        tokens = d["tokens"].astype(str)
    for key in (MAIN, DIRECT):
        alias = signed["aliases"][key]
        p = root / (alias + ".json")
        if digest(p) != signed["files"][alias]:
            raise ValueError("A frozen baseline or DrivoR output changed")
        pred = read(p)
        if set(pred) != set(tokens):
            raise ValueError("Changed original source role membership")
        paths.append(np.asarray([pred[k] for k in tokens], dtype=np.float32))
    data = TASK / "runtime/corpus-raw/TRAIN"
    all_ids = np.load(data / "token.npy", mmap_mode="r", allow_pickle=False).astype(str)
    lookup = {k: i for i, k in enumerate(all_ids)}
    rows = np.array([lookup[k] for k in tokens])
    aux = np.load(data / "aux.npy", mmap_mode="r", allow_pickle=False)[rows]
    sessions = np.load(data / "session.npy", mmap_mode="r", allow_pickle=False)[rows].astype(str)
    n, groups = SIZES[split]
    if (len(tokens), len(set(sessions))) != (n, groups) or any(p.shape != (n, 8, 3) or not np.isfinite(p).all() for p in paths):
        raise ValueError("Source B or C lacks the original two complete plans")
    return tokens, sessions, aux, digest(export), paths


def source_counts():
    parts = {}
    for role in ("design", "confirm"):
        _, sessions, _, proof, (base, ref) = cohort(role)
        parts[role] = {"basis": proof, **diagnose(*triggers(base, ref), sessions)}
    eligible = all(row["triggered"] >= 10 and row["triggered_recordings"] >= 5 for row in parts.values())
    dest = ROOT / "source-support.json"
    unchanged(dest, {"status": "SOURCE_ACTION_SUPPORT_DESIGN_CONFIRM" if eligible else "INSUFFICIENT_SOURCE_ACTION_SUPPORT",
                     "frozen": digest(ROOT / "freeze.json"), "cohorts": parts})
    print({k: {x: v[x] for x in ("rows", "triggered", "triggered_recordings", "original_negative_scenes", "reference_forward_scenes")} for k,v in parts.items()},flush=True)


def audit_a(shard, small=False):
    bind()
    from capture import arrays, bound_train, past_state, TRAIN
    from hug_fixed_readout import ROOT as POLICIES, load_policy

    torch.set_num_threads(6)
    m, index, _, signature = bound_train("sft-g2", "fit")
    if (len(m.tokens), len(set(m.tokens))) != (72075, 72075):
        raise ValueError("Need the complete original source A features")
    rows = np.array_split(np.arange(len(index)), PARTS)[shard]
    if small:
        rows = rows[:4]
    aux = past_state(index[rows])
    sessions = np.load(TRAIN / "session.npy", mmap_mode="r", allow_pickle=False)[index[rows]].astype(str)
    model = load_policy(POLICIES / "local-nominee/isolated/policy.json")
    batch = []
    for st in range(0, len(rows), 48):
        idx = np.arange(st, min(st+48,len(rows)))
        d = m.gather(rows[idx]); x = model.details(d["z"], d["query"], torch.from_numpy(aux[idx]))["options"]
        batch.append(triggers(x[MAIN], x[DIRECT]))
    u, v, w, enabled = map(np.concatenate, zip(*batch, strict=True))
    folder = ROOT / ("engineering" if small else "A")
    out = folder / f"part-{shard}.npz"
    arrays(out, tokens=m.tokens[rows].astype(str), sessions=sessions, longitudinal=u, lateral=v, reference=w, enabled=enabled)
    unchanged(out.with_suffix(".json"), {"payload": digest(out), "features": signature, "frozen": digest(ROOT / "freeze.json"),
                                         **diagnose(u, v, w, enabled, sessions)})


def combine_a():
    rows, records = [], {}
    for i in range(PARTS):
        p = ROOT / "A" / f"part-{i}.npz"
        proof = read(p.with_suffix(".json"))
        if proof["payload"] != digest(p) or proof["frozen"] != digest(ROOT / "freeze.json"):
            raise ValueError("A full source audit part changed")
        with np.load(p, allow_pickle=False) as data:
            rows.append({k: data[k] for k in data.files})
        records[str(i)] = digest(p.with_suffix(".json"))
    group = {k: np.concatenate([a[k] for a in rows]) for k in rows[0]}
    if (len(group["tokens"]), len(set(group["tokens"])), len(set(group["sessions"]))) != (72075, 72075, 85):
        raise ValueError("Missing source A cases or unexpected overlap")
    unchanged(ROOT / "full-A.json", {"parts": records, "frozen": digest(ROOT / "freeze.json"),
              **diagnose(group["longitudinal"], group["lateral"], group["reference"], group["enabled"], group["sessions"])})


def export(split):
    bind()
    support = read(ROOT / "source-support.json")
    if support["status"] != "SOURCE_ACTION_SUPPORT_DESIGN_CONFIRM":
        raise ValueError("Do not run source replay without enough flagged source cases")
    tokens, sessions, aux, proof, (base, ref) = cohort(split)
    x, y, z, gate = triggers(base, ref)
    if support["cohorts"][split] != {"basis": proof, **diagnose(x, y, z, gate, sessions)}:
        raise ValueError("The registered source action support changed")
    from capture import arrays
    from physical import inverse_controls, integrate
    index = np.flatnonzero(gate)
    kwargs = (torch.from_numpy(base[index]).unsqueeze(1), torch.from_numpy(aux[index]))
    with torch.inference_mode():
        nominal = inverse_controls(*kwargs, False)
        counterfactuals = [integrate(nominal, kwargs[1], allowed)[:, 0].numpy() for allowed in (False, True)]
    home = ROOT / "evaluations" / split
    panel = home / "tokens.npz"
    arrays(panel, tokens=tokens, recordings=sessions)
    predictions, geometry = {}, {}
    for arm, options in zip(ARMS, [base[index], *counterfactuals], strict=True):
        y = base.copy(); y[index] = options
        if not np.array_equal(y[~gate].view(np.uint32), base[~gate].view(np.uint32)):
            raise ValueError("A bypassed physical command changed")
        p = home / (arm + ".json")
        unchanged(p, dict(zip(tokens.tolist(), y.tolist(), strict=True)))
        predictions[arm] = digest(p)
        diff = np.linalg.norm(options[..., :2] - base[index, :, :2], axis=-1).max(1)
        triggered = chords(options)[0] < BACKWARD
        geometry[arm] = {"active": len(index), "actually_changed": int((diff>1.e-6).sum()),
                         "still_has_negative": int(triggered.any(1).sum()), "negative_segments": int(triggered.sum()),
                         "mean_max_xy_change_m": float(diff.mean())}
    unchanged(home / "exports.json", {"files": predictions, "aliases": {k:k for k in ARMS}, "rows": len(tokens), "panel": digest(panel),
              "bound": digest(ROOT / "freeze.json"), "source_basis": proof, "geometry": geometry})


def native(protocol, split, child=False):
    import local_native
    import source_sequence_score
    if child:
        sys.argv = [sys.argv[0], *sys.argv[2:]]
        source_sequence_score.R = ROOT
        source_sequence_score.main()
        return

    call = subprocess.run

    def launch(argv, **options):
        args = list(argv)
        if Path(args[2]).name == "source_sequence_score.py":
            args[2:3] = [str(Path(__file__).resolve()), "native-train"]
            args[args.index("--workers")+1] = "24"
        return call(args, **options)

    with patch.object(subprocess, "run", launch):
        local_native.ROOT = ROOT
        local_native.panel(split, protocol, False)


def summarize():
    import pandas as pd
    all_data = {}
    for split in ("design", "confirm"):
        home = ROOT / "evaluations" / split
        ex = read(home / "exports.json")
        with np.load(home / "tokens.npz", allow_pickle=False) as x:
            order = np.argsort(x["tokens"]); tokens = x["tokens"][order]; sessions = x["recordings"][order]
        groups, ix, count = np.unique(sessions, return_inverse=True, return_counts=True)
        if (len(tokens), len(groups)) != SIZES[split] or ex["panel"] != digest(home / "tokens.npz"):
            raise ValueError("The complete matched native panel changed")
        draws = np.random.default_rng(271252).multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=10000)
        results = {}
        for protocol in ("v1", "v2"):
            root = home / f"native-{protocol}"
            r = read(root / "complete.json"); accepted = read(home / (protocol+"-verified.json"))
            if accepted["native"] != digest(root / "complete.json") or {k:v["sha256"] for k,v in r["predictions"].items()} != ex["files"]:
                raise ValueError("The new geometry was not measured on the same source replay")
            values = {}
            expected = read(BASE / "evaluations" / split / (protocol + "-verified.json"))["means"][MAIN]
            if not np.isclose(expected, r["models"]["base"]["value"], rtol=0, atol=1.e-8):
                raise ValueError("Physical ablations must reproduce the original native score")
            for key in ARMS:
                p = root / key / "per-scene.csv.gz"
                score = pd.read_csv(p, dtype={"token":str}).sort_values("token")
                if digest(p) != r["models"][key]["files_sha256"][p.name] or not np.array_equal(score["token"], tokens):
                    raise ValueError("Changed common native source-scene order")
                values[key] = 100*score["score"].to_numpy()
            pairs = {}
            for a,b in (("signed","base"),("nonnegative","base"),("nonnegative","signed")):
                delta = values[a]-values[b]
                stats = draws @ np.bincount(ix, weights=delta) / (draws @ count)
                pairs[a+" minus "+b] = {"difference":float(delta.mean()), "ci95":np.quantile(stats,[.025,.975]).tolist()}
            results[protocol] = {"native": accepted["native"], "means": {k:float(v.mean()) for k,v in values.items()}, "paired": pairs,
                                 "valid_ec": accepted["extended_comfort"]}
        all_data[split] = {"rows": len(tokens), "recordings": len(groups), "geometry": ex["geometry"], "results": results}
    physical_improved = all(d["geometry"]["nonnegative"]["negative_segments"] < d["geometry"]["base"]["negative_segments"] for d in all_data.values())
    preserved = all(v["paired"]["nonnegative minus base"]["ci95"][0] >= -MARGIN for d in all_data.values() for v in d["results"].values())
    unchanged(ROOT / "paired.json", {"status": "SOURCE_PRESERVATION_PASSED" if physical_improved and preserved else "SOURCE_PRESERVATION_FAILED",
                                    "frozen": digest(ROOT / "freeze.json"), "cohorts": all_data})


if __name__ == "__main__":
    if len(sys.argv)>1 and sys.argv[1]=="native-train":
        native(None, None, child=True)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("action", choices=("bind", "source-counts", "A", "A-combine", "export", "score", "pair"))
        parser.add_argument("--part", type=int, choices=range(PARTS))
        parser.add_argument("--split", choices=("design", "confirm"))
        parser.add_argument("--protocol", choices=("v1", "v2"))
        parser.add_argument("--smoke", action="store_true")
        a = parser.parse_args()
        if a.action == "A": audit_a(a.part, a.smoke)
        elif a.action == "export": export(a.split)
        elif a.action == "score": native(a.protocol, a.split)
        else:
            {"bind":bind,"source-counts":source_counts,"A-combine":combine_a,"pair":summarize}[a.action]()
