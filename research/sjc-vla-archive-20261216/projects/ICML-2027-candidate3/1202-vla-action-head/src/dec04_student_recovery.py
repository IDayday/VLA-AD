"""Evaluate a frozen single-encoding student specifically on within-stream state losses."""
import argparse
import sys
from pathlib import Path

import numpy as np

from dec04_interrupted_memory import DEST, RATES, chains
from dec04_outage_expectation import native, packed, run_policy, short_chain_check
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha
from tracking_geometry import load_vocabulary


OUT = ROOT / "evidence/resume-1204/single-pass-recovery"
REG = ROOT / "notes/single-pass-recovery-dec04.md"
PANELS = {"TUNE-dev": "runs/hidden-plan-dev-v1", "TUNE-confirmation": "runs/hidden-plan-confirmation-v1/current"}


def write_npz(path, **arrays):
    temporary = path.with_suffix(".pending")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def make_support(panel):
    directory = OUT / panel
    directory.mkdir(parents=True, exist_ok=True)
    original = DEST / panel
    meta = read(original/"support.json")
    if meta["support_sha256"] != sha(original/"support.npz"):
        raise ValueError("Original transition tables differ")
    with np.load(original/"support.npz") as data:
        s = {k: data[k] for k in data.files}
    spec_file = ROOT/PANELS[panel]/"policies.json"
    spec = next(p for p in read(spec_file)["policies"] if p["name"] == "student-soft_row-ensemble")
    forecast = Path(spec["path"])
    if sha(forecast) != spec["sha256"]:
        raise ValueError("The registered one-encoding student differs")
    vocab = load_vocabulary()
    with np.load(forecast) as a:
        index = {t: i for i, t in enumerate(a["token"])}
        if len(index) != len(s["token"]):
            raise ValueError("Different student population")
        words = a["action_id"][[index[t] for t in s["token"]]]
        np.testing.assert_array_equal(a["poses"], vocab[a["action_id"]])
    match = words[:,None] == s["ids"]
    np.testing.assert_array_equal(match.sum(1), np.ones(len(match)))
    s["student"] = match.argmax(1).astype(np.uint8)
    edges = s["edges"]
    pairs = [set() for _ in edges]
    for e, i, j in zip(s["edge_index"], s["old_slot"], s["new_slot"], strict=True):
        pairs[e].add(64*int(i)+int(j))
    routes = chains(len(words), edges)
    for name in ("t01", "t04"):
        for root, path in routes:
            possible = {int(s["base_slot"][root])}
            for e in path:
                _, j = edges[e]
                fallback = int(s["student"][j])
                after = {fallback}
                for i in possible:
                    kept = int(s[name][e, i])
                    pairs[e].update((64*i+fallback, 64*i+kept))
                    after.add(kept)
                s["reachable"][j,list(after)] = True
                possible = after
    s["edge_index"] = np.repeat(np.arange(len(edges), dtype=np.int32), [len(p) for p in pairs])
    keys = np.array([v for group in pairs for v in sorted(group)], np.int32)
    s["old_slot"] = (keys//64).astype(np.uint8)
    s["new_slot"] = (keys%64).astype(np.uint8)
    path = directory/"support.npz"
    write_npz(path, **s)
    meta["source_files"].update({str(p.relative_to(ROOT)):sha(p) for p in (REG, original/"support.npz",forecast)})
    meta.update(support_sha256=sha(path),reachable_pairs=len(keys),reachable_token_actions=int(s["reachable"].sum()),
                maximum_current_actions_on_one_request=int(s["reachable"].sum(1).max()),student_registration=sha(REG))
    atomic_json(directory/"support.json", meta)
    # Generate a complete, independently scorable sample of the registered state-loss process.
    loss = np.random.default_rng(20261204).random(len(edges)) < .20
    policies = []
    for label, col in (("mixed-student","student"),("all-student","student")):
        chosen = s["base_slot"].copy()
        for _, route in routes:
            for e in route:
                i, j = edges[e]
                chosen[j] = s[col][j] if label=="all-student" or loss[e] else s["t01"][e,chosen[i]]
        actions = s["ids"][np.arange(len(chosen)),chosen]
        pred = directory/(label+".npz")
        write_npz(pred, token=s["token"],action_id=actions,poses=vocab[actions])
        policies.append({"name":label,"path":str(pred),"interval":.1,"sha256":sha(pred)})
    write_npz(directory/"mask.npz",loss=loss)
    atomic_json(directory/"policies.json", {"policies":policies})
    print(panel, len(words), len(keys), int(loss.sum()), flush=True)


def native_rewards(panel, workers, fixture):
    sys.path.insert(0, str(DEST))
    import native_rewards as scoring
    # Use the original sealed native evaluator, with a separate set of writable outputs.
    scoring.HERE = OUT
    scoring.run(panel, workers, fixture)


def open_results(panel):
    folder = OUT/panel
    proof = read(folder/"rewards.json")
    support = read(folder/"support.json")
    if (support["student_registration"] != sha(REG) or proof["support_sha256"] != sha(folder/"support.npz")
            or proof["rewards_sha256"] != sha(folder/"rewards.npz") or not proof["native_adjacency_exact"]):
        raise ValueError("Unregistered support or native scoring result")
    with np.load(folder/"support.npz") as d:s={k:d[k] for k in d.files}
    with np.load(folder/"rewards.npz") as r:
        for k in ("token","edges","edge_index","old_slot","new_slot"):np.testing.assert_array_equal(r[k],s[k])
        values=[{} for _ in s["edges"]]
        for key,v in zip(packed(s), r["pair_score"], strict=True):
            e,pair=divmod(int(key),4096);values[e][pair]=float(v)
        root_scores=r["root_score"]
    raw=ROOT/"evidence/native/dec04-single-pass-recovery"/panel/"v2.2"
    scope = {"TUNE-dev":"tune-dev","TUNE-confirmation":"tune-confirmation"}[panel]
    dataset,tokens,cases,_,recordings,_=native.cohort(scope,"v2.2")
    methods=["mixed-student","all-student"]
    rows={p["name"]:native.load_scores(p,tokens,cases,native.score.V2_FIELDS,False).loc[s["token"]]
          for p in native.native_rows(raw,methods,dataset,"v2.2",tokens)}
    routes=chains(len(tokens),s["edges"]);clusters=[recordings[t] for t in s["token"]]
    with np.load(folder/"mask.npz") as z:loss=z["loss"]
    checks={}
    for name in methods:
        issued=s["base_slot"].copy();score=root_scores.copy()
        for _,path in routes:
            for e in path:
                i,j=s["edges"][e];prev=int(issued[i])
                issued[j]=s["student"][j] if name=="all-student" or loss[e] else s["t01"][e,prev]
                score[j]=values[e][64*prev+int(issued[j])]
        np.testing.assert_array_equal(s["ids"][np.arange(len(tokens)),issued],rows[name]["action_id"])
        np.testing.assert_allclose(score,rows[name]["score"],rtol=0,atol=2e-12)
        checks[name]=float(np.max(np.abs(score-rows[name]["score"])))
    reference=read(DEST/panel/"opened.json");effects={}
    for strength in ("01","04"):
        for p in RATES:
            forecast={};key=f"b{strength}-p{round(100*p):02d}"
            for name,fallback in (("base","base_slot"),("frames","r"+strength),("student","student")):
                score,agreement,_=run_policy(s["base_slot"],s["edges"],routes,s["t"+strength],s[fallback],p,root_scores,values)
                forecast[name]=score
                if name=="student" and p==.2:
                    short_chain_check(s["base_slot"],s["edges"],routes,s["t"+strength],s[fallback],p,values,score,agreement)
            prior=reference["pairwise"][key]["score"]
            np.testing.assert_allclose([forecast["base"].mean(),forecast["frames"].mean()],[prior["IL"],prior["arm"]],atol=2e-12,rtol=0)
            effects[key]={b:native.contrasts([forecast["student"][:,None]],[forecast[b][:,None]],clusters,["score"],10000,20261204)["score"]
                          for b in ("base","frames")}
    receipt={"status":"PASS","panel":panel,"native_rows":len(tokens),"recordings":len(set(clusters)),"mixed_outages":int(loss.sum()),
             "native_mixed_and_endpoint_errors":checks,"native_rewards_sha256":sha(folder/"rewards.npz"),
             "native_reference_seal":sha(raw/"summary.json"),"protocol":sha(REG),"student_contrasts":effects}
    atomic_json(folder/"opened.json",receipt)
    print(panel,effects["b01-p20"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("support","fixture","native","open"));p.add_argument("panel",choices=PANELS)
    p.add_argument("--workers",type=int,default=12);a=p.parse_args()
    if a.action=="support":make_support(a.panel)
    elif a.action=="open":open_results(a.panel)
    else:native_rewards(a.panel,a.workers,a.action=="fixture")
