"""Verify the public Edge comparison. No model packages or access to private data needed.

python -IB edge.py --check
python -IB edge.py --source-dir /path/to/pinned/repository/root --check
The source directory can instead contain five raw files named by the keys of sources.
Use --write with --source-dir to regenerate edge.json.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

OUT = Path(__file__).with_suffix(".json")
ROOT = "research/sjc-vla-archive-20261216/"
COMMIT = "f1ead53c02b26b067f6e070104b11115903e4605"
PATHS = {name: ROOT + "results/" + name for name in
         ("epoch_scores.csv", "high_score_summary.csv", "paired_ec.csv")}
PATHS.update({
    "batch1.json": ROOT + "projects/Alpamayo/1213-batch1-edge-navsim-drivor/records/main-results.json",
    "batch2.csv": ROOT + "projects/Alpamayo/1214-batch2-edge-navsim-drivor/records/navtest-scorecard-20261122.csv",
})
# Hash of the five (repository path, SHA256) pairs in the pinned Git tree.
MANIFEST = "aef3978b6f9f85d0a71cfb2552cfd8c2ab357f967a733bd263b5f679d6315f31"
AGGREGATE = "5aaa23dd93bccedf1785dc9911adbea83e31c4f1c9ae9144704c9e1c20052519"
EPOCHS = range(1, 11)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def pair(a, b):
    return [round(float(a), 6), round(float(b), 6)]


def difference(a, b):
    return pair(a[0]-b[0], a[1]-b[1])


def read_source(folder):
    sources, raw = {}, {}
    for name, path in PATHS.items():
        origin = folder / path
        if not origin.exists():
            origin = folder / name
        data = origin.read_bytes()
        raw[name] = data.decode("utf-8-sig")
        sources[name] = dict(path=path, sha256=hashlib.sha256(data).hexdigest())
    def rows(key):
        return list(csv.DictReader(io.StringIO(raw[key])))
    first = json.loads(raw["batch1.json"])
    require(first["status"] == "PASS" and first["seed"] == 20261122, "batch1")
    groups = first["groups"]
    for i in map(str, EPOCHS):
        require(groups["g3"][i]["checkpoint"] == groups["g4"][i]["checkpoint"]
                and len(groups["g3"][i]["checkpoint"]) == 64, "shared G3/G4 checkpoint")
        require(all(t[i]["coverage"] == 12146 for t in groups.values()), "batch1 coverage")
    def series(group):
        return [pair(group[str(i)]["pdms"],group[str(i)]["epdms"]) for i in EPOCHS]
    batch1 = {g: series(groups[g]) for g in ("g3","g4")}
    table = rows("batch2.csv")
    require(len(table)==40 and all(t["seed"]=="20261122" and t["coverage"]=="12146"
            and t["status"]=="已验收" for t in table), "batch2")
    b = {(t["model"], int(t["epoch"])):pair(t["PDMS_v1"],t["ePDMS_v2_single_stage"]) for t in table}
    batch2 = {name:[b[g,i] for i in EPOCHS] for name,g in
              (("GD1","G1"),("GA1","G2"),("GD2","G5"),("GA2","G2V2"))}
    lines = rows("epoch_scores.csv")
    require(len(lines)==30 and all(t["evaluation_seed"]=="20261122" for t in lines), "formal epochs")
    f = {(t["model"].upper(),int(t["epoch"])):t for t in lines}
    formal = {g:[pair(f[g,i]["pdms"],f[g,i]["epdms"]) for i in EPOCHS]
              for g in ("GA1","GA2","GA2-EC")}
    ec = rows("paired_ec.csv")
    require(sorted(int(t["epoch"]) for t in ec)==list(EPOCHS), "EC epochs")
    for t in ec:
        i = int(t["epoch"])
        a,b = f["GA2",i], f["GA2-EC",i]
        require(a["checkpoint_sha256"] == b["checkpoint_sha256"] == t["checkpoint_sha256"], "EC weights")
        for m in ("pdms","epdms"):
            v,w = float(a[m]),float(b[m])
            require(v==float(t[m+"_before"]) and w==float(t[m+"_after"]) and
                    abs(w-v-float(t[m+"_delta"]))<1e-9, "paired EC scores")
    summary = rows("high_score_summary.csv")
    require(len(summary)==5, "formal summary")
    results = {t["模型"]:pair(t["NAVTEST v1 PDMS"],t["NAVTEST v2 ePDMS"]) for t in summary}
    for t in summary:
        key = t["模型"]
        if key in formal:
            epoch = int(t["权重"][1:])
            require([i for i in EPOCHS if f[key,i]["selected"]=="True"]==[epoch] and
                    [round(x,2) for x in formal[key][epoch-1]]==results[key], "selected result")
    return dict(sources=sources,batch1=batch1,batch2=batch2,formal=formal,reported=results,
                G1_E10_median_lateral_P90_minus_P10_m=first["final_epoch_candidate_diagnostics"]["g1"]["lateral_m"])


def summarize(inputs):
    require(hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()==AGGREGATE, "stored inputs")
    m = inputs["sources"]
    require({k:v["path"] for k,v in m.items()}==PATHS, "archive paths")
    require(hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()==MANIFEST,"source hashes")
    first,second,formal = (inputs[k] for k in ("batch1","batch2","formal"))
    for group in (first,second,formal):
        require(all(len(v)==10 and all(len(a)==2 and all(0<=x<=100 for x in a) for a in v)
                    for v in group.values()), "ten score pairs per model")
    g34 = [difference(x,y) for x,y in zip(first["g3"],first["g4"])]
    require(all(a[0]>0 for a in g34), "G3 vs G4")
    require(second["GD1"][-1][0]==95.084747 and second["GA1"][-1][0]==95.122555,"batch2 E10")
    selected = dict(GA1=10,GA2=10,**{"GA2-EC":9})
    for name,epoch in selected.items():
        a = formal[name]
        col = int(name!="GA1")
        require(1+max(range(10), key=lambda i:a[i][col])==epoch and
                [round(x,2) for x in a[epoch-1]]==inputs["reported"][name], "formal selection")
    require(formal["GA1"][2][0]==93.370244 and formal["GA1"][9][0]==95.549196, "GA1 epochs")
    calls = 103288*64*10
    return dict(repo="IDayday/VLA-AD",commit=COMMIT,inputs=inputs,
        scope="NAVTEST. Pairs in epoch order are [v1 PDMS, v2 single-stage ePDMS], 0-100. Test used in selection.",
        caveats="Batch 1/2: 84225 training scenes. Formal: 103288 incl. validation. One main seed. Epochs correlated. Only G3/G4 shared proposals and paired GA2/EC comparisons isolate a readout change here.",
        batch1_G3_minus_G4=g34,
        batch2_GA1_minus_GD1=[difference(a,b) for a,b in zip(second["GA1"],second["GD1"])],
        selected_epoch=selected,
        GA1_E10_minus_E3=difference(formal["GA1"][9],formal["GA1"][2]),
        EC_minus_GA2_E9=difference(formal["GA2-EC"][8],formal["GA2"][8]),
        exposure=dict(Edge_per_formal_run_online_candidate_scores=calls,
                      D0_fit_cached_labels=6546*24, D0_pool_fit_visits=6546*16*24,
                      ratio_to_cached_labels=round(calls/(6546*24),4),
                      ratio_to_pool_visits=round(calls/(6546*16*24),4),
                      note="Nominal online scores versus stored labels or repeated training visits. Not independent samples or a causal scale ablation."))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir",type=Path)
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--write",action="store_true")
    args = ap.parse_args()
    if args.write and not args.source_dir:
        ap.error("--write requires --source-dir")
    data = read_source(args.source_dir) if args.source_dir else json.loads(OUT.read_bytes())["inputs"]
    doc = summarize(data)
    if args.write:
        OUT.write_text(json.dumps(doc,ensure_ascii=False,indent=1,allow_nan=False)+"\n",encoding="utf-8")
    if args.check or not args.write:
        require(doc == json.loads(OUT.read_bytes()), "edge.json consistency")
        print("PASS Edge", "source hashes and cross-table comparisons" if args.source_dir else "aggregate consistency only")
