"""Report observed changes and recording-cluster intervals from official scores."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys

import numpy as np
import pandas as pd

from source import HOME, ORIGINAL, read, write
from capture import digest
from recording_stats import grouped

BASE={
    "v1":(ORIGINAL/"runtime/edge-target-explore/human-same-anchor-ab/initial/TEST/v1/complete.json","e10-a00"),
    "v2":(ORIGINAL/"runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/native-v2/complete.json","proposal-ensemble-se2-mean"),
    "navhard":(ORIGINAL/"runtime/edge-target-explore/ensemble-navhard-exact/native/complete.json","proposal-ensemble-se2-mean"),
}


def scores(path, arm):
    r=read(path)
    model=r["models"][arm]
    rows=path.parent/arm/"per-scene.csv.gz"
    if digest(rows)!=model["files_sha256"][rows.name]:
        raise ValueError(f"Changed official data at {rows}")
    frame=pd.read_csv(rows,dtype={"token":str}).set_index("token")
    if not frame.index.is_unique or len(frame)!=r["scenes"] or not r["full_split_covered"]:
        raise ValueError("Invalid official prediction population")
    return frame,model


def navtest(new, base, mode):
    arm=BASE[mode][1]
    truth, proof=scores(base,arm)
    source=ORIGINAL/"runtime/corpus-raw/TEST"
    tokens=np.load(source/"token.npy",allow_pickle=False).astype(str)
    groups=np.load(source/"session.npy",allow_pickle=False).astype(str)
    if set(tokens)!=set(truth.index) or len(tokens)!=12146:
        raise ValueError("Unexpected NAVTEST 12146-case population")
    baseline=truth.loc[tokens,"score"].to_numpy()*100
    assert abs(float(baseline.mean())-proof["value"])<1e-8
    findings={}
    for k in read(new)["models"]:
        values,res=scores(new,k)
        assert set(values.index)==set(tokens)
        raw=values.loc[tokens,"score"].to_numpy()*100
        assert abs(float(raw.mean())-res["value"])<1e-8
        stats=grouped(raw-baseline,groups,44)
        stats.update(score=res["value"],baseline=proof["value"])
        findings[k]=stats
    return findings


def navhard(new, base):
    sys.path.insert(0,str(ORIGINAL/"src"))
    import score_navsim as official

    cohort=official.load_cohort(official.BINDING.read_bytes(),"NAVHARD")
    mapping=official.load_mapping(official.HARD_MAPPING.read_bytes(),cohort,cohort)
    if len(mapping)!=225 or len(cohort)!=5912:
        raise ValueError("Unexpected exact NavHard population")
    groups=[cohort[first[0]]["log_name"].rsplit("_",2)[0] for first in mapping]

    def values(path,arm):
        table,model=scores(path,arm)
        if set(table.index)!=set(cohort):
            raise ValueError("Different NavHard request identity")
        keys={token:i for i,token in enumerate(table.index)}
        reward=table["score"].to_numpy()
        weight=table["weight"].to_numpy()
        rows=[]
        for starts, branches in mapping.items():
            leaders=reward[[keys[token] for token in starts]]
            trails=[]
            for branch in zip(*branches,strict=True):
                idx=[keys[token] for token in branch]
                trails.append(np.average(reward[idx],weights=weight[idx]))
            trails=np.asarray(trails)
            rows.append((np.mean(leaders*trails),np.mean(leaders),np.mean(trails)))
        rows=100*np.asarray(rows)
        if not np.allclose(rows.mean(0),[model[k] for k in ("value","stage1","stage2")],atol=1e-8,rtol=0):
            raise ValueError("Two-stage group aggregation disagrees with the official ePDMS")
        return rows

    original=values(base,BASE["navhard"][1])
    comparison={}
    for arm in read(new)["models"]:
        actual=values(new,arm)
        change=actual-original
        comparison[arm]={k:grouped(change[:,i],groups,34) for i,k in enumerate(("overall","stage1","stage2"))}
    return comparison


def hugsim():
    sys.path.insert(0,str(ORIGINAL/"src/edge_evening"))
    from hug_pairs import episode

    arm="proposal-ensemble-se2-mean"
    reference=ORIGINAL/"runtime/edge-evening/hugsim/corrected_heading_v1"/arm/"full"
    receipts=sorted((HOME/"results/hugsim").glob("*/full/complete.json"))
    if not receipts:
        return
    cache=HOME/"results/hugsim/paired-effects.json"
    stored=read(cache) if cache.is_file() else {}
    if all(p.parent.parent.name in stored for p in receipts):
        return
    with ThreadPoolExecutor(max_workers=8) as workers:
        def summarize(root, name):
            files=sorted((root/"episodes"/name).glob("*/*/accepted.json"))
            r=dict(workers.map(episode,files))
            if len(r)!=436:
                raise ValueError(f"Expected all 436 genuine episodes in {root}")
            return r
        base=summarize(reference,arm)
        keys=sorted(base)
        metrics=list(base[keys[0]]["metrics"])
        groups=[base[key]["reconstruction"] for key in keys]
        for file in receipts:
            name=file.parent.parent.name
            if name in stored:
                continue
            result=summarize(file.parent,name)
            if set(result)!=set(base):
                raise ValueError("Different official HUGSIM scenario population")
            conditions=("first","scenario","seed","session_seed","controller","reconstruction")
            if any(result[k][f]!=base[k][f] for f in conditions for k in keys):
                raise ValueError("Different initial HUGSIM observation, reconstruction or seed")
            body={}
            for metric in metrics:
                vals=np.array([result[k]["metrics"][metric] for k in keys])
                baseline=np.array([base[k]["metrics"][metric] for k in keys])
                summary=grouped(vals-baseline,groups,81)
                summary.update(mean=float(vals.mean()),original=float(baseline.mean()))
                body[metric]=summary
            stored[name]={"official":str(file),"official_sha256":digest(file),"metrics":body,
                          "baseline":str(reference/"complete.json"),"coverage":len(result)}
        write(cache,stored)
        print(cache,flush=True)


def baseline_comparison():
    for scope in ("original","synthetic"):
        findings={}
        for protocol,(base,name) in BASE.items():
            split="NAVHARD" if protocol=="navhard" else "TEST"
            new=HOME/"results"/scope/split/"official"/protocol/"complete.json"
            if new.is_file():
                values=navhard(new,base) if protocol=="navhard" else navtest(new,base,protocol)
                findings[protocol]={"scores":values,"original":str(base),"new":str(new)}
        if findings:
            path=HOME/"results"/scope/"paired-differences.json"
            write(path,findings)
            print(path,flush=True)


if __name__=="__main__":
    baseline_comparison()
    hugsim()
