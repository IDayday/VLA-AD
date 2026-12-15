"""Native one-plan v1.1 and v2.2 scores for fresh public ReCogDrive paired outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"src/projection"),str(ROOT/"src")]
import score_main as projection
from clock_policy import clock_bank
from comparators import controls
from method import bank
from operators import compose
from inputs_v1 import BINDING,QWEN_BASE,digest,file_bytes,finite_plan,read_json
import score_v1 as v1
from v2 import score as v2
from infer import atomic,write,filehash,seed_for

ARMS=("aa","bb","ab","ba","low","high","endpoint","rlsmooth","il_low","mid","free_rl","posavg","retime",
      "anchored","free_clock","constant_accel","uniform")


def predictions(folder):
    gate=read_json(folder/"acceptance.json")
    protocol=read_json(folder/"protocol.json")
    if gate["status"]!="accepted" or filehash(folder/"protocol.json")!=gate["protocol_sha256"] or protocol["root_seed"]!=20261202:
        raise ValueError("Unaccepted or unexpected inference source")
    found={}
    checks={}
    for path in sorted(folder.glob("rank-*/[0-9]*.json")):
        data=file_bytes(path)
        h=digest(data)
        if path.with_suffix(".sha256").read_text().strip()!=h:
            raise ValueError("Fresh prediction shard digest changed")
        checks[str(path)]=h
        for row in json.loads(data):
            t=row["token"]
            if t in found or row["seed"]!=seed_for(t) or not row["rng_sha256"]:
                raise ValueError("Unpaired, duplicate or unexpected ReCogDrive prediction")
            found[t]=row
    if len(found)!=gate["scenes"]:
        raise ValueError("Missing inference records")
    return found,checks


def score_chunk(chunk,version,output,key,origins):
    target=output/"raw"/(key+".pkl.gz")
    receipt=target.with_suffix(".json")
    if receipt.exists():
        meta=read_json(receipt)
        if meta["run_hash"]!=origins or meta["sha256"]!=filehash(target):
            raise ValueError("Corrupt or stale checkpoint")
        return len(chunk),meta["calls"]
    rows=[]
    calls=0
    for record,case in chunk:
        t=record["token"]
        a,b=(finite_plan(record[k]) for k in ("il","rl"))
        if record["log_name"]!=case["log_name"]:
            raise ValueError("Original feature/log mismatch")
        twist,_=projection.observed_twist(case)
        arms=bank(a.copy(),b.copy(),twist)
        arms.update(controls(b.copy()))
        arms.update(clock_bank(a.copy(),b.copy(),twist))
        arms.update(ab=compose(a,b),ba=compose(b,a))
        if set(arms)!=set(ARMS) or not np.array_equal(a,arms["aa"]) or not np.array_equal(b,arms["bb"]):
            raise ValueError("Unexpected reconstruction or changed diagonal")
        plans=[]
        lookup={}
        ids=[]
        for name in ARMS:
            tr=np.ascontiguousarray(finite_plan(arms[name]))
            h=tr.tobytes()
            if h not in lookup:
                lookup[h]=len(plans)
                plans.append(tr)
            ids.append(lookup[h])
        payload={"token":t,"candidate_count":1,"model":"public-recogdrive","plans":plans,"seeds":range(len(plans))}
        if version==1:
            raw=v1.score_case(1,dict(case,metric_cache=case["cache_v1"]),payload,v1.settings)
        else:
            raw=v2.score_case(2,case,payload,v2.settings)
        rows.extend(dict(raw[i],cell=arm,seed=record["seed"],log_name=case["log_name"])
                    for arm,i in zip(ARMS,ids,strict=True))
        calls+=len(plans)
    data=gzip.compress(pickle.dumps(rows,protocol=5),compresslevel=1,mtime=0)
    atomic(target,data)
    write(receipt,dict(sha256=digest(data),run_hash=origins,scenes=len(chunk),calls=calls))
    return len(chunk),calls


def summarize(output,tokens,version,run_hash):
    all_rows=[]
    for p in sorted((output/"raw").glob("*.pkl.gz")):
        meta=read_json(p.with_suffix(".json"))
        data=file_bytes(p)
        if meta["sha256"]!=digest(data) or meta["run_hash"]!=run_hash:
            raise ValueError("Score checkpoint identity changed")
        all_rows.extend(pickle.loads(gzip.decompress(data)))
    df=pd.DataFrame.from_records(all_rows)
    del all_rows
    if df.duplicated(["cell","token"]).any() or len(df)!=len(ARMS)*len(tokens):
        raise ValueError("Incomplete public-scoring coverage")
    if version==2:
        from aggregate import reduce_seed,V2_FIELDS
        metrics=("score",*V2_FIELDS)
    else:
        metrics=v1.METRICS
    final={}
    summaries={}
    for cell in ARMS:
        tab=df[df.cell==cell].copy()
        if set(tab.token)!=tokens:
            raise ValueError("Public evaluation did not cover the intended tokens")
        if version==2:
            tab,official=reduce_seed(tab,2,None)
        else:
            official=dict(value=float(tab.score.mean()*100))
        frame=tab[["token","log_name",*metrics]].set_index("token").sort_index()
        final[cell]=frame
        summaries[cell]=official
        atomic(output/f"{cell}.csv.gz",gzip.compress(frame.to_csv().encode(),compresslevel=3,mtime=0))
    return final,summaries


def uncertainties(final,metrics,output):
    sys.path.insert(0,str(ROOT/"src/v2"))
    from contrast import estimate
    from recordings import session
    logs=np.array([session(x) for x in final["aa"].log_name])
    effects=[]
    contrasts={"geometry":{"aa":-.5,"ba":.5,"ab":-.5,"bb":.5},
               "clock":{"aa":-.5,"ab":.5,"ba":-.5,"bb":.5},"interaction":{"aa":1,"bb":1,"ab":-1,"ba":-1}}
    for metric in metrics:
        values={cell:frame[metric].to_numpy(float)*100 for cell,frame in final.items()}
        spec={cell:y for cell,y in values.items()}
        for cell in ARMS:
            for reference in ("aa","bb","posavg","retime","free_clock","constant_accel"):
                if cell!=reference:
                    spec[f"{cell}_minus_{reference}"]=values[cell]-values[reference]
        for key,coef in contrasts.items():
            spec[key]=sum(values[c]*weight for c,weight in coef.items())
        point,lo,hi,units,count=estimate(np.column_stack(list(spec.values())),logs)
        for i,name in enumerate(spec):
            effects.append(dict(metric=metric,quantity=name,mean=point[i],low=lo[i],high=hi[i],
                                scenes=int(units[i]),recordings=int(count[i])))
    pd.DataFrame(effects).to_csv(output/"recording-effects.csv",index=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--version",type=int,choices=(1,2),required=True)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--name",required=True)
    p.add_argument("--workers",required=True,type=int)
    args=p.parse_args()
    start=monotonic()
    out=ROOT/"results/public_recog"/args.name
    for d in ("raw","cache"):
        (out/d).mkdir(exist_ok=True,parents=True)
    for k in ("XDG_CACHE_HOME","TMPDIR","NUMBA_CACHE_DIR","MPLCONFIGDIR"):
        path=out/"cache"/k.lower()
        path.mkdir(exist_ok=True)
        os.environ[k]=str(path)
    preds,checks=predictions(args.input)
    split=read_json(args.input/"protocol.json")["split"]
    binding=read_json(BINDING)
    raw_rows=binding[split] if split!="TRAIN" else binding["TRAIN"]+binding["TUNE"]
    rows=[r for r in raw_rows if r["token"] in preds]
    if len(rows)!=len(preds):
        raise ValueError("Absent matching official scoring case")
    query_path=QWEN_BASE/"resources/nav-queries.json"
    query_all=read_json(query_path)
    projection.query_rows={r["query"]:query_all[r["query"]] for r in rows}
    del query_all
    scripts=[Path(__file__),ROOT/"src/projection"/"score_main.py",ROOT/"src/projection"/"method.py",
             ROOT/"src/projection/comparators.py",ROOT/"src/projection/clock_policy.py",ROOT/"src/operators.py"]
    protocol=dict(release="owl10/ReCogDrive-2B",version=args.version,split=split,cells=ARMS,seed=20261202,
                  predictions=checks,score_binding=filehash(BINDING),observed_frame_index=filehash(query_path),
                  code={str(k):filehash(k) for k in scripts})
    data=v2.encoded(protocol)
    run_hash=digest(data)
    if (out/"protocol.json").exists() and digest(file_bytes(out/"protocol.json"))!=run_hash:
        raise ValueError("Changed public evaluation sources")
    atomic(out/"protocol.json",data)
    if args.version==1:
        v1.init_worker(out/"cache")
    else:
        v2.initialize(split,out/"cache")
    ordered=sorted(rows,key=lambda r:(r["log_name"],r["token"]))
    count=calls=0
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        jobs=[]
        for start_idx in range(0,len(ordered),24):
            batch=[(preds[r["token"]],r) for r in ordered[start_idx:start_idx+24]]
            jobs.append(pool.submit(score_chunk,batch,args.version,out,f"block-{start_idx:05d}",run_hash))
        for task in as_completed(jobs):
            n,k=task.result()
            count+=n
            calls+=k
            if count%240==0 or count==len(rows):
                print(f"v{args.version} {count}/{len(rows)} in {monotonic()-start:.1f}s",flush=True)
    final,summary=summarize(out,set(preds),args.version,run_hash)
    uncertainties(final,list(final["aa"].columns.drop("log_name")),out)
    write(out/"acceptance.json",dict(status="accepted",scenes=count,native_calls=calls,cells=summary,
                                  elapsed_s=monotonic()-start,protocol_sha256=run_hash))
    print("Accepted",count,flush=True)


if __name__=="__main__":
    main()
