"""Summarize accepted scene-level factorial scores under complete driving-log resampling."""
import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


def records(root):
    receipt = json.loads((root / "acceptance.json").read_text())
    assert receipt["status"] == "accepted"
    seen = set()
    for file in sorted((root / "scores").glob("*.jsonl")):
        for line in file.read_text().splitlines():
            raw = json.loads(line)
            if raw["token"] in seen:
                raise ValueError("repeated scene")
            seen.add(raw["token"])
            row = {k: raw[k] for k in ("token", "log_id", "seed", "len_a", "len_b", "len_ext_a", "len_ext_b")}
            sa, sb = raw["sources"]["a"], raw["sources"]["b"]
            for k in ("processed_input_sha256", "expert_noise_sha256"):
                if k in sa and k in sb and sa[k] != sb[k]:
                    raise ValueError(f"different paired {k}: {raw['token']}")
            for arm, fields in raw["scores"].items():
                for metric, val in fields.items():
                    row[f"{arm}.{metric}"] = val
            yield row
    if len(seen) != receipt["scenes"]:
        raise ValueError("incomplete input")


def three_factor(scores):
    codes = {"000":"aa","111":"bb","011":"ext_ab","100":"ext_ba",
             "010":"aba","001":"aab","101":"bab","110":"bba"}
    result = {}
    for axis, name in enumerate(("geometry3", "range", "pace")):
        changes = []
        for order in itertools.permutations(range(3)):
            state = ["0"] * 3
            for k in order:
                lo = codes["".join(state)]
                state[k] = "1"
                hi = codes["".join(state)]
                if k == axis:
                    changes.append(scores[hi] - scores[lo])
                    break
        result[name] = sum(changes) / 6
    return result


def effects(s, a, b):
    g = .5 * (s[b] - s["aa"] + s["bb"] - s[a])
    t = .5 * (s[a] - s["aa"] + s["bb"] - s[b])
    interaction = s["bb"] - s[b] - s[a] + s["aa"]
    return {"geometry":g, "timing":t,"interaction":interaction, "absolute_interaction":np.abs(interaction),
            "timing_minus_geometry":t-g, "ab_minus_bb":s[a]-s["bb"],
            "ba_minus_aa":s[b]-s["aa"], "ab_minus_aa":s[a]-s["aa"], "bb_minus_ba":s["bb"]-s[b]}


def metrics(frame):
    out = {}
    sup_ab = frame.len_b <= frame.len_ext_a + 1e-8
    sup_ba = frame.len_a <= frame.len_ext_b + 1e-8
    for field in [x[3:] for x in frame if x.startswith("aa.")]:
        s = {x.split(".")[0]:frame[x] for x in frame if x.endswith("."+field)}
        vals = {**s, "net":s["bb"]-s["aa"]}
        for op, a,b in (("arc4","ab","ba"),("polar","polar_ab","polar_ba"),("arc5","ext_ab","ext_ba")):
            if a not in s: continue
            vals.update({f"{op}.{k}":v for k,v in effects(s,a,b).items()})
        if "aba" in s:
            three = three_factor(s)
            assert np.max(np.abs(sum(three.values()) - vals["net"])) < 1e-8
            vals.update(three)
            for name,(hi,lo) in {"pace_at_A":("aab","aa"),"pace_at_B":("bb","bba"),
                                 "range_at_A":("aba","aa"),"range_at_B":("bb","bab")}.items():
                vals[name] = s[hi]-s[lo]
            # Score-only worst-case bounds, one arbitrary [0,1] outcome per unsupported cross.
            ab,ba=s["ext_ab"],s["ext_ba"]
            for side, low,high in (("low",0.,1.),("high",1.,0.)):
                g = .5*(ba.where(sup_ba,low)-s["aa"]+s["bb"]-ab.where(sup_ab,high))
                vals["geometry_"+side]=g
                vals["timing_"+("high" if side=="low" else "low")] = vals["net"]-g
            vals["distance_only_vs_rl"]=s["aba"]-s["bb"]
        out.update({field+"."+k:v for k,v in vals.items()})
    return pd.DataFrame(out,index=frame.index)


def summarize(values, logs, draws=4000):
    v = values.to_numpy(dtype=float)
    if not np.isfinite(v).all(): raise ValueError("nonfinite metric")
    codes,levels = pd.factorize(logs)
    n, width = len(levels),v.shape[1]
    sizes = np.bincount(codes,minlength=n)
    sums = np.zeros((n,width)); np.add.at(sums,codes,v)
    rng = np.random.default_rng(20261202)
    counts = rng.multinomial(n,np.full(n,1/n),size=draws)
    boot = counts@sums / (counts@sizes)[:,None]
    ci = np.quantile(boot,[.025,.975],axis=0)
    return {key:dict(mean=float(mu),lo=float(lo),hi=float(hi)) for key,mu,lo,hi in zip(values,v.mean(0),*ci)}


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(records(args.root)).sort_values("token").reset_index(drop=True)
    frame.to_csv(args.out/"scene-metrics.csv.gz",index=False)
    frame[["len_ext_a","len_ext_b"]]=frame[["len_ext_a","len_ext_b"]].astype(float)
    values=metrics(frame)
    result=dict(n=len(frame),logs=frame.log_id.nunique(),zero_length=int(((frame.len_a<=1e-10)|(frame.len_b<=1e-10)).sum()),
                full=summarize(values,frame.log_id))
    sessions=frame.log_id.str.replace(r"_\d+_\d+$","",regex=True)
    result["sessions"]=int(sessions.nunique())
    result["session_cluster"]=summarize(values,sessions)
    if frame.len_ext_a.notna().all():
        shared=(frame.len_b<=frame.len_ext_a+1e-8)&(frame.len_a<=frame.len_ext_b+1e-8)
        result["support"] = dict(n=int(shared.sum()), fraction=float(shared.mean()),
                                 ab=float((frame.len_b<=frame.len_ext_a+1e-8).mean()),
                                 ba=float((frame.len_a<=frame.len_ext_b+1e-8).mean()))
        short = values[[k for k in values if k.startswith("score.")]]
        for name,mask in (("supported",shared),("unsupported",~shared)):
            if mask.any(): result[name]=summarize(short.loc[mask],frame.log_id[mask])
    (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
