"""Recompute a HUG comparison or stopping-rule difference from a portable per-case JSONL table."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def uncertainty(samples, domains, source_groups):
    samples=np.asarray(samples,dtype=float)
    ok=np.isfinite(samples)
    vals=samples[ok]
    domains=np.asarray(domains)[ok]
    source_groups=np.asarray(source_groups)[ok]
    if not len(vals):
        return dict(n=0,mean=None,ci95=None,source_group_ci=None)
    strata=[np.flatnonzero(domains==d) for d in sorted(set(domains))]
    rng=np.random.default_rng(20261202)
    draws=np.column_stack([rng.choice(g,(10000,len(g)),replace=True) for g in strata])
    groups=defaultdict(list)
    for i,g in enumerate(source_groups):
        groups[g].append(i)
    group_interval=None
    if len(groups)>1:
        sizes=np.array([len(idx) for idx in groups.values()])
        totals=np.array([vals[idx].sum() for idx in groups.values()])
        indices=np.random.default_rng(20261202).integers(0,len(groups),(5000,len(groups)))
        group_interval=np.quantile(totals[indices].sum(axis=1)/sizes[indices].sum(axis=1),[.025,.975]).tolist()
    return dict(n=len(vals),mean=float(vals.mean()),ci95=np.quantile(vals[draws].mean(axis=1),[.025,.975]).tolist(),source_group_ci=group_interval)


def calculate(path,span,metric,contrast):
    with path.open() as f:
        rows=[json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError("The input file is empty")
    if "contrast" in rows[0]:
        rows=[r for r in rows if r["contrast"]==contrast]
        if not rows:
            raise ValueError(f"No rows for {contrast}")
        key={"full":"full_episode","paired-time":"common_prefix","score":"official"}.get(span)
        if key is None:
            raise ValueError("The confirmation supports full, paired-time and score")
        def difference(r,which):
            d=r[which]["measurements"][key]
            a,b=d["arm"][metric],d["comparator"][metric]
            return np.nan if a is None or b is None else a-b
        original=np.array([difference(r,"original") for r in rows])
        current=np.array([difference(r,"new") for r in rows])
        labels=("new","original","new_minus_original")
        expected_key=("comparisons",contrast,key,metric)
    elif "cells" in rows[0]:
        if contrast!="ba_minus_bb":
            raise ValueError("The four-cell table is BA minus BB in two controllers")
        key={"full":"whole","paired-time":"within_controller_common_prefix","four-time":"all_four_common_prefix","score":"official_scores"}[span]
        def difference(r,which):
            c=r["cells"]
            a,b=[c[which+"_"+arm]["measurements"][key][metric] for arm in ("ba","bb")]
            return np.nan if a is None or b is None else a-b
        original=np.array([difference(r,"official") for r in rows])
        current=np.array([difference(r,"uncapped") for r in rows])
        labels=("uncapped","official","uncapped_minus_official")
        expected_key=("contrasts",key,metric)
    else:
        raise ValueError("Expected paired-confirmation-cases.jsonl or stopping-rule-four-cells.jsonl")
    if len({r["reconstruction"] for r in rows})!=len(rows):
        raise ValueError("Expected one paired row per reconstruction for this contrast")
    groups=[r["source_group"] for r in rows];dom=[r["dataset"] for r in rows]
    estimates={name:uncertainty(data,dom,groups) for name,data in zip(labels,(current,original,current-original))}
    return estimates,expected_key


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("table",type=Path)
    p.add_argument("--span",choices=("full","paired-time","four-time","score"),default="full")
    p.add_argument("--metric",default="p95_abs_jerk_mps3")
    p.add_argument("--contrast",default="ba_minus_bb")
    p.add_argument("--verify-summary",type=Path)
    args=p.parse_args()
    stats,lookup=calculate(args.table,args.span,args.metric,args.contrast)
    if args.verify_summary:
        ref=json.loads(args.verify_summary.read_bytes())
        for k in lookup:ref=ref[k]
        if "new" in stats:
            expected=(ref,ref["old_effect_on_same_reconstructions"],ref["new_minus_old_effect"])
        else:
            expected=(ref["uncapped_ba_minus_bb"],ref["official_ba_minus_bb"],ref["uncapped_minus_official_difference_in_differences"])
        for value,target in zip(stats.values(),expected):
            if value["n"]!=target["n"]:raise ValueError("Denominators differ")
            for k in ("mean","ci95","source_group_ci"):
                if value[k] is not None or target[k] is not None:
                    np.testing.assert_allclose(value[k],target[k],atol=1e-12,rtol=0)
    print(json.dumps(dict(metric=args.metric,span=args.span,contrast=args.contrast,estimates=stats),indent=2))

if __name__=="__main__":
    main()
