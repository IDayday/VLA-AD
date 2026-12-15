"""Post-hoc boundary analysis with a shared exact event for repeated poses."""
from collections import Counter, defaultdict
import gzip

import numpy as np

from motion_symbolic import BOUNDS, OUT, PAD, Poly, digest, load, read, roster, write, z3
from motion_symbolic_audit import cross_solver


def atom(poly,t,delta):
    if any(poly.lo[t]>2*delta):
        return z3.BoolVal(False)
    parts=[]
    for row in poly.introws[t,poly.hi[t]>2*delta]:
        lhs=sum(int(k)*v for k,v in zip(row[:3],poly.var.values()) if k)
        parts.append(lhs<=int(delta-row[3]))
    return z3.And(parts)


def check(paths,speeds,obs,folder,ident):
    poses=defaultdict(list)
    for w,a,label in obs:
        for t,p in enumerate(paths[a]):
            key=((w if t else -1),t,*p)
            poses[key].append((w,a,t))
    var=dict(zip(("g","L","W"),z3.Reals("g L W")))
    refs={}
    polys={(w,a):Poly(paths[a],speeds[w],var) for w,a,_ in obs}
    s=z3.SolverFor("QF_LRA")
    s.set(timeout=5000)
    for v,(lo,hi) in zip(var.values(),BOUNDS):
        s.add(v>=float(lo),v<=float(hi))
    nshared=0
    for key,occur in poses.items():
        if len(occur)<2: continue
        gate=z3.Bool(f"sample_{nshared}")
        nshared+=1
        w,a,t=occur[0]
        p=polys[w,a]
        # b represents the true closed-contact predicate for the shared frame.
        # Relax it in each direction while demanding one value for all its uses.
        s.add(z3.Implies(gate,atom(p,t,PAD)),
              z3.Implies(z3.Not(gate),z3.Not(atom(p,t,-PAD))))
        for ref in occur:
            refs[ref]=gate
    for w,a,label in obs:
        p=polys[w,a]
        frames=[refs[(w,a,t)] if (w,a,t) in refs else atom(p,t,label*PAD) for t in range(17)]
        hit=z3.Or(frames)
        s.add(hit if label==1 else z3.Not(hit))
    res=str(s.check())
    status=None
    out=None
    if res=="unsat":
        smt="(set-logic QF_LIRA)\n"+s.to_smt2()
        status=cross_solver(smt)
        assert status=="unsat"
        p=folder/(ident+".smt2.gz")
        with gzip.open(p,"wt") as f:
            f.write(smt)
        out=p.name
    return dict(z3=res,cvc5=status,shared_frames=nshared,file=out)


def main():
    cases=[]
    folder=OUT/"shared-smt"
    folder.mkdir(exist_ok=True)
    for r in roster():
        row=read(OUT/"full"/(r["id"]+".json"))
        data,_,_=load(r["panel"])
        for c in row["cells"]:
            if c["status"]!="numerical_boundary": continue
            label,=list(c["witnesses"])
            w,a=c["w"],c["a"]
            fb=[*row["obs"],(w,a,-int(label))]
            result=check(data["paths"][r["idx"]],data["speeds"][r["idx"]],fb,folder,f'{r["id"]}-{w}-{a}')
            cases.append(dict(id=r["id"],panel=r["panel"],w=w,a=a,retained_witness=int(label),
                              pred=int(label) if result["z3"]=="unsat" else 0,**result))
    write(OUT/"shared-boundary.json",dict(scope="posthoc_only",cases=cases,
          new=sum(bool(r["pred"]) for r in cases),pending=sum(not r["pred"] for r in cases)))
    print(Counter(x["z3"] for x in cases))


if __name__=="__main__":
    main()
