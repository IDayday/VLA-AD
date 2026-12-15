"""Independent corner projection certificates and replayable SMT-LIB obligations."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D, getcontext
from functools import lru_cache
import gzip
import math
from time import perf_counter

import mpmath as mp
from motion_symbolic import (BOUNDS, MIN_MARGIN, OUT, PAD, SCALE, State, digest,
                             load, projection_rows, read, roster, write, z3)
import cvc5
import numpy as np

getcontext().prec = 65
mp.mp.dps = 77
mp.iv.dps = 77
H = D(".5")
ATOL = D("1e-52")
EDGES = [100,15,D("4.5"),1]


@lru_cache(maxsize=100000)
def angle(yaw):
    value=mp.mpf(yaw)
    iv=mp.iv.mpf(yaw)
    c,s=(D(mp.nstr(fn(value),72)) for fn in (mp.cos,mp.sin))
    # Directed intervals explicitly check the trigonometric approximation for each input.
    for val,fn in ((c,mp.iv.cos),(s,mp.iv.sin)):
        assert abs(fn(iv)-mp.iv.mpf(str(val))) < mp.iv.mpf("1e-67")
    return c,s


class Corner:
    def __init__(self, path, v):
        self.times=[]
        self.error=D(0)
        rounded=np.rint(projection_rows(path,v)*SCALE).astype(np.int64)
        for t,(x0,y0,yaw) in enumerate(path):
            x,y=D(float(x0)),D(float(y0))
            c,s=angle(float(yaw))
            ego=[(x+i*c-j*s,y+i*s+j*c) for i in (D("-1.5"),D("1.5")) for j in (D("-.8"),D(".8"))]
            axes=[(D(1),D(0)),(D(0),D(1)),(c,s),(-s,c)]
            frame=[]
            for j,(u,n) in enumerate(axes):
                ep=[ex*u+ey*n for ex,ey in ego]
                vt=D(v)*D(t)/4
                # Opposing corners minimize/maximize projection on a fixed axis.
                frame.append((u,H*abs(u),H*abs(n),vt*u-max(ep),min(ep)-vt*u))
                for side,sgn in enumerate((1,-1)):
                    exact=[sgn*u,-H*abs(u),-H*abs(n),frame[-1][3+side]]
                    quant=rounded[t,side*4+j]
                    error=sum(b*abs(D(int(q))/SCALE-e) for b,q,e in zip(EDGES,quant,exact))
                    self.error=max(self.error,error)
            self.times.append(frame)
        # Coordinates < 64m, speeds < 16 m/s, T<=4, all multiplies/adds in 65-decimal
        # precision; the trig enclosure and coordinate scale give <1e-52m cumulative error.
        assert self.error+ATOL < D(PAD)/SCALE

    def margins(self, geom):
        g,l,w=map(D,geom)
        frames=[]
        for frame in self.times:
            frames.append(max(max(g*u+right,-g*u+left)-(l*lr+w*wr) for u,lr,wr,right,left in frame))
        return frames


def smt_obligation(state,w,a,label):
    s=z3.SolverFor("QF_LRA")
    for v,(lo,hi) in zip(state.var.values(),BOUNDS):
        s.add(v>=float(lo),v<=float(hi))
    s.add(*[state.get(ww,aa).expr(ll,PAD) for ww,aa,ll in state.obs])
    s.add(state.get(w,a).expr(-label,PAD))
    return "(set-logic QF_LIRA)\n"+s.to_smt2()


def cross_solver(obligation):
    solver=cvc5.Solver()
    solver.setOption("tlimit-per","7000")
    parser=cvc5.InputParser(solver)
    parser.setStringInput(cvc5.InputLanguage.SMT_LIB_2_6,obligation,"obligation")
    ans=""
    while not parser.done():
        command=parser.nextCommand()
        if command.isNull():
            break
        result=command.invoke(solver,parser.getSymbolManager())
        if command.getCommandName()=="check-sat":
            ans=result.strip()
    return ans


def audit(row):
    start=perf_counter()
    ident=row["id"]
    full=read(OUT/"full"/(ident+".json"))
    active=read(OUT/"active"/(ident+".json"))
    data,_,_=load(row["panel"])
    i=row["idx"]
    paths,speeds=data["paths"][i],data["speeds"][i]
    polys={}
    @lru_cache(maxsize=None)
    def margins(w,a,geom):
        if (w,a) not in polys:
            polys[w,a]=Corner(paths[a],float(speeds[w]))
        return polys[w,a].margins(geom)
    verified=Counter()
    margins_low=math.inf
    max_diff=0
    solver_rows=[]
    def check(cells,obs,stage):
        nonlocal margins_low,max_diff
        state=None
        for cell in cells:
            w,a=cell["w"],cell["a"]
            for label,ex in cell.get("witnesses",{}).items():
                theta=tuple(ex["geometry"])
                assert all(lo<=v<=hi for v,(lo,hi) in zip(theta,BOUNDS))
                pairs=[*obs,[w,a,int(label)]]
                for (ww,aa,sign), saved in zip(pairs,ex["margins_m"],strict=True):
                    projected=min(margins(ww,aa,theta))
                    assert projected*(-sign) > D(MIN_MARGIN) + ATOL
                    diff=abs(float(projected)-saved)
                    assert diff<1e-11
                    max_diff=max(max_diff,diff)
                    margins_low=min(margins_low,abs(float(projected)))
                verified[stage+"_witness"]+=1
            if cell["status"]=="symbolic_certificate":
                if state is None:
                    # Initializers only use public paths and specifically stipulated feedback.
                    state=State(paths,speeds,obs)
                obligation=smt_obligation(state,w,a,cell["pred"])
                key=f"{ident}-{stage}-{w}-{a}-"+str(len(solver_rows))
                filename=OUT/"smt"/(key+".smt2.gz")
                with gzip.open(filename,"wt") as f: f.write(obligation)
                status=cross_solver(obligation)
                if status!="unsat":
                    raise ValueError((key,status))
                solver_rows.append(dict(filename=filename.name,sha256=digest(filename),answer=status))
                verified[stage+"_smt"]+=1
    check(full["cells"],full["obs"],"initial")
    for key,cells in active["branches"].items():
        w,a,outcome=key.split("-",2)
        check(cells,[*full["obs"],[int(w),int(a),int(outcome)]],"conditional")
    record=dict(id=ident,verified=dict(verified),max_scaled_coefficient_error_bound_m=float(max(
                     (p.error+ATOL for p in polys.values()),default=D(0))),
                min_witness_margin_m=margins_low if np.isfinite(margins_low) else None,
                max_margin_difference_m=max_diff,obligations=solver_rows,seconds=perf_counter()-start)
    write(OUT/"audit"/(ident+".json"),record)
    return ident,verified,round(record["seconds"],2)


def select_example():
    options=[]
    for row in roster():
        if not row["pilot"]:
            continue
        case=read(OUT/"pilot"/(row["id"]+".json"))
        for cell in case["cells"]:
            if cell["status"]!="opposed_witnesses":
                continue
            min_margin=min(abs(m) for ex in cell["witnesses"].values() for m in ex["margins_m"])
            options.append((row,cell,min_margin))
    chosen=next((x for x in options if x[2]>=.1),max(options,key=lambda x:x[2]))
    row,cell,least=chosen
    data,_,actions=load(row["panel"])
    i=row["idx"]
    paths,speeds,probes=data["paths"][i],data["speeds"][i],data["probes"][i]
    w,a=cell["w"],cell["a"]
    example=dict(case_id=row["id"],panel=row["panel"],group=row["group"],input_hash=row["sha256"],
                 speeds_m_s=speeds.tolist(),world=w,action=actions[a],source_actions=actions[:2],
                 probe_contact=probes.tolist(),minus_one="pass",one="contact",selected_min_margin_m=least,
                 selection="first by frozen hash, world, action with both witnesses >=0.1m clearance of every decision threshold",
                 frame="actor lane longitudinal x, actor lateral center y=0, ego length 3m width 1.6m",
                 target_path_xyyaw=paths[a].tolist(),paired=[])
    for label,ex in cell["witnesses"].items():
        g,l,wi=theta=ex["geometry"]
        sign=int(label)
        for ww in range(2):
            for aa in range(2):
                margin=min(Corner(paths[aa],float(speeds[ww])).margins(theta))
                assert float(margin)*(-int(probes[ww,aa]))>=.1
        ms=Corner(paths[a],float(speeds[w])).margins(theta)
        assert float(min(ms))*(-sign)>=.1
        t=next((k for k,m in enumerate(ms) if m<=0),int(np.argmin(ms)))
        x,y,yaw=paths[a,t]
        c,s=math.cos(yaw),math.sin(yaw)
        cx=g+speeds[w]*t/4
        corners=[(-1,-1),(1,-1),(1,1),(-1,1)]
        example["paired"].append(dict(target=sign,g_L_W_m=theta,probe_margins_m=ex["margins_m"][:4],
             target_min_margin_m=float(min(ms)),frame_index=t,t_seconds=t/4,frame_margin_m=float(ms[t]),
             frame_choice="first contact" if sign==1 else "smallest clearance",
             ego_center_xyyaw=[x,y,yaw],actor_center_xyyaw=[cx,0,0],
             ego_corners_xy=[[x+i*1.5*c-j*.8*s,y+i*1.5*s+j*.8*c] for i,j in corners],
             actor_corners_xy=[[cx+i*l/2,j*wi/2] for i,j in corners]))
    write(OUT/"example.json",example)


if __name__=="__main__":
    rows=roster()
    for stage in ("full","active"):
        lock=read(OUT/(stage+"-lock.json"))
        for r in rows:
            assert lock["cases"][r["id"]]==digest(OUT/stage/(r["id"]+".json"))
    (OUT/"smt").mkdir(exist_ok=True)
    (OUT/"audit").mkdir(exist_ok=True)
    select_example()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for info in pool.map(audit,rows):
            print(info,flush=True)
    write(OUT/"audit-lock.json",dict(cvc5=cvc5.__version__,precision_digits=getcontext().prec,
          cases={r["id"]:digest(OUT/"audit"/(r["id"]+".json")) for r in rows}))
