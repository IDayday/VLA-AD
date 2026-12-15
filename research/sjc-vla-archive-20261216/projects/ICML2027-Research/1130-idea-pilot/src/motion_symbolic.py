"""Blind sparse-contact transport over a shared three-dimensional geometry."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import qmc

TASK = Path(__file__).resolve().parents[1]
OUT = TASK / "results/motion-symbolic"
SOURCE = TASK / "results/motion-label-transport"
sys.path.insert(0, str(OUT / "lib"))
import z3

SCALE = 10**10
PAD = 1000                       # 1e-7 m outward projection error
ROBUST = 10000                    # 1e-6 m for an interior model
MIN_MARGIN = 2e-9
BOUNDS = np.array([[0, 100], [1, 15], [.5, 4.5]])
T = np.arange(17) * .25


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
    os.replace(temp, path)


@lru_cache(maxsize=3)
def load(panel):
    root = SOURCE / panel
    lock = read(root / "blind-lock.json")
    for f, k in (("blind-features", "features_sha256"), ("blind-predictions", "predictions_sha256")):
        assert digest(root / (f + ".npz")) == lock[k]
    with np.load(root / "blind-features.npz") as f, np.load(root / "blind-predictions.npz") as p:
        assert np.array_equal(f["id"], p["id"])
        return (dict((k, f[k]) for k in ("id", "group", "dataset", "paths", "speeds", "probes")),
                p["prediction"], p["actions"].tolist())


def roster():
    rows = []
    for panel in ("blind54", "crossing"):
        data, _, _ = load(panel)
        for i, ident in enumerate(data["id"]):
            h = hashlib.sha256()
            for k in ("paths", "speeds", "probes"):
                h.update(np.ascontiguousarray(data[k][i], dtype="<f8").tobytes())
            rows.append(dict(panel=panel, idx=i, id=str(ident), dataset=str(data["dataset"][i]),
                             group=str(data["group"][i]), sha256=h.hexdigest()))
    rows.sort(key=lambda row: row["sha256"])
    counts = Counter()
    for row in rows:
        panel = row["panel"]
        group = (panel, row["dataset"] if panel == "blind54" else row["group"])
        row["pilot"] = counts[group] < (2 if panel == "blind54" else 1)
        row["mix26"] = counts[panel] < (20 if panel == "blind54" else 6)
        counts[group] += 1
        counts[panel] += 1
    assert sum(r["pilot"] for r in rows) == 13
    return rows


def projection_rows(path, v):
    """Return [g,L,W,1] coefficients of 8 signed distances per sample."""
    x, y, yaw = path.T
    if max(np.max(abs(x)), np.max(abs(y))) >= 64 or max(abs(v), np.max(abs(yaw))) >= 16:
        raise ValueError("The forward-error bound needs a larger absolute input envelope")
    c, s = np.cos(yaw), np.sin(yaw)
    one, zero = np.ones(17), np.zeros(17)
    ux = np.stack([one, zero, c, -s], axis=-1)
    uy = np.stack([zero, one, s, c], axis=-1)
    er = np.stack([1.5*abs(c)+.8*abs(s), 1.5*abs(s)+.8*abs(c), 1.5*one, .8*one], axis=-1)
    d = (v*T-x)[:, None]*ux - y[:, None]*uy
    return np.concatenate([np.stack([sign*ux, -.5*abs(ux), -.5*abs(uy), sign*d-er], axis=-1)
                           for sign in (1, -1)], axis=1)


class Poly:
    def __init__(self, path, speed, var):
        self.rows = projection_rows(path, speed)
        self.introws = np.rint(self.rows * SCALE).astype(np.int64)
        self.var = var
        self.cache = {}
        # Twice the support extremes permits exact integer pruning at half-metre bounds.
        q = self.introws
        lo, hi = (2*BOUNDS.T).astype(np.int64)
        self.lo = 2*q[..., 3] + np.minimum(q[..., :3]*lo, q[..., :3]*hi).sum(axis=-1)
        self.hi = 2*q[..., 3] + np.maximum(q[..., :3]*lo, q[..., :3]*hi).sum(axis=-1)

    def margins(self, theta):
        r = self.rows
        g, l, w = theta.T
        sep = r[..., 0, None]*g + r[..., 1, None]*l + r[..., 2, None]*w + r[..., 3, None]
        return sep.max(axis=1).min(axis=0)

    def hit(self, delta):
        if delta in self.cache:
            return self.cache[delta]
        clauses = []
        for t in range(17):
            if np.any(self.lo[t] > 2*delta):
                continue
            parts = []
            for g, l, w, c in self.introws[t, self.hi[t] > 2*delta]:
                terms = [f"(* {k} {name})" for k,name in zip((g,l,w), ("g","L","W")) if k]
                lhs = "0" if not terms else (terms[0] if len(terms)==1 else f"(+ {' '.join(terms)})")
                parts.append(f"(<= {lhs} {delta-c})")
            if not parts:
                self.cache[delta] = z3.BoolVal(True)
                return self.cache[delta]
            clauses.append(parts[0] if len(parts)==1 else f"(and {' '.join(parts)})")
        query = "false" if not clauses else f"(or {' '.join(clauses)})"
        self.cache[delta] = z3.parse_smt2_string(f"(assert {query})", decls=self.var)[0]
        return self.cache[delta]

    def expr(self, label, pad):
        return self.hit(pad) if label==1 else z3.Not(self.hit(-pad))


def corner_margins(path, v, theta):
    """Independently construct vertices, then project both polygons on all four normals."""
    g, l, w = theta
    x, y, yaw = path.T
    c, s = np.cos(yaw), np.sin(yaw)
    co = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    u = np.stack([c, s], axis=-1)
    n = np.stack([-s, c], axis=-1)
    ego = path[:, None, :2] + 1.5*co[:, :1]*u[:, None] + .8*co[:, 1:]*n[:, None]
    actor = np.stack([g+T*v, np.zeros(17)], axis=-1)[:,None] + co*[l/2,w/2]
    axes = np.stack([u,n,np.tile([1.,0.],(17,1)),np.tile([0.,1.],(17,1))],axis=1)
    a = ego @ np.swapaxes(axes,-1,-2)
    b = actor @ np.swapaxes(axes,-1,-2)
    return float(np.maximum(a.min(axis=1)-b.max(axis=1), b.min(axis=1)-a.max(axis=1)).max(axis=1).min())


def samples():
    sobol = qmc.Sobol(3, scramble=True, seed=20261201).random_base2(11)
    return np.vstack([qmc.scale(sobol, *BOUNDS.T), np.array(np.meshgrid(*BOUNDS)).reshape(3,-1).T])


class State:
    def __init__(self, paths, speeds, observations):
        self.paths, self.speeds, self.obs = paths, speeds, observations
        self.var = dict(zip(("g","L","W"), z3.Reals("g L W")))
        self.poly = {}
        self.solver = {}
        self.points = samples()
        ms = np.array([self.get(w,a).margins(self.points)*(-label) for w,a,label in observations])
        valid = np.min(ms, axis=0) > MIN_MARGIN
        self.points = self.points[valid]
        self.base_slack = np.min(ms, axis=0)[valid]
        self.cache = {}
        self.calls = Counter()
        self.witnesses = []

    def get(self,w,a):
        if (w,a) not in self.poly:
            self.poly[w,a] = Poly(self.paths[a], self.speeds[w], self.var)
        return self.poly[w,a]

    def witness(self,theta, w,a,label):
        if not np.all((theta >= BOUNDS[:,0]) & (theta <= BOUNDS[:,1])):
            return
        margins = []
        for ww,aa,ll in [*self.obs,(w,a,label)]:
            key = (tuple(theta),ww,aa)
            if key not in self.cache:
                self.cache[key] = corner_margins(self.paths[aa], self.speeds[ww], theta)
            margins.append(self.cache[key])
            if margins[-1]*(-ll) <= MIN_MARGIN:
                return
        return dict(geometry=theta.tolist(), margins_m=margins)

    def check(self,w,a,label,pad):
        if pad not in self.solver:
            solver=z3.SolverFor("QF_LRA")
            solver.set(timeout=3500)
            for p,(lo,hi) in zip(self.var.values(), BOUNDS):
                solver.add(p >= float(lo),p <= float(hi))
            solver.add(*[self.get(ww,aa).expr(ll,pad) for ww,aa,ll in self.obs])
            self.solver[pad] = solver
        solver = self.solver[pad]
        solver.push()
        solver.add(self.get(w,a).expr(label,pad))
        ans=solver.check()
        self.calls[str(ans)] += 1
        model = None
        if ans == z3.sat:
            model=solver.model()
            model=np.array([float(model.eval(p,model_completion=True).as_fraction()) for p in self.var.values()])
        reason=solver.reason_unknown() if ans == z3.unknown else str(ans)
        solver.pop()
        return reason, model

    def classify(self,w,a):
        candidates = {}
        conditions = {}
        margins = self.get(w,a).margins(self.points)
        for label in (-1, 1):
            if len(margins):
                strength = np.minimum(self.base_slack,-label*margins)
                best = int(np.argmax(strength))
                if strength[best] > MIN_MARGIN:
                    candidates[label] = self.witness(self.points[best],w,a,label)
            if candidates.get(label):
                conditions[label] = "sample_verified"
                continue
            # A tightened satisfiable model is a witness; only outward UNSAT is a certificate.
            for pad in (PAD, -ROBUST, -PAD):
                reason, theta=self.check(w,a,label,pad)
                if pad==PAD:
                    conditions[label] = reason
                    if reason=="unsat":
                        break
                if theta is not None:
                    evidence=self.witness(theta,w,a,label)
                    if evidence:
                        candidates[label] = evidence
                        break
        verified = [k for k,v in candidates.items() if v]
        if len(verified)==2:
            status, pred = "opposed_witnesses",0
        elif len(verified)==1 and conditions[-verified[0]]=="unsat":
            status, pred = "symbolic_certificate",verified[0]
        elif any(k not in ("sat","unsat","sample_verified") for k in conditions.values()):
            status,pred = "solver_unknown",0
        elif all(v=="unsat" for v in conditions.values()):
            status,pred = "empty_domain",0
        else:
            status,pred = "numerical_boundary",0
        for k in verified:
            self.witnesses.append(candidates[k]["geometry"])
        return dict(status=status,pred=pred,checks=conditions,
                    witnesses={k:v for k,v in candidates.items() if v})


def fine_grid(paths,speeds,probes):
    import motion_label_transport as base
    import motion_label_transport_extended as ext
    ext.use_wide_grid()
    base.GAP_EDGES=np.arange(0,100.125,.25)
    base.LENGTH_EDGES=np.arange(1,15.25,.5)
    base.WIDTH_EDGES=np.arange(.5,4.625,.25)
    base.GAPS=(base.GAP_EDGES[1:]+base.GAP_EDGES[:-1])/2
    base.HALF_GAP_STEP=.125
    states=base.geometry_states(paths,speeds)
    return base.certify(states,base.initial_mask(states,probes))


def run(item):
    row, end, stage = item
    name = row["id"]
    root = OUT / stage
    root.mkdir(exist_ok=True)
    dest = root / (name+".json")
    start=perf_counter()
    data, coarse, actions = load(row["panel"])
    i = row["idx"]
    paths,speeds,probes=data["paths"][i,:end],data["speeds"][i],data["probes"][i]
    observations=[(w,a,int(probes[w,a])) for w in range(2) for a in range(2)]
    state=State(paths,speeds,observations)
    cells=[]
    for w in range(2):
        for a in range(2,end):
            c=int(coarse[i,w,a])
            duplicate = next((q for q in range(2) if np.array_equal(paths[q],paths[a])),None)
            if c:
                out=dict(status="coarse",pred=c)
            elif duplicate is not None:
                out=dict(status="identical_probe",pred=int(probes[w,duplicate]))
            else:
                out=state.classify(w,a)
            cells.append(dict(w=w,a=a,name=actions[a],coarse=c,**out))
    solver_seconds=perf_counter()-start
    fine_start=perf_counter()
    fine=fine_grid(paths,speeds,probes)
    for cell in cells:
        cell["fine"]=int(fine[cell["w"],cell["a"]])
        if cell["fine"] and cell["status"]=="opposed_witnesses":
            raise ValueError("Fine grid contradicted opposed witnesses")
    result=dict(**row,cells=cells,obs=observations,solver_calls=dict(state.calls),solver_seconds=solver_seconds,
                fine_seconds=perf_counter()-fine_start, state_seconds=perf_counter()-start)
    if end>=7:
        result["one_query"]=design_query(state,cells)
    write(dest,result)
    return (name,round(result["state_seconds"],3), dict(Counter(c["status"] for c in cells)))


def design_query(state,cells):
    eligible=[(c["w"],c["a"]) for c in cells if c["a"]<7 and not c["pred"]]
    if not eligible:
        return {"geometry":None,"signature":None,"signatures":1}
    all_points=np.unique(np.vstack([state.points,np.asarray(state.witnesses).reshape(-1,3)]),axis=0)
    if not len(all_points):
        return {"geometry":None,"signature":None,"signatures":0}
    margins=np.array([state.get(w,a).margins(all_points) for w in range(2) for a in range(2,7)]).T
    # Strictly separated full signatures avoid unstable boundary assignments.
    bits=(margins[np.all(abs(margins)>MIN_MARGIN,axis=1)]<0).astype(np.int8)
    signatures=np.unique(bits,axis=0)
    out={"signatures":len(signatures),"geometry_points":len(bits)}
    for name,arr in (("geometry",bits),("signature",signatures)):
        gains=np.minimum(arr.sum(axis=0),len(arr)-arr.sum(axis=0))
        if len(arr):
            out[name]=max(eligible,key=lambda q:gains[q[0]*5+q[1]-2])
        else:
            out[name]=eligible[0]
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["pilot","full","full_vla","mix26"])
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    rows=roster()
    end=7 if args.stage in ("pilot","full_vla") else 28
    selected=[r for r in rows if r[args.stage]] if args.stage in ("pilot","mix26") else rows
    stage_folder=OUT/args.stage
    stage_folder.mkdir(exist_ok=True)
    write(OUT/"selection.json",rows)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for info in pool.map(run,[(r,end,args.stage) for r in selected]):
            print(info,flush=True)
    write(OUT/(args.stage+"-lock.json"),dict(protocol_sha256=digest(TASK/"notes/motion-symbolic.md"),
          code_sha256=digest(Path(__file__)),z3=z3.get_version_string(),scale=SCALE,outer_pad_m=PAD/SCALE,
          cases={r["id"]:digest(stage_folder/(r["id"]+".json")) for r in selected}))
if __name__=="__main__":
    main()
