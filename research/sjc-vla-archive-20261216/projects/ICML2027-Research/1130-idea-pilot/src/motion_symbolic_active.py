"""Precompute the two outcomes of each chosen query before seeing the oracle."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from motion_symbolic import OUT, State, digest, load, read, write, roster


def branches(row):
    orig=read(OUT/"full"/(row["id"]+".json"))
    data,_,_=load(row["panel"])
    i=row["idx"]
    paths,speeds=data["paths"][i,:7],data["speeds"][i]
    cells=[c for c in orig["cells"] if c["a"]<7]
    results={}
    start=perf_counter()
    for q in {tuple(v) for k,v in orig["one_query"].items() if k in ("geometry","signature") and v is not None}:
        for outcome in (-1,1):
            state=State(paths,speeds,[*orig["obs"],(*q,outcome)])
            conditional=[]
            for c in cells:
                w,a=c["w"],c["a"]
                if (w,a)==q:
                    result={"status":"queried","pred":outcome}
                elif c["pred"]:
                    result={"status":"prior_certificate","pred":c["pred"]}
                else:
                    result=state.classify(w,a)
                conditional.append(dict(w=w,a=a,**result))
            results[f"{q[0]}-{q[1]}-{outcome}"]=conditional
    out=dict(id=row["id"],panel=row["panel"],selection=orig["one_query"],branches=results,seconds=perf_counter()-start)
    write(OUT/"active"/(row["id"]+".json"),out)
    return row["id"],len(results),round(out["seconds"],2)


if __name__=="__main__":
    lock=read(OUT/"full-lock.json")
    (OUT/"active").mkdir(exist_ok=True)
    rows=roster()
    for row in rows:
        assert lock["cases"][row["id"]]==digest(OUT/"full"/(row["id"]+".json"))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for progress in pool.map(branches,rows):
            print(progress,flush=True)
    write(OUT/"active-lock.json",dict(full_lock_sha256=digest(OUT/"full-lock.json"),
          cases={r["id"]:digest(OUT/"active"/(r["id"]+".json")) for r in rows}))
