"""Materialize only source IDs and hashes of all previously quality-passing PDM children."""
import pandas as pd
from source_data import ROOT, load_candidates, write, digest, read

V=ROOT/"v2"
INPUT=V/"data/input.json"
BOUND=V/"records/input.json"
if __name__=="__main__":
    d=pd.read_pickle(ROOT/"work/qualified.pkl")
    rows=load_candidates()
    assert len(d)==len(rows)==237372 and d.child.is_unique
    assert [r[2] for r in rows]==list(d.child)
    items=[[rows[i],r.source_sha] for i,r in d.loc[d.quality_ok,["source_sha"]].iterrows()]
    old=ROOT/"data/simscale-pdm-65k.json"
    assert digest(old)=="e8a9ba69742ef86c6326f512c2b9222c09052cb6b9ba90894570c24b06478cc1"
    assert len(items)==147882 and {r[2] for r in read(old)}<={r[2] for r,h in items}
    write(INPUT,items)
    record=dict(rows=len(items),sha=digest(INPUT),old=digest(old),qualified=digest(ROOT/"work/qualified.pkl"))
    write(BOUND,record)
    print(record)
