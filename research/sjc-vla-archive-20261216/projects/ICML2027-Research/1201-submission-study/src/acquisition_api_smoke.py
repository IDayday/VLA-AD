"""API-only timing on old public motion inputs interpolated to six synthetic world settings."""
from pathlib import Path
from time import perf_counter
from collections import defaultdict
import json
import numpy as np

from acquisition_api import build_model,QuerySession
from acquisition_dev import OLD,TASK,geometry,foreground,load,save,sha
from acquisition_sandwich import center_foreground


def main():
    folder=OLD/"results/world-bit-transport"
    ref=load(folder/"binding.json")["sample"][0]
    p=folder/"inputs"/(ref["id"]+".npz")
    with np.load(p) as d:
        ix=ref["dedup"]["mixed26"]["canonical"][:8]
        paths=d["local_xy_yaw"][ix,1:]
        speeds=np.linspace(*d["speed"],6)
    geometry.TIMES=np.arange(1,17)*.25
    start=perf_counter()
    x=foreground(paths,speeds)
    fg,_=center_foreground(paths,speeds)
    geom_s=perf_counter()-start
    # Construct a controlled *test*, with one exact center point near the ego
    # and heterogeneous B, admitting both local passes and failures.
    center=6*(8*200)+3*200+26
    truth=(fg[:,:,center]==1)|np.array([False,False,True,False,False,True,False,False])
    start=perf_counter()
    m=build_model(x)
    build_s=perf_counter()-start
    measures={}
    for name in ("local_optimal","local_fixed","fixed","gbs","ec2","lookahead","exhaustive"):
        start=perf_counter()
        s=QuerySession(model=m,policy=name);times=[]
        while True:
            t=perf_counter();q=s.next_query();times.append(perf_counter()-t)
            if q is None:break
            assert s.next_query()==q
            s.observe(*q,truth[q])
        assert s.stop() and np.array_equal(s.labels(),truth)
        measures[name]={"calls":s.count_queries,"seconds_policy":perf_counter()-start,
                        "seconds_slowest_next":max(times),"events":s.events}
    # Refusal and independent B regression checks.
    r=QuerySession(model=m,policy="gbs")
    first=r.next_query();r.observe(*first,None)
    while (q:=r.next_query()) is not None:r.observe(*q,truth[q])
    assert r.labels()[first]==-1 and r.seen.all()
    groups=np.tile(np.arange(6),(8,1));iso=build_model(-np.ones((6,8,1)),background_groups=groups)
    s=QuerySession(model=iso,policy="local_optimal")
    while (q:=s.next_query()) is not None:s.observe(*q,True)
    assert s.count_queries==48
    result={"scope":"CPU dry-run on OLD eight public trajectories, six interpolated speeds and synthetic center-geometry/B labels; no new engine receipt",
            "public_source":str(p.relative_to(OLD)),"source_sha256":sha(p),"metadata":m.metadata,
            "geometry_seconds_including_reference":geom_s,"model_build_seconds":build_s,
            "validation":{"all_bits_agree":True,"refusal_fallback":True,"fully_independent_B_requires_48":True},
            "strategies":measures}
    save(TASK/"results/acquisition-api-smoke.json",result)
    print(m.metadata,build_s,{k:(v["calls"],round(v["seconds_policy"],4)) for k,v in measures.items()})
if __name__=="__main__":main()
