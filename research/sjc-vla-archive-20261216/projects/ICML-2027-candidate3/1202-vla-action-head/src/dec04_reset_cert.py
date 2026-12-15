"""Quantify which action remains identifiable when an external scheduler may reset."""
from pathlib import Path
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


def reachable(mapping, base, reset_after):
    state=np.arange(64)
    for k, step in enumerate(mapping):
        state=np.unique(step[state])
        if k in reset_after:
            state=np.union1d(state,[base[k+1]])
    return state


def main():
    src=ROOT/"cache/world4scorer-public/full"
    evidence=ROOT/"evidence/resume-1204/native-audit/world4scorer-mechanism-verified.json"
    proof=read(evidence)
    for rel,value in proof["mechanism_sources"].items():
        if sha(ROOT/rel)!=value:
            raise ValueError("Changed public replay")
    with np.load(src/"requests.npz") as rp,np.load(src/"mechanism/audited-chains.npz") as z:
        ids={t:i for i,t in enumerate(rp["token"])}
        take=[ids[t] for t in z["token"]]
        base=rp["chosen"][take]
        maps=z["local_F"];certified=z["certified_transition"]
        sync=z["suffix_num_distinct_slots"][:,-1]==1
    scenarios={"known_continuity":(), "unreported_interior_resets":(0,1),"unreported_resets_including_now":(0,1,2)}
    stats={}
    for name,resets in scenarios.items():
        sizes=[];nonbase=[]
        for m,choices in zip(maps,base,strict=True):
            end=reachable(m,choices,resets)
            sizes.append(len(end));nonbase.append(len(end)==1 and end[0]!=choices[-1])
        n=np.asarray(sizes);different=np.asarray(nonbase)
        if name=="known_continuity":
            np.testing.assert_array_equal(n==1,sync)
        if 2 in resets and different.any():
            raise ValueError("The possible endpoint reset must admit the base command")
        stats[name]={}
        for title,mask in (("all_verified_edges",certified),("all_native_three_edge_windows",np.ones(len(n),dtype=bool))):
            stats[name][title]={"rows":int(mask.sum()),"singleton":int((n[mask]==1).sum()),
                                "nonbase_singleton":int(different[mask].sum()),"mean_possible_slots":float(n[mask].mean()),
                                "max_possible_slots":int(n[mask].max())}
    result={"status":"PASS","scope":"sensitivity over possible external reset schedules, holding each local transition fixed",
            "source":sha(evidence),"results":stats}
    atomic_json(ROOT/"evidence/resume-1204/reset-certification.json",result)
    print([(k,s["all_verified_edges"]) for k,s in stats.items()],flush=True)


if __name__=="__main__":
    main()
