"""Freeze NavHard endpoints and a complete mixed-interruption reference run."""
import numpy as np

from dec04_interrupted_memory import DEST,chains,inputs,verify_extremes
from navhard_recording_clusters import parents
from pack_labels import atomic_json
from residual_panel import ROOT,sha
from tracking_geometry import load_vocabulary


def main():
    out=DEST/"NAVHARD";out.mkdir(parents=True,exist_ok=True)
    tokens,ids,base,edges,trans,fallback,sources=inputs("NAVHARD")
    routes=chains(len(tokens),edges)
    if len(routes)!=2956 or any(len(path)!=1 for _,path in routes):
        raise ValueError("NavHard is not the registered collection of two-request chains")
    verify_extremes("NAVHARD",tokens,ids,base,edges,routes,trans,fallback)
    mapping=parents()[3]
    graph={(tokens[b],tokens[a]) for a,b in edges}
    official={pair for group,children in mapping.items() for pair in (group,*children)}
    if graph!=official:raise ValueError("Native scoring pair and controller pair differ")
    current=edges[:,1];previous=edges[:,0]
    loss=np.random.default_rng(20261204).random(len(edges))<.2
    r04=base.copy();r04[current]=fallback[.04][current]
    mixed=base.copy();mixed[current]=np.where(loss,fallback[.01][current],trans[.01][np.arange(len(edges)),base[previous]])
    data=(("reconstruct-common-004",r04),("reconstruct-mixed-001",mixed))
    word=load_vocabulary()
    specs=[]
    for name,chosen in data:
        path=out/(name+".npz")
        action=ids[np.arange(len(tokens)),chosen]
        with (out/".trajectory.npz").open("wb") as f:np.savez_compressed(f,token=tokens,action_id=action,poses=word[action])
        (out/".trajectory.npz").replace(path)
        specs.append({"name":name,"path":str(path),"interval":.1,"sha256":sha(path)})
    with (out/".mask.npz").open("wb") as f:np.savez_compressed(f,token=tokens,edges=edges,loss=loss)
    (out/".mask.npz").replace(out/"mask.npz")
    atomic_json(out/"policies.json",{"policies":specs})
    atomic_json(out/"predictions.json",{"status":"PASS","original_groups":len(mapping),"independent_pair_edges":len(edges),
        "requests":len(tokens),"lost_in_fixed_mixed_run":int(loss.sum()),"seed":20261204,
        "mask":sha(out/"mask.npz"),"manifest":sha(out/"policies.json"),"frozen_inputs":sources,
        "registration":sha(ROOT/"notes/interrupted-memory-navhard-dec04.md")})
    print(len(tokens),len(edges),int(loss.sum()),flush=True)


if __name__=="__main__":main()
