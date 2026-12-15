"""Describe observed low-speed decisions across already frozen, matched HUGSIM policies."""
import json
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

T=Path(__file__).resolve().parents[2]
H=T/"runtime/edge-hugsim"
D=T/"runtime/edge-evening"
ARMS={"expert":(H/"formal-v1","expert"),"DrivoR":(H/"formal-v1","main"),"BC":(H/"formal-v1","bc"),
      "original":(H/"proposals-v1/winner","winner"),"calibrated":(H/"proposals-v1/native-soft-mix","native-soft-mix")}
FEATURES=("backwards_first_m","negative_first_step","first_second_advance_m","endpoint_forward_m","stationary_command","speed","slow_regime","negative_ego_speed")

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())

def metrics(p,aux):
    # Forward displacement is the x projection in the present rear-axle frame over the stated horizon.
    first=p[:,0,0];end=p[:,-1,0];speed=aux[:,16];vel=speed<=2;stationary=np.max(np.linalg.norm(p[:,:,:2],axis=-1),axis=1)<1
    return np.stack([np.maximum(-first,0),first<-.02,p[:,1,0],end,stationary,speed,vel,speed<-.1],axis=1)

def episode(case):
    first_input=[];collected={}
    for arm,(base,key) in ARMS.items():
        root=base/"episodes"/key/case;rece=read(root/"accepted.json")
        if rece["scenario_id"]!=case or rece["official_receipt_sha256"]!=digest(root/"COMPLETE.json"):raise ValueError("Wrong original episode")
        p=root/"EDGE_TRACE.json";raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=rece["trace_sha256"]:raise ValueError("Changed live action trace")
        j=json.loads(raw);states=j["steps"];traj=np.asarray([x["native_plan"] for x in states]);aux=np.asarray([x["aux"] for x in states])
        if traj.shape!=(len(states),8,3) or aux.shape!=(len(states),24):raise ValueError("Changed live action or past state")
        first_input.append(rece["first"]);m=metrics(traj,aux);actual=read(root/"COMPLETE.json");masks={"all":np.ones(len(m),bool),"moving_slow":(aux[:,16]>=.5)&(aux[:,16]<2),"stopped":np.abs(aux[:,16])<.5}
        collected[arm]=dict(first=m[0].tolist(),mean=m.mean(0).tolist(),frames=len(m),reconstruction=actual["reconstruction"],hd=actual["raw_official_scores"]["hdscore"],
               conditional={k:dict(count=int(mask.sum()),sums=m[mask].sum(0).tolist()) for k,mask in masks.items()})
    if any(x!=first_input[0] for x in first_input[1:]):raise ValueError("The first physical observations differ")
    return case,collected

def main():
    accepted=H/"proposals-v1/all-native-paired.json";a=read(accepted)
    root=ARMS["calibrated"][0]/"episodes"/ARMS["calibrated"][1];roster=sorted(str(p.parent.relative_to(root)) for p in root.glob("*/*/accepted.json"))
    if len(roster)!=a["scenes"] or len(set(roster))!=436:raise ValueError("Require all matched strict episodes")
    with ThreadPoolExecutor(6) as workers:ledger=dict(workers.map(episode,roster))
    groups,g,count=np.unique([l["calibrated"]["reconstruction"] for l in ledger.values()],return_inverse=True,return_counts=True)
    if len(groups)!=81:raise ValueError("Incomplete reconstruction roster")
    sample=np.random.default_rng(271134).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    out={};stat={}
    for arm in ARMS:
        arrays={k:np.stack([l[arm][k] for l in ledger.values()]) for k in ("first","mean")}
        out[arm]={k:dict(zip(FEATURES,p.mean(0).tolist())) for k,p in arrays.items()}
        out[arm]["conditional_on_each_policys_own_states"]={}
        for k in ("moving_slow","stopped"):
            rows=[l[arm]["conditional"][k] for l in ledger.values()];n=sum(r["count"] for r in rows);sums=np.sum([r["sums"] for r in rows],axis=0)
            out[arm]["conditional_on_each_policys_own_states"][k]=dict(count=n,pooled=dict(zip(FEATURES,(sums/max(n,1)).tolist())))
        if arm=="calibrated":continue
        for k in ("first","mean"):
            diff=np.stack([np.asarray(l["calibrated"][k])-l[arm][k] for l in ledger.values()])
            bands=np.quantile((sample@np.stack([np.bincount(g,weights=y) for y in diff.T],axis=1))/(sample@count)[:,None],[.025,.975],axis=0)
            stat[arm+"-"+k]={key:dict(difference=float(m),ci95=ci.tolist()) for key,m,ci in zip(FEATURES,diff.mean(0),bands.T)}
    with np.load(D/"menu/fit/commands.npz") as z:ids=z["tokens"].astype(str);poses=z["poses"]
    raw=T/"runtime/corpus-raw/TRAIN";mapping={v:i for i,v in enumerate(np.load(raw/"token.npy").astype(str))};u=np.load(raw/"aux.npy",mmap_mode="r")[[mapping[t] for t in ids]]
    names=read(D/"menu/fit/complete.json")["arms"];source={}
    for label in ("main","drivor","bc","six-components","drivor-mean"):
        source[label]=dict(zip(FEATURES,metrics(poses[:,names.index(label)],u).mean(0).tolist()))
    data=dict(episodes=len(roster),reconstructions=len(groups),scope="descriptive audit after policies frozen; later states depend on driving, first states paired",
              source_train_scenes=len(ids),source_train=source,strict_confirm=out,calibrated_minus=stat,accepted=digest(accepted))
    (D/"closed-loop-motion.json").write_text(json.dumps(data,indent=2)+"\n")
    print({k:[round(s["first"][n],3) for n in ("first_second_advance_m","endpoint_forward_m","stationary_command")] for k,s in out.items()})
if __name__=="__main__":main()
