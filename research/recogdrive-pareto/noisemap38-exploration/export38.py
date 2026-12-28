"""Fixed matched contrasts and 12+4 schedules. Public additive log counts only."""
import sys
import numpy as np
from freeze38 import ARMS, location
from calibrate38 import root,load
from cache38 import good,band,ROOTS,SPARE
from export37 import ordered_add,metrics,left_out,geometry

PAIRS=(("I","I2"),("H","H2"),("I","H2"),("H","I2"),("I","H"),
       ("I","X"),("I2","X"),("H2","X"),("H","HA"),("H","Reflect"),
       ("I","D"),("H","D"),("I","Dbig"),("H","Dbig"),("H","Tilt"),
       ("H","Target"),("I","Target"),("K4","K5"),("I2","OU70"),("D","Random"),
       ("D","Wrong"),("Target","RandTarget"),("Target","WrongTarget"),("H","X"),("Half","HalfRand"),("H","Half"),("I2","Half"))
# Paired 2-try baselines repeat on the identical denominator for every pair.
POLICIES=("fresh","I","H","K3","K4","K5","OU35","OU70","X","coreI","coreH","adaptive",
          "reverse","repeatX","split","worstH","uncoveredH","direct","target","tilt","comfortD","half","halfRandom",
          "duo_II","duo_HH","duo_IH","duo_HA","duo_HR","duo_HD","duo_HX")

def summaries(f,g,i,k,lookup):
    """All available named proposals for this parent. Measurement windows never move."""
    z = f["z"][k]
    before = f["scores"][i]
    reason = str(f["kind"][i])
    data = {}
    for a in ARMS:
        if (k,a) not in lookup:
            continue
        j = lookup[k,a]
        y = g["scores"][j]
        m = metrics(before,y,reason,g["request"][j])
        d = np.linalg.norm(g["boxes"][j,:,:2]-f["tracked"][i,:,:2],axis=1)
        u = {key:m[key] for key in ("attempt","delta","delta2","gain","loss","fixed","strict",
             "improved","worse","flat","down10","up10","up20","after90","pass_all",
             "nc_worse","dac_worse","ttc_worse","comfort_worse","direction_worse",
             "reason_clear","progress_delta","same_execution","child_match")}
        u.update(score=y[0],good=good(y),original_match=y[8]==z,max_move=d.max(),mean_move=d.mean(),
                 local_strict=m["strict"] and d.max()<=.50, radius=g["radius"][j],
                 strict_same=m["strict"] and m["same_execution"], gate_cost=(not m["no_regress"]))
        if reason=="comfort":
            sym = g["symptom"][i]
            s,t = g["severity"][i],g["child_severity"][j]
            u.update(clear_target=t[sym]<1.,target_delta=t[sym]-s[sym],
                     peak_change=t.max()-s.max(),new_axis=((s<1.)&(t>=1.)).any(),
                     severity_better=t[sym]<s[sym], output_bit_disagree=(y[5]<1.)!=(t>=1.).any())
            if a in ("D","Dsmall","Dbig","Random","Wrong"):
                change = g["pred_risk"][j]-g["base_risk"][i]
                u.update(proxy_n=1,proxy_change=change,proxy_down=change<0,
                         proxy_down_real_down=(change<0 and t[sym]<s[sym]))
        elif f["valid"][i]:
            meas = geometry(dict(time=f["time"],tracked=f["tracked"],normal=f["normal"],yaw=f["yaw"],
                          child=g["plan"],plan=f["plan"],after=g["boxes"]),i,j,k)
            u.update({key:meas[key] for key in ("plan_proj","track_proj","track_proj2","track_forward")})
            u.update(geo_n=1,err10=abs(meas["track_proj"]-.10),
                     near10=abs(meas["track_proj"]-.10)<=.05,early_max=meas["early_max"])
        data[a] = u
    keys = sorted(set().union(*(u.keys() for u in data.values())))
    arrays = {key:np.array([data.get(a,{}).get(key,0.) for a in ARMS],float) for key in keys}
    names=("both_n","left_only","right_only","both_strict","union","union_II","union_HH",
           "best_gain","best_II","best_HH","diff_strict_II","diff_strict_HH",
           "right_better","left_delta","right_delta","left_strict","right_strict",
           "union_local","local_II","local_HH","union_good","good_II","good_HH","pair_abs","pair_sq_half","strict_xor","span10")
    values = np.zeros((len(names),len(PAIRS)))
    def union(a,b,key):
        return bool(data[a][key] or data[b][key])
    def best(a,b):
        return max(data[a]["gain"],data[b]["gain"])
    for p,(a,b) in enumerate(PAIRS):
        if a not in data or b not in data:
            continue
        l,r = data[a],data[b]
        x,y = bool(l["strict"]),bool(r["strict"])
        uu,ii,hh = [int(union(u,v,"strict")) for u,v in ((a,b),("I","I2"),("H","H2"))]
        values[:,p]=(1,x and not y,y and not x,x and y,uu,ii,hh,best(a,b),best("I","I2"),best("H","H2"),
            uu-ii,uu-hh,r["delta"]>l["delta"]+1e-7,l["delta"],r["delta"],x,y,
            *[union(u,v,key) for key in ("local_strict","good") for u,v in ((a,b),("I","I2"),("H","H2"))],
            abs(l["delta"]-r["delta"]),.5*(l["delta"]-r["delta"])**2,x!=y,
            abs(l["delta"]-r["delta"])>=.10-1.e-7)
    return arrays, dict(zip(names,values))

def choose(mode,f,initial):
    """Allocation reads initial outcomes only. Direction failures are handled by H."""
    if mode=="fresh":
        return []
    kinds = {k:str(v) for k,v in zip(f["picks"],f.get("kind",[]))}
    ok = np.isin(ROOTS,f["picks"])
    if mode in ("coreI","coreH","adaptive","reverse","comfortD","half","halfRandom"):
        ok &= np.isin([[kinds.get(k,"") for k in row] for row in ROOTS],["NC","DAC","TTC","comfort"])
    if mode=="uncoveredH" and good(initial).any():
        return []
    # Same uniform priority within rank, including first parent for the two-try designs.
    rng=np.random.default_rng([380571,int(f["row"])])
    score = rng.random((2,3))
    if mode=="worstH":
        score = 1.-f["parent"][ROOTS,0]+score*1e-10
    order = np.argsort(-np.where(ok,score,-np.inf),axis=1)
    attempts=[]
    for rank,cols in enumerate(order):
        q = 0
        for col in cols[:2]:
            k = ROOTS[rank,col]
            if not ok[rank,col]:
                continue
            c = kinds[k]=="comfort"
            arm = {"coreI":"I","coreH":"H","adaptive":"H" if c else "I",
                   "reverse":"I" if c else "H","split":("I" if (rank+q)%2 else "H"),
                   "repeatX":"X" if ok[rank].sum()>=2 else "H",
                   "uncoveredH":"H","worstH":"H","direct":"D","target":"Target",
                   "tilt":"Tilt","comfortD":"D" if c else "I","half":"Half" if c else "I","halfRandom":"HalfRand" if c else "I"}.get(mode,mode)
            duo = dict(duo_II=("I","I2"),duo_HH=("H","H2"),duo_IH=("I","H2"),
                       duo_HA=("H","HA"),duo_HR=("H","Reflect"),duo_HD=("H","D"),duo_HX=("H2","X"))
            for tag in duo.get(mode,(arm,)):
                attempts.append((2*rank+q,k,tag))
                q += 1
            if q==2:
                break
    return attempts

def budget(sums,f,g,pilot,lookup):
    initial = np.vstack((pilot,f["parent"][[1,2,6,7]]))
    fresh = f["parent"][SPARE].reshape(4,9)
    had = good(initial).any()
    high = initial[:,0].max()
    prior = {int(k):i for i,k in enumerate(f["picks"])}
    items=[]
    for mode in POLICIES:
        tail = fresh.copy()
        actions = choose(mode,f,initial)
        diverse=set()
        solved=set()
        strict,loss,gap,active,miss = 0,0,0,0,0
        for pos,k,a in actions:
            if (k,a) not in lookup:
                a = "H2" if mode.startswith("duo_") else "H"
                miss += 1
            j = lookup[k,a]
            i = prior[k]
            y = g["scores"][j]
            m = metrics(f["scores"][i],y,str(f["kind"][i]),g["request"][j])
            diverse.add(k)
            if m["strict"]:
                solved.add(k)
            tail[pos] = y
            strict += int(m["strict"])
            gap += m["delta"]
            loss += int(m["down10"])
            active += 1
        s = np.vstack((initial,tail))
        passed = good(s)
        b16 = s[:,0].max()
        items.append(dict(n=1,active=active,refill=4-active,fallback=miss,parents=len(diverse),
                 strict=strict,distinct_strict=len(solved),net=gap,down10=loss,mean16=s[:,0].mean(),
                 best12=high,best16=b16,beat12=b16>high+1.e-7,increment=b16-high,eligible=passed.sum(),
                 newly90=(not had and passed.any()),has90=passed.any(),has97=(passed&(s[:,0]>=.97)).any(),
                 new_labels=len(set(s[passed,8])-set(initial[good(initial),8])),
                 executed=len(np.unique(s[passed,8])),new_unsafe=(tail[:,[1,2,4]]<1.).any(1).sum()))
    ordered_add(sums,"budget/"+("has90" if had else "no90"),
                {k:[m[k] for m in items] for k in items[0]})

def counts(sums,f,g,pilot):
    lookup = {}
    if len(f["picks"]):
        lookup = {(int(f["picks"][ix]),ARMS[arm]):j for j,(ix,arm)
                  in enumerate(zip(g["parent_index"],g["arm"]))}
        ordered_add(sums,"timing",dict(calls=1,sim=g["sim_seconds"],extra_rescore=g["extra_rescore"],
                                     attempts=len(lookup),**dict(zip(g["timers"],g["elapsed"]))))
    budget(sums,f,g,pilot,lookup)
    strata=left_out(f["parent"])
    for i,k in enumerate(f["picks"]):
        base = f["scores"][i,0]
        reason = str(f["kind"][i])
        labels = ["all",reason,band(base),str(strata[k])]
        if reason in ("NC","DAC","TTC"):
            labels += ["safety"]
        if reason=="comfort":
            labels += ["sym"+str(g["symptom"][i])]
        if g["valid"][i]:
            labels += ["valid_"+reason]
        values,pair = summaries(f,g,i,k,lookup)
        head = dict(n=1,base=base,live=g["valid"][i],gain=g["gain"][i])
        for label in labels:
            key = f"rank{1+k//5}/{label}/"
            ordered_add(sums,key+"parent",head)
            ordered_add(sums,key+"arms",values)
            ordered_add(sums,key+"pairs",pair)

def export(model,part,shard):
    from panel36 import task_rows,read,private_row
    from engine34 import put
    rr,logs = task_rows(read(),part,shard)
    groups = {}
    for row,log in zip(rr,logs):
        f = load(model,int(row))
        with np.load(private_row(model,int(row)),allow_pickle=False) as a:
            pilot = a["pilot_scores"]
        with np.load(location(model,int(row)),allow_pickle=False) as a:
            g = dict(a)
        counts(groups.setdefault(int(log),{}),f,g,pilot)
    pack = lambda s:{k:{j:v.tolist() for j,v in d.items()} for k,d in s.items()}
    put(root()/f"public/frozen/{model}.{part}.{shard}.json.gz",
        dict(schema="r38-frozen-v1",model=model,part=part,shard=shard,n=len(rr),
             arms=ARMS,pairs=PAIRS,policies=POLICIES,
             by_log=[dict(group=i,sums=pack(s)) for i,s in sorted(groups.items())]))

if __name__=="__main__":
    export(sys.argv[1],sys.argv[2],int(sys.argv[3]))
