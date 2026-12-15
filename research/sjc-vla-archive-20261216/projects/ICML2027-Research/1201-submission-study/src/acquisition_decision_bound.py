"""Independent winner-class verification, exact winner certificates, and development-only replay."""
import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csr_matrix

from acquisition import Model
from acquisition_exact import class_prior,layers,minimal_cuts
from decision_policy import answer,choose,identify,local_model,possible,priority_from_progress,winner_mass_and_queries

ROOT=Path(__file__).resolve().parents[1]


def save(name,value):
    (ROOT/"results"/("acquisition-decision-bound-"+name+".json")).write_text(json.dumps(value,indent=2)+"\n")


def rival_cuts(model,y,priority,queried):
    """Generate one nearest competing table per feasible (geometry,challenger).
    
    To change the winner it suffices to beat the true winner. Every other
    action independently takes a word nearest to its target, subject to Q.
    """
    w,a=model.worlds,model.actions
    words=np.arange(1<<w)
    truth=y.T@(1<<np.arange(w));winner=answer(y,priority)
    delta=truth[:,None]^words
    used=np.asarray([(queried>>(j*w))&((1<<w)-1) for j in range(a)])
    allowed=(model.local>0)&((delta&used[:,None])==0)
    risk=np.array([int(v).bit_count() for v in words])
    dist=risk[delta]
    cuts={}
    for h in np.flatnonzero(allowed.any(axis=2).all(axis=1)):
        cost=np.where(allowed[h],dist,1000)
        nearest=cost.argmin(axis=1)
        for challenger in range(a):
            if challenger==winner:continue
            # Candidate order in tie is public and strictly total.
            gap=int(priority[challenger]>priority[winner])
            feasible=(allowed[h,challenger,:,None]&allowed[h,winner,None,:]
                      &(risk[:,None]+gap<=risk[None,:]))
            if not feasible.any():continue
            metric=cost[challenger,:,None]+cost[winner,None,:]
            other_word,winner_word=np.unravel_index(np.argmin(np.where(feasible,metric,10000)),metric.shape)
            alt=nearest.copy();alt[challenger]=other_word;alt[winner]=winner_word
            diff=sum(int(v)<<(j*w) for j,v in enumerate(alt^truth))
            if not diff or diff&queried:raise RuntimeError("invalid decision-changing rival")
            cuts.setdefault(diff,{"component":int(h),"challenger":challenger,"action_words":alt.tolist()})
    return cuts


def exact_cert(model,y,priority):
    y=np.asarray(y,int)
    words=y.T@(1<<np.arange(model.worlds))
    if not (model.local[:,np.arange(model.actions),words]>0).all(axis=1).any():
        raise ValueError("actual target outside modeled support")
    used=0; n=y.size;cuts=[];seen={};history=[]
    while True:
        rivals=rival_cuts(model,y,priority,used)
        if not rivals:
            return {"minimum":used.bit_count(),"coordinates":[[i%model.worlds,i//model.worlds] for i in range(n) if used&(1<<i)],
                    "lower_bound_iterations":history,"rivals":[{"difference":str(m),**seen[m]} for m in cuts]}
        seen.update(rivals);cuts=minimal_cuts([*cuts,*rivals])
        mat=csr_matrix([[int(bool(m&(1<<i))) for i in range(n)] for m in cuts])
        opt=milp(np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),
                 constraints=LinearConstraint(mat,1,np.inf),options={"mip_rel_gap":0.})
        if not opt.success or abs(round(opt.fun)-opt.mip_dual_bound)>1e-6:raise ValueError("uncertified lower bound")
        used=sum(1<<i for i,v in enumerate(opt.x) if v>.5)
        history.append(round(opt.fun))


def class_tree(prior,class_ids,y):
    n=int(np.log2(len(prior)));power,ternary,groups,leaf_patterns=layers(n)
    size=len(ternary);mass=np.zeros(size);classes=np.zeros(size,np.uint64)
    mass[groups[0]]=prior[leaf_patterns]
    classes[groups[0]]=np.where(prior[leaf_patterns]>0,1<<class_ids[leaf_patterns],0)
    expected=np.zeros(size);worst=np.zeros(size,int)
    best=np.full(size,-1,int)
    for node in groups[1:]:
        shift=power[np.argmax(ternary[node]==0,axis=1)]
        l,r=node+shift,node+2*shift
        mass[node]=mass[l]+mass[r];classes[node]=classes[l]|classes[r]
        unresolved=node[(classes[node] & (classes[node]-np.uint64(1)))!=0]
        expected[unresolved]=np.inf;worst[unresolved]=n+1
        for q,d in enumerate(power):
            p=unresolved[ternary[unresolved,q]==0]
            valid=(classes[p+d]!=0)&(classes[p+2*d]!=0)
            p=p[valid];l=p+d;r=p+2*d
            v=mass[p]+expected[l]+expected[r]
            use=v<expected[p]-1e-13*mass[p]
            expected[p[use]]=v[use];best[p[use]]=q
            worst[p]=np.minimum(worst[p],1+np.maximum(worst[l],worst[r]))
    code=0;events=[];flat=y.T.ravel()
    while (q:=best[code])>=0:
        events.append([int(q%y.shape[0]),int(q//y.shape[0]),int(flat[q])])
        code+=3**int(q)*(1+int(flat[q]))
    return {"optimal_prior_expected":float(expected[0]/mass[0]),"optimal_worst_case":int(worst[0]),
            "bayes_actual_events":events}


def class_ids(m,priority):
    n=m.worlds*m.actions
    ys=((np.arange(1<<n)[:,None]>>np.arange(n))&1).reshape(-1,m.actions,m.worlds)
    # Independently compute lexicographic winners by ordered row-wise minimization.
    ordered=np.argsort(priority)
    return ordered[np.argmin(ys.sum(axis=2)[:,ordered],axis=1)]

def lazy_risk(model,priority,y):
    from acquisition_lazy_decision import identify as lazy_identify
    result=lazy_identify(model,priority,lambda wi,ai:bool(y[wi,ai]))
    assert result["winner"]==answer(y,priority)
    return result["n_queries"]


def random_check():
    rng=np.random.default_rng(40927);maxerr=0.;prefixes=0;certs=0
    for trial in range(27):
        w,a=(2,3) if trial%2 else (3,2)
        f=rng.integers(-1,2,(w,a,5));groups=rng.integers(0,2,(a,w))
        priority=np.argsort(rng.permutation(a))
        for m in (Model(f,background_groups=groups),local_model(Model(f,background_groups=groups))):
            prior=class_prior(m);classid=class_ids(m,priority)
            supported=np.flatnonzero(prior>0)
            for true in rng.choice(supported,size=2):
                table=(((int(true)>>np.arange(w*a))&1).reshape(a,w).T)
                other=np.flatnonzero((prior>0)&(classid!=classid[true]))
                diff=other^int(true)
                brute=min(s.bit_count() for s in range(1<<(w*a)) if ((diff&s)!=0).all())
                assert exact_cert(m,table,priority)["minimum"]==brute
                certs+=1
                st=m.start();alive=prior>0
                for _ in range(4):
                    words=np.flatnonzero(alive);prob=prior[words]/prior[words].sum()
                    truth_mass=np.bincount(classid[words],weights=prob,minlength=a)
                    ref=np.zeros((a,w,a))
                    for ai in range(a):
                        for wi in range(w):
                            p=prob*((words>>(ai*w+wi))&1)
                            ref[ai,wi]=np.bincount(classid[words],weights=p,minlength=a)
                    mass,q1=winner_mass_and_queries(st,priority)
                    err=max(np.max(abs(mass-truth_mass)),np.max(abs(q1-ref)))
                    assert err<1e-10 and np.array_equal(possible(st,priority),np.flatnonzero(truth_mass>0))
                    maxerr=max(maxerr,float(err));prefixes+=1
                    if (truth_mass>0).sum()==1:break
                    def ec_score(wi,ai):
                        y1=ref[ai,wi];y0=truth_mass-y1
                        # Direct ordered inter-class pairs in each branch, no kernel.
                        remaining=0.
                        indicator=(words>>(ai*w+wi))&1
                        for bit in (0,1):
                            keep=indicator==bit
                            pw=prob[keep];ci=classid[words[keep]]
                            remaining+=pw.sum()*(np.outer(pw,pw)*(ci[:,None]!=ci[None,:])).sum()
                        return -remaining
                    def mi_score(wi,ai):
                        out=0.;obs=(words>>(ai*w+wi))&1
                        for b in (0,1):
                            ib=obs==b;pb=prob[ib].sum()
                            for c in range(a):
                                joint=prob[ib&(classid[words]==c)].sum()
                                if joint>0:out+=joint*np.log(joint/(pb*truth_mass[c]))
                        return out
                    opts=[(int(wi),int(ai)) for ai,wi in np.argwhere(st.unknown)]
                    for k,fn in (("class_edge",ec_score),("information",mi_score)):
                        chosen=choose(st,priority,k,possible(st,priority))
                        if max(fn(*q) for q in opts)-fn(*chosen)>1e-11:raise AssertionError("non-optimal one-step test")
                    wi,ai=opts[rng.integers(len(opts))]
                    b=table[wi,ai];st=st.observe(wi,ai,bool(b))[0];alive&=((np.arange(len(prior))>>(ai*w+wi))&1)==b
    return {"model_instances":54,"observed_prefixes":prefixes,"exact_certificates_brute_checked":certs,
            "max_abs_mass_or_joint_error":maxerr}


def gate_example(w,a):
    # Geometry is a finite layout bank of rectangular gates crossing disjoint lanes.
    # Every lane has a gate; one layout/traffic phase opens at most one lane.
    slots=[(i,j) for j in range(a-1) for i in range(w)]+[(0,a-1)]
    f=np.ones((w,a,len(slots)),int)
    for h,(wi,ai) in enumerate(slots):
        for world in range(w):
            closed=[j for j in range(a) if (world,j)!=(wi,ai)]
            for lane in range(a):
                # Car and gate half widths 0.5 m, parallel lanes 4 m apart.
                hit=any(abs(4*lane-4*gate)<=1. for gate in closed)
                f[world,lane,h]=1 if hit else -1
    m=Model(f);local=local_model(m)
    y=(f[:,:,-1]>0).astype(int);rank=np.arange(a)
    joint=exact_cert(m,y,rank);ind=exact_cert(local,y,rank)
    assert joint["minimum"]==1 and ind["minimum"]==1+w*(a-1)
    return {"worlds":w,"actions":a,"true_winner":answer(y,rank),"shared_minimum":joint["minimum"],
            "local_minimum":ind["minimum"],"shared_witness_queries":joint["coordinates"],"geometry_components":len(slots),
            "local_witness_queries":ind["coordinates"]}


def checks():
    tests=random_check();gates=[gate_example(2,3),gate_example(6,8)]
    worst=[]
    for w in (1,2,3,4,5):
        m=Model(np.zeros((w,2,1)));priority=np.array([0,1]);y=np.zeros((w,2),int)
        val=class_tree(class_prior(m),class_ids(m,priority),y)["optimal_worst_case"]
        assert val==2*w;worst.append([w,val])
    all_safe=np.zeros((6,8),int);rank=priority_from_progress([3.,4.,5.,6.,7.,8.,9.,10.])
    m=Model(-np.ones((6,8,1),int))
    decision=exact_cert(m,all_safe,rank)["minimum"]
    assert decision==1 and possible(m.start(),rank).size==8
    cube_checks=0
    for w,a in ((2,2),(2,3),(3,2)):
        cube=Model(np.zeros((w,a,1)));pr=np.arange(a)
        classes=class_ids(cube,pr)
        for word in range(1<<(w*a)):
            y=(((word>>np.arange(w*a))&1).reshape(a,w).T)
            c=answer(y,pr)
            predicted=w+(a-2)*int(y[:,c].sum())+int(pr[c])
            dist=min(int(word^v).bit_count() for v,win in enumerate(classes) if win!=c)
            margin=min(int(y[:,b].sum()-y[:,c].sum())+int(pr[c]<pr[b]) for b in range(a) if b!=c)
            assert exact_cert(cube,y,pr)["minimum"]==predicted and dist==margin
            cube_checks+=1
    actions=8;f=np.ones((1,actions,actions))
    for i in range(actions):f[0,i,i]=-1
    rare_y=(f[:,:,-1]>0).astype(int);pr=np.arange(actions)
    biased=Model(f,weights=[1.]*(actions-1)+[.001],p_background=.5)
    imbalance={k:identify(biased,pr,lambda wi,ai:bool(rare_y[wi,ai]),k)
               for k in ("gbs","class_edge","information")}
    assert imbalance["information"]["n_queries"]>=actions-1
    return {"independent_brute_check":tests,"constructed_certificate_separation":gates,"two_column_worst":worst,
            "cube_certificate_and_single_flip_margin_checks":cube_checks,
            "rare_winner":{"true_winner":actions-1,"target_certificate":exact_cert(biased,rare_y,pr)["minimum"],
                           "policies":imbalance},
            "public_progress_example":{"worlds":6,"actions":8,"actual_failures":0,"root_possible_actions":8,
                                      "zero_query_highest_progress_guess_is_optimal":True,"minimum_hard_winner_queries":decision,
                                      "minimum_full_table_queries":8}}


def dev(menu):
    from acquisition_dev import OLD,OUT,foreground,geometry,load
    source=OLD/"results"/("world-bit-confirm" if menu=="confirm_qwen5" else "world-bit-transport")
    rows=load(source/"binding.json")["sample"]
    results=[]
    for row in rows:
        prior_case=load(OUT/menu/(row["id"]+".json"))
        y=np.asarray(prior_case["truth_from_archived_native_receipt"])
        with np.load(OLD/prior_case["public_input_path"]) as d:
            ix=np.arange(y.shape[1]) if menu=="confirm_qwen5" else row["dedup"][menu]["canonical"]
            paths=d["local_xy_yaw"][ix];speeds=d["speed"]
        geometry.TIMES=np.arange(1,17)*.25
        m=Model(foreground(paths[:,1:],speeds),prior_case["eligible"])
        rank=priority_from_progress(paths[:,-1,0]);truth=answer(y,rank);top=int(rank.argmin())
        ds={"id":row["id"],"group":row["group"],"physical_cells":y.size,"winner":truth,
            "cube_minimum_certificate":int(y.shape[0]+(y.shape[1]-2)*y[:,truth].sum()+rank[truth]),
            "cube_minimum_flips_to_change_winner":min(int(y[:,b].sum()-y[:,truth].sum())+int(rank[truth]<rank[b]) for b in range(y.shape[1]) if b!=truth),
            "max_progress_action":top,"first_action_risk":int(y[:,0].sum()),"winner_risk":int(y[:,truth].sum()),
            "max_progress_action_risk":int(y[:,top].sum()),"tied_at_min_risk":int((y.sum(axis=0)==y[:,truth].sum()).sum())}
        for scope,domain in (("joint",m),("local",local_model(m))):
            result={"initial_eligible_winners":possible(domain.start(),rank).tolist(),"minimum_certificate":exact_cert(domain,y,rank)}
            for policy in ("ordered","gbs","information","class_edge"):
                label=identify(domain,rank,lambda wi,ai:bool(y[wi,ai]),policy)
                assert label["winner"]==truth;result[policy]=label["n_queries"]
            result["lazy_risk"]=lazy_risk(domain,rank,y)
            if y.size<=10:
                result["optimal_tree"]=class_tree(class_prior(domain),class_ids(domain,rank),y)
            ds[scope]=result
        results.append(ds)
    agg={"scenes":len(results),"zero_query_progress_guess_correct":sum(x["winner"]==x["max_progress_action"] for x in results),
         "zero_query_progress_risk_optimal":sum(x["winner_risk"]==x["max_progress_action_risk"] for x in results),
         "minimum_risk_ties":sum(x["tied_at_min_risk"]>1 for x in results),"unique_winner_on_risk_alone":sum(x["tied_at_min_risk"]==1 for x in results),
         "better_risk_than_native_first":sum(x["winner_risk"]<x["first_action_risk"] for x in results)}
    agg["cube_minimum_certificates"]=sum(x["cube_minimum_certificate"] for x in results)
    agg["one_unrestricted_flip_can_change_winner"]=sum(x["cube_minimum_flips_to_change_winner"]==1 for x in results)
    for scope in ("joint","local"):
        agg[scope]={k:sum(x[scope][k] for x in results) for k in ("ordered","gbs","information","class_edge","lazy_risk")}
        agg[scope]["minimum_certificate"]=sum(x[scope]["minimum_certificate"]["minimum"] for x in results)
        agg[scope]["zero_query_hard"]=sum(len(x[scope]["initial_eligible_winners"])==1 for x in results)
        if "optimal_tree" in results[0][scope]:
            agg[scope]["bayes_actual"]=sum(len(x[scope]["optimal_tree"]["bayes_actual_events"]) for x in results)
            agg[scope]["sum_optimal_minimax"]=sum(x[scope]["optimal_tree"]["optimal_worst_case"] for x in results)
    return {"scope":"previously opened native development receipts; no new board, weights or simulator calls",
            "menu":menu,"aggregate":agg,"cases":results}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("checks","qwen5","confirm_qwen5","mixed26"))
    mode=p.parse_args().mode
    data=checks() if mode=="checks" else dev(mode)
    save(mode,data);print(json.dumps(data.get("aggregate",data),indent=2))
