"""Lock query policies, then buy individual answers. A separate stage assesses all saved student labels."""

import argparse
from pathlib import Path
from time import perf_counter,process_time
import numpy as np

from motion_dynamic_cert_io import OUT,TASK,read,load,digest,write
from motion_dynamic_cert import read_state,cache_path
from motion_dynamic_cert_priority import POLICIES,Case,centre_hypotheses,make_representatives

V2=OUT/"v2"


def freeze():
    if (V2/"method-lock.json").exists():raise ValueError("v2 methods already sealed")
    selected=[V2/"design.md",OUT/"public-paths.npz",OUT/"blind-lock.json",
              *(TASK/"src"/p for p in ("motion_dynamic_cert_io.py","motion_dynamic_cert.py","motion_dynamic_cert_oracle.py",
                   "motion_dynamic_cert_priority.py","motion_dynamic_cert_v2_oracle.py","motion_dynamic_cert_v2.py"))]
    write(V2/"method-lock.json",{"sources_sha256":{str(p):digest(p) for p in selected},
        "policies":list(POLICIES),"targets":"5 VLA candidates × 2 worlds","query_cap":4,
        "primary":"mean of shared and independent cases per id; B_prior_C_gain minus C_gain total full recovery calls",
        "v2_feedback_generated_before_freeze":False})


def run():
    from motion_dynamic_cert_v2_oracle import PrivateOracle
    if (V2/"query-lock.json").is_file():raise ValueError("Query traces already sealed")
    data=load(OUT/"public-paths.npz");cache=read(OUT/"blind-lock.json")
    service=PrivateOracle();rows=[];t=perf_counter();cpu=process_time()
    for i,ident in enumerate(data["id"]):
        if digest(cache_path(ident))!=cache["state_hashes"][str(ident)]:raise ValueError("Different geometry cache")
        raw=read_state(ident)[:,:7]
        cc=centre_hypotheses(data["paths"][i,:7],data["speeds"][i])
        # Centres are members of the continuous cubes and must agree with every definite cube label.
        if np.any((raw<0)&cc) or np.any((raw>0)&~cc):raise ValueError("Point-proposal prior conflicts with broad certificate")
        case=Case(raw,cc,make_representatives(data["paths"][i,:7]))
        for r,regime in enumerate(("shared","independent")):
            probes=np.array([[service.answer(i,r,w,j) for j in range(2)] for w in range(2)],dtype=np.int8)
            for policy in POLICIES:
                visits=[]
                def buy(w,j):
                    if j<2 or len(visits)>=4 or (w,j) in visits:raise ValueError("Unpermitted or duplicate target query")
                    visits.append((w,j))
                    return service.answer(i,r,w,j)
                result=case.run(str(ident),probes,policy,buy)
                assert visits==[tuple(q[:2]) for q in result["snapshots"][4]["observed"]]
                rows.append({"id":ident,"group":data["group"][i],"regime":regime,"policy":policy,
                    "probes":probes.tolist(),**result})
        if (i+1)%9==0:print("v2 purchase",i+1,flush=True)
    target=V2/"query-traces.json";write(target,{"rows":rows})
    write(V2/"query-lock.json",{"method_lock_sha256":digest(V2/"method-lock.json"),"traces_sha256":digest(target),
           "wall_s":perf_counter()-t,"cpu_s":process_time()-cpu,"cases":len(data["id"]),"full_verification_matrix_released":False})


def evaluate():
    from motion_dynamic_cert_grade import interval
    traces=read(V2/"query-traces.json")["rows"];lock=read(V2/"query-lock.json")
    assert digest(V2/"query-traces.json")==lock["traces_sha256"]
    truth=load(V2/"private-verification.npz");data=load(OUT/"public-paths.npz")
    assert np.array_equal(truth["id"],data["id"])
    idx={cid:i for i,cid in enumerate(data["id"])}
    gr={"shared":0,"independent":1};n=len(idx)
    ci=interval(data["group"])
    metrics=("total_cost","extra_cert","visible","known_correct","priority_queries","dangerous_false_safe",
             "false_contact","fallback_steps","no_sensitive_steps")
    values={m:np.zeros((2,len(POLICIES),n,5),dtype=float) for m in metrics}
    verified_empty_fallback=0
    for row in traces:
        r,k,i=gr[row["regime"]],POLICIES.index(row["policy"]),idx[row["id"]]
        y=truth["truth"][i,r]
        assert np.array_equal(row["probes"],y[:,:2])
        rep=make_representatives(data["paths"][i,:7])
        for b,s in enumerate(row["snapshots"]):
            paid={(w,j):z for w,j,z in s["observed"]}
            assert all(y[w,j]==z for (w,j),z in paid.items())
            cert={(w,j):z for w,j,z in s["certificate"]}
            danger=sum(z==-1 and y[w,j]==1 for (w,j),z in cert.items())
            falsehit=sum(z==1 and y[w,j]==-1 for (w,j),z in cert.items())
            fallbacks={tuple(q):int(y[tuple(q)]) for q in s["unresolved_keys"]}
            final={**{(w,j):int(y[w,j]) for w in range(2) for j in range(2)},**paid,**cert,**fallbacks}
            incorrect=sum(final[w,int(rep[j])]!=y[w,j] for w in range(2) for j in range(2,7))
            if row["judge"]=="C" and incorrect:raise ValueError("Wide-certified output incorrect")
            verified_empty_fallback+=int(row["judge"]=="C" and b==4 and incorrect==0)
            v=(s["complete_cost"],s["additional_certificates"],s["total_visible_targets"],s["total_visible_targets"]-danger-falsehit,
               s["n_paid_targets"],danger,falsehit,s["tight_fallback_steps"],s["sparse_steps"])
            for name,x in zip(metrics,v):values[name][r,k,i,b]=x
    summary={}
    for key,rr in (("shared",[0]),("independent",[1]),("pooled",[0,1])):
        tab={}
        for k,policy in enumerate(POLICIES):
            tab[policy]={}
            for b in range(5):
                vals={name:ci(v[rr,k,:,b].mean(0)) for name,v in values.items()}
                baseline=POLICIES.index("C_gain")
                d=values["total_cost"][rr,k,:,b]-values["total_cost"][rr,baseline,:,b]
                known=values["known_correct"][rr,k,:,b]-values["known_correct"][rr,baseline,:,b]
                vals["cost_minus_C_gain"]=ci(d.mean(0))
                vals["reliable_labels_minus_C_gain"]=ci(known.mean(0))
                vals["same_cost_as_C_gain_case_regimes"]=int((d==0).sum())
                vals["fewer_cost_than_C_gain_case_regimes"]=int((d<0).sum())
                vals["more_cost_than_C_gain_case_regimes"]=int((d>0).sum())
                vals["false_safe_count"]=int(values["dangerous_false_safe"][rr,k,:,b].sum())
                vals["false_contact_count"]=int(values["false_contact"][rr,k,:,b].sum())
                vals["extra_certified_count"]=int(values["extra_cert"][rr,k,:,b].sum())
                tab[policy][str(b)]=vals
        summary[key]=tab
    write(V2/"summary.json",{"regions":summary,"n_cases":n,"n_groups":len(set(data["group"])),
          "all_five_wide_policy_terminal_ledgers_reverified":verified_empty_fallback,
          "cost_unit":"4 initial calls + actually purchased queries + true fallback for unresolved unique native targets",
          "optimistic_cost_warning":"optimistic wrong labels are not corrected by fallback; check false_safe_count and false_contact_count",
          "zero_evidence_limit":"CI conditional on this 54-case, 28-reconstruction panel with new simulated accelerations"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("freeze","purchase","evaluate"))
    stage=p.parse_args().stage
    if stage=="freeze":freeze()
    elif stage=="purchase":run()
    else:evaluate()
