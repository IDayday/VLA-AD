"""Choose acquisition strategies using leave-one-road-out development query counts."""
from time import monotonic
import numpy as np
from acquisition_api import QuerySession
from hug_board import BOARD,select
from hug_choice import full_table,register as register_choice,run as replay_choice
from hug_runner import LOCK,OUT,POLICIES,data_for,input_for_teacher,method_code
from hug_truth import route_public
from study_common import TASK,digest,load,save


def register():
    dev=select("development")
    entries=[]
    counts={}
    totals={k:0 for k in POLICIES}
    duration={k:0. for k in POLICIES}
    for r in dev:
        path=OUT/"development"/(r["id"]+".json")
        orig=load(path)
        assert orig["all_tables_agree"] and orig["code"]==method_code()
        c,d,first,aliases,_=data_for(r)
        eligible=route_public(c,d["world_poses"][first])[1]
        matched=[full_table(v)[:,first] for v in dev if v["id"]!=r["id"]]
        m,_=input_for_teacher(d["local_xy_yaw"][first],d["displacement"],eligible,matched)
        y=full_table(r)[:,first]
        row={}
        for k in POLICIES:
            q=QuerySession(model=m,policy=k)
            tick=monotonic()
            while (ask:=q.next_query()) is not None:
                w,a=ask
                q.observe(w,a,int(y[w,a]))
            elapsed=monotonic()-tick
            if not np.array_equal(y,q.labels()):raise ValueError(f"Bad LOO label for {k}")
            totals[k]+=q.count_queries
            duration[k]+=elapsed
            row[k]=q.count_queries
        entries.append({"id":r["id"],"path":str(path),"sha256":digest(path)})
        counts[r["id"]]=row
        replay_choice(r,dev,"replay")
    # Deterministic tie-break: fixed-order, then GBS, EC2, one-step lookahead.
    # This avoids choosing on a single noisy development CPU timer.
    choices=lambda policies:min(policies,key=lambda k:totals[k])
    lock={"roster_sha256":digest(BOARD),"decision_contract_sha256":digest(TASK/"notes/decision-contract.md"),
          "code":method_code(),"register_code":digest(__file__),"dev":entries,
          "priors":"supported leave-one-road-out tables mixed at .9; all geometric hypotheses retained",
          "local":choices(("local_fixed","local_optimal")),"joint":choices(("fixed","gbs","ec2","lookahead")),
          "generic":choices(("gbs","ec2")),"development_loo_counts":counts,"development_loo_totals":totals}
    save(LOCK,lock,immutable=True)
    register_choice()
    print({k:lock[k] for k in ("local","joint","generic")},flush=True)


if __name__=="__main__":register()
