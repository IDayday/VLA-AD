"""Compare the single raw-call discrepancy with the sealed batch emitter and native comfort bits."""
import numpy as np

from dec04_interrupted_memory import DEST
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


def main():
    from recovering_driving_agent import RecoveringDrivingAgent
    from credit_inertia_agentinput_export import load_request,requests
    from credit_inertia_agentinput import model_inputs,tracker_state,OVERLAP_STEPS
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    proof=DEST/"api-dsw/PASS.json";d=read(proof)
    discrepancies={(v["token"],v["prior_action_at_call"]) for r in d["policy_traces"] for v in r["steps"]
                    if v["issued_id"]!=v["fixed_batch_id"]}
    rows={r["token"]:r for r in requests("TUNE-dev")}
    agent=RecoveringDrivingAgent(runtime=DEST/"api-dsw/precision-runtime");agent.initialize()
    result=[]
    for token,previous in sorted(discrepancies):
        request,_=load_request(rows[token]);now,_,state=model_inputs(request)
        _,ids,score=agent.emit(now);score=score.astype(float)
        old=agent.tracker.run(tracker_state(state[-2],prior=True),agent.tracker.vocabulary[[previous]])
        current=agent.tracker.run(tracker_state(state[-1]),agent.tracker.vocabulary[ids])
        bits=agent.tracker.comfort_matrix(old,current,OVERLAP_STEPS)[0]
        original=ROOT/"cache/agentinput-inertia-v1/TUNE-dev/current/menu.npz"
        graph=ROOT/"cache/agentinput-memory-edges-v1/TUNE-dev/table.npz"
        with np.load(original) as m,np.load(graph) as g:
            i=g["token"].tolist().index(token);j=m["token"].tolist().index(token)
            lookup=np.flatnonzero(g["edges"][:,1]==i)
            if len(lookup)!=1:raise ValueError("Discrepancy has no unique incoming edge")
            e=lookup.item();prior_slot=np.flatnonzero(g["ids"][g["edges"][e,0]]==previous)
            if len(prior_slot)!=1:raise ValueError("Previous raw issued action missing from frozen edge")
            old_bits=np.unpackbits(g["bits"][e].reshape(64,8)[prior_slot.item()]).astype(bool)
            old_ids=m["ids"][j];old_scores=m["base"][j].astype(float)
        common=sorted(set(ids.tolist())&set(old_ids.tolist()))
        a=np.array([np.flatnonzero(ids==x).item() for x in common])
        b=np.array([np.flatnonzero(old_ids==x).item() for x in common])
        winners={}
        for beta in (.01,.04):
            raw_pen=score+beta*np.log(.01+.99*bits);batch_pen=old_scores+beta*np.log(.01+.99*old_bits)
            raw=int(ids[raw_pen.argmax()]);bat=int(old_ids[batch_pen.argmax()])
            winners[str(beta)]={"raw":raw,"batch":bat,
                "raw_top_two_gap":float(np.sort(raw_pen)[-1]-np.sort(raw_pen)[-2]),
                "batch_top_two_gap":float(np.sort(batch_pen)[-1]-np.sort(batch_pen)[-2])}
        result.append({"token":token,"prior_emitted":previous,"common_candidate_ids":len(common),
            "raw_and_batch_menu_order_equal":bool(np.array_equal(ids,old_ids)),
            "changed_native_comparisons_among_common":int((bits[a]!=old_bits[b]).sum()),
            "max_visual_score_difference_on_common":float(np.abs(score[a]-old_scores[b]).max()),"winners":winners})
    atomic_json(DEST/"api-dsw/precision.json",{"status":"PASS","source":sha(proof),"diagnosed":result})
    print(result,flush=True)


if __name__=="__main__": main()
