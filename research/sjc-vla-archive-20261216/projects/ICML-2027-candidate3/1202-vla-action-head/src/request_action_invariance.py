"""A request-local sufficient test for any previously issued vocabulary command, including resets."""
import numpy as np
from credit_inertia_agentinput import OVERLAP_STEPS,tracker_state
from lazy_inertia import possible


def check(tracker, local, menu_ids, q, betas=(.005,.01,.04), block=64):
    """Use only the current head emission plus the incoming and current observed ego states."""
    scores=np.asarray(q,dtype=np.float64)
    ids=np.asarray(menu_ids,dtype=np.int64)
    winner=int(scores.argmax())
    if scores.shape!=(64,) or ids.shape!=(64,) or len(set(ids.tolist()))!=64:
        raise ValueError("Expected the unique ordered 64-command current menu")
    if len(tracker.vocabulary)!=8192:
        raise ValueError("The certificate requires the frozen complete 8,192-command vocabulary")
    records={}; active={}
    for b in betas:
        leader,order=possible(scores,b)
        if leader!=winner:
            raise ValueError("Winner and stable order differ")
        trivial=len(order)==1
        records[str(b)]={"certified":trivial,"margin":trivial,"old_commands_inspected":0,"witness":None}
        if not trivial:
            active[b]=np.sort(order)
    if not active:
        return records
    active_slots=np.unique(np.concatenate(list(active.values())))
    positions={b:np.searchsorted(active_slots,slots) for b,slots in active.items()}
    prior_state=tracker_state(local[-2],prior=True)
    current=tracker.run(tracker_state(local[-1]),tracker.vocabulary[ids[active_slots]])
    # Current-menu actions are convenient early witnesses. Every remaining bank
    # member is visited before issuing an affirmative exhaustive certificate.
    priority=ids[np.argsort(-scores,kind="stable")]
    pending=np.ones(len(tracker.vocabulary),dtype=bool);pending[priority]=False
    order=np.r_[priority,np.flatnonzero(pending)]
    if len(np.unique(order))!=len(tracker.vocabulary):
        raise ValueError("Incomplete previous-command domain")
    for start in range(0,len(order),block):
        idx=order[start:start+block]
        old=tracker.run(prior_state,tracker.vocabulary[idx])
        bits=tracker.comfort_matrix(old,current,OVERLAP_STEPS)
        for b in list(active):
            slots=active[b]
            values=scores[slots][None,:]+b*np.log(.01+.99*bits[:,positions[b]])
            actions=slots[np.argmax(values,axis=1)]
            different=np.flatnonzero(actions!=winner)
            rec=records[str(b)]
            rec["old_commands_inspected"]=int(start+len(idx))
            if len(different):
                j=int(different[0])
                rec["witness"]={"previous_id":int(idx[j]),"action":int(ids[actions[j]]),"base":int(ids[winner])}
                del active[b]
        if not active:break
    for b in active:
        rec=records[str(b)]
        if rec["old_commands_inspected"]!=len(tracker.vocabulary):
            raise RuntimeError("Incomplete universal check")
        rec["certified"]=True
    return records
