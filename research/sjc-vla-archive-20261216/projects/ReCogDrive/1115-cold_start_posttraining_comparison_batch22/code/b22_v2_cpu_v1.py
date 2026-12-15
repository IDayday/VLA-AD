"""Official v2 simulation and EC; accepts ALL policy records from this task.

No historical IL/RL prediction, raw score, or baseline-policy file is imported.
The only persistent evaluator input is the common, declared static metric cache.
"""
from b22_common_v1 import *
import functools,lzma,pickle

def initialize():
    setup('v2_CPU/'+str(os.getpid()),'v2')
    import navsim
    from b13_common import V2
    assert Path(navsim.__file__).resolve().is_relative_to(V2)
    from nv2_common import scoring,sampling
    global SIM,SCORER,TRAFFIC,SAMPLING
    SIM,SCORER,TRAFFIC=scoring();SAMPLING=sampling()

@functools.lru_cache(maxsize=16)
def static_cache(path):
    with lzma.open(path,'rb') as f:return pickle.load(f)

def simulate(row,trajectory):
    import numpy as np
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    cache=static_cache(row['cache'])
    value,states=pdm_score(cache,Trajectory(np.asarray(trajectory,dtype=np.float32)),SAMPLING,SIM,SCORER,TRAFFIC)
    assert np.isfinite(states).all()
    rec=value.iloc[0].to_dict()
    rec.update(token=row['token'],log_name=cache.log_name,frame_type=cache.scene_type,
               start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states)
    return rec

def ec(now,past):
    import numpy as np
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    gap=now['start_time']-past['start_time'];assert 0<gap<.55,gap
    overlap=round(gap/.1)
    a=now['ego_simulated_states'][:-overlap][None];b=past['ego_simulated_states'][overlap:][None]
    return float(ego_is_two_frame_extended_comfort(a,b,np.arange(a.shape[1])*.1)[0])

def final(record,extended):
    import pandas as pd
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    d=dict(record,two_frame_extended_comfort=extended);d.pop('ego_simulated_states',None)
    return float(compute_final_scores(pd.DataFrame([d])).iloc[0]['score']*100)

def aggregate(records,neighbors,indices):
    import numpy as np
    values=[]
    for i in indices:
        before=neighbors[i]['previous']
        assert before is None or before in records
        values.append(final(records[i],ec(records[i],records[before]) if before is not None else float('nan')))
    return np.asarray(values,np.float64)

_anchor_snapshot=None
_anchor_records={}
def reward_group(job):
    """Actual incoming+outgoing marginal for eight candidates in one frozen context."""
    import numpy as np
    global _anchor_snapshot,_anchor_records
    begin=time.monotonic();cpu=time.process_time()
    snapshot=job['snapshot']
    if snapshot!=_anchor_snapshot:_anchor_snapshot=snapshot;_anchor_records={}
    for spec in job['anchors']:
        key=(int(spec['row']['global_index']),spec['noise_key'])
        if key not in _anchor_records:_anchor_records[key]=simulate(spec['row'],spec['trajectory'])
    def anchor(i):return None if i is None else _anchor_records[(int(i),job['noise_key'])]
    row=job['row'];i=row['global_index'];base=anchor(i);past=anchor(job['previous']);after=anchor(job['following'])
    baseline=final(base,ec(base,past) if past is not None else float('nan'))
    outgoing_base=final(after,ec(after,base)) if after is not None else 0.
    rewards=[];diagnostics=[]
    for trajectory in job['trajectories']:
        r=simulate(row,trajectory)
        own=final(r,ec(r,past) if past is not None else float('nan'))
        outgoing=final(after,ec(after,r))-outgoing_base if after is not None else 0.
        rewards.append((own-baseline+outgoing)/100)
        diagnostics.append(dict(own=own,baseline_own=baseline,outgoing_change=outgoing))
    assert np.isfinite(rewards).all()
    return dict(rewards=rewards,components=diagnostics,snapshot=snapshot,scene=i,
                incoming_available=past is not None,outgoing_available=after is not None,
                CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-begin,
                common_context=True,no_historical_policy_inputs=True)

def simulate_job(job):
    begin=time.monotonic();cpu=time.process_time()
    return dict(index=job['row']['global_index'],records=[simulate(job['row'],p) for p in job['trajectories']],
                CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-begin)

def verify_local_replacement(job):
    """Independent official all-row aggregation against local marginal, same inputs."""
    import numpy as np,pandas as pd
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    records={v['row']['global_index']:simulate(v['row'],v['trajectory']) for v in job['anchors']}
    i=job['row']['global_index'];before=job['previous'];after=job['following']
    def whole(values):
        table=[]
        for k in [before,i,after]:
            if k is None:continue
            r=dict(values[k]);r.pop('ego_simulated_states',None)
            parent=before if k==i else i if k==after else None
            r['two_frame_extended_comfort']=ec(values[k],values[parent]) if parent is not None else float('nan')
            table.append(r)
        return float(compute_final_scores(pd.DataFrame(table))['score'].sum()*100)
    base=whole(records);marginals=[];errors=[]
    baseline=final(records[i],ec(records[i],records[before]) if before is not None else float('nan'))
    for trajectory in job['trajectories']:
        r=simulate(job['row'],trajectory);changed=dict(records);changed[i]=r
        local=final(r,ec(r,records[before]) if before is not None else float('nan'))-baseline
        if after is not None:local+=final(records[after],ec(records[after],r))-final(records[after],ec(records[after],records[i]))
        global_difference=whole(changed)-base
        errors.append(abs(local-global_difference));marginals.append(local)
    assert max(errors)<1e-7,errors
    return dict(status='PASS_CURRENT_POLICY_LOCAL_REPLACEMENT_OFFICIAL_ALL_ROW_REAGGREGATION',
                candidates=len(errors),max_score_error=max(errors),incoming=before is not None,outgoing=after is not None,
                same_snapshot=job['snapshot'],marginals=marginals,no_stale_policy_inputs=True)
