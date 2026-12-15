"""Same official reward, simulate each shared current-policy anchor once."""
from b22_v2_cpu_v1 import simulate,ec,final
import pickle,time

def prepare_anchor(job):
    start=time.process_time();record=simulate(job['row'],job['trajectory'])
    return dict(index=job['row']['global_index'],snapshot=job['snapshot'],record=pickle.dumps(record,protocol=5),
                CPU_seconds=time.process_time()-start)

def score_prepared(job):
    start=time.process_time();wall=time.monotonic()
    records={k:pickle.loads(v) for k,v in job['prepared'].items()}
    i=job['row']['global_index'];base=records[i]
    past=records.get(job['previous']);after=records.get(job['following'])
    baseline=final(base,ec(base,past) if past is not None else float('nan'))
    outgoing_base=final(after,ec(after,base)) if after is not None else 0.
    rewards=[];diagnostics=[]
    for trajectory in job['trajectories']:
        r=simulate(job['row'],trajectory)
        own=final(r,ec(r,past) if past is not None else float('nan'))
        outgoing=final(after,ec(after,r))-outgoing_base if after is not None else 0.
        rewards.append((own-baseline+outgoing)/100)
        diagnostics.append(dict(own=own,baseline_own=baseline,outgoing_change=outgoing))
    return dict(rewards=rewards,components=diagnostics,snapshot=job['snapshot'],scene=i,
        incoming_available=past is not None,outgoing_available=after is not None,
        CPU_seconds=time.process_time()-start,wall_seconds=time.monotonic()-wall,
        shared_anchor_records_used=True)
