"""Highest-priority CPU complement using saved actual G states, no GPU regeneration."""
from s215_common_v1 import *
import subprocess
EXTRA=ROOT/'S218_v2_component_alignment'
def main():
    kernel=ROOT/'code/s218_labels_v2.py';pipeline=ROOT/'code/s218_label_pipeline_v2.py'
    gate=read(EXTRA/'DSW_LABEL_ACCEPTANCE_V2.json')
    assert gate['status']=='PASS_S218_TLC_LK_FINAL_OFFICIAL_LABEL_AND_FORCED_STATE_EQUIVALENCE_DSW'
    assert gate['source']==ref(kernel)
    assert all(r['forced_official_state_path_exact'] and r['all165_TLC_and_LK_exact'] for r in gate['cases'])
    records=[]
    def submit(ident,args,needs):
        cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,
             '--group','b16_s218_v2_component_alignment_v1','--gpus','0','--cpus','12',
             '--mem-gb','64','--priority','-210','--stall-seconds','2400']
        for dep in needs:cmd+=['--after',dep]
        for p in [kernel,pipeline,ROOT/'code/s215_common_v1.py',EXTRA/'EXECUTION_SCOPE_V1.json']:
            cmd+=['--code',str(p)]
        r=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B',str(pipeline)]+args,text=True))
        save(ROOT/'resources/tasks'/f'{ident}.json',r);records.append(r);return ident
    shards=[submit(f'b16_s218_labels_p{i:02d}_v2',['worker','--shard',str(i),'--shards','8','--workers','8'],[]) for i in range(8)]
    merged=submit('b16_s218_labels_merge_v2',['merge','--shards','8'],shards)
    save(ROOT/'resources/S218_LABEL_TASK_GRAPH_V2.json',dict(status='SUBMITTED_HIGHEST_PRIORITY_S218_OFFICIAL_LABEL_COMPLETION',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),priority=-210,shards=shards,merge=merged,
        cpus_per_task=12,workers_per_shard=8,can_share_with_existing_160_CPU_GPU_tasks_on_175_CPU_nodes=True,
        no_G_regeneration=True,kernel=ref(kernel),pipeline=ref(pipeline),DSW=ref(EXTRA/'DSW_LABEL_ACCEPTANCE_V2.json')))
    print('S218_NINE_CPU_LABEL_TASKS_SUBMITTED',flush=True)
if __name__=='__main__':main()
