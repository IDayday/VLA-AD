"""Fresh deployment IDs after the selected-only affine-cache DSW correction."""
from pathlib import Path
import json
import subprocess
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
POOL='/mnt/workspace/compute-pool/bin/pool';NAME='S211_A_SELECTED_v2';GROUP='b16_s2_raw_cost_v1'

def main():
    gate=ROOT/f'deployment/{NAME}/card00/DSW/{NAME}/COMPLETE.json'
    assert read(gate)['status']=='PASS_B16_STAGE2_RAW_FUNCTIONAL_GATE'
    worker=ROOT/'code/stage2_raw_cost_v3.py'
    codes=[worker,ROOT/'code/preview_action_runtime_v2.py',ROOT/'code/actual_candidate_runtime_v1.py',
           ROOT/'code/actual_runtime_DSW_v1.py',ROOT/'code/s201_actual_matching_v1.py',
           B16/'code/native_reference_runtime.py',
           B16.parent/'1106-il_v2_k32_cross_benchmark_evaluation/code/runtime_perf.py',
           B16.parent/'1106-il_v2_k32_cross_benchmark_evaluation/code/affine_kv.py']
    codes+=list((B16/'frozen/train_v1').glob('*.py'))
    def submit(tail,gpus,cpus,mem,priority,after,action,scope):
        ident=f'b16_s2_raw_{NAME}_{tail}_v2'
        cmd=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),
             '--mem-gb',str(mem),'--priority',str(priority),'--stall-seconds','1800',
             '--require-status',str(gate)+'=PASS_B16_STAGE2_RAW_FUNCTIONAL_GATE']
        for parent in after:cmd+=['--after',parent]
        for code in codes:cmd+=['--code',str(code)]
        task=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B',str(worker),action,
            '--name',NAME,'--scope',scope],text=True))
        save(ROOT/'resources/tasks'/(ident+'.json'),task);return ident
    real=submit('real16',16,128,384,149,[],'launch','REAL16')
    formal=submit('formal',16,128,384,154,[real],'launch','formal')
    accept=submit('accept',0,32,96,136,[formal],'audit','formal')
    save(ROOT/'resources/RAW_S211_A_SELECTED_TASK_GRAPH_V2.json',dict(
        status='SUBMITTED_S211_REPAIRED_RAW_CACHE_SCOPE',name=NAME,group=GROUP,tasks=[real,formal,accept],
        DSW=ref(gate),protocol=ref(ROOT/f'deployment/{NAME}/PROTOCOL.json'),
        prior_failure_preserved=ref(ROOT/'resources/S211_RAW_CACHE_SCOPE_FIX_V1.json'),
        no_scientific_model_or_policy_change=True))
    print('S211_RAW_CACHE_SCOPE_FIX_DSW_AND_REAL16_FULL_PROMOTED',flush=True)

if __name__=='__main__':main()
