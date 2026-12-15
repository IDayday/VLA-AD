"""Correct only the reference lookup; retain frozen native scoring and full fidelity gates."""
from s215_common_v1 import *
import fcntl,subprocess
if __name__=='__main__':
    name='S214_FIRST_RANDOM_NATIVE';spec=ROOT/'random_raw_cost_v1/specs'/f'{name}.json'
    runner=ROOT/'code/s214_raw_cost_v2.py';logs=ROOT/'random_raw_cost_v2';logs.mkdir(parents=True,exist_ok=True)
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with (logs/'S214_CORRECT_REFERENCE_DSW_V2.log').open('x') as handle:
            for action in ['prepare','worker']:
                subprocess.run([sys.executable,'-u','-B',str(runner),action,'--spec',str(spec),'--scope','DSW','--card','0'],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=handle,stderr=subprocess.STDOUT,check=True)
    prefix='b16_s214_first_random_native_raw';tasks=[];group='b16_s214_native_random_raw_v2'
    for action,scope,gpu,cpu,mem,deps in [('launch','REAL16',16,128,384,[]),
        ('launch','formal',16,128,384,[prefix+'_real16_v2']),('audit','audit',0,12,96,[prefix+'_formal_v2'])]:
        ident=prefix+'_'+scope.lower()+'_v2';cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',group,
            '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority','99','--stall-seconds','2400']
        for dep in deps:cmd+=['--after',dep]
        for code in ['deployment_amended_v1.py','deployment_nav2_runtime_v1.py','native_nav2_common_v1.py']:
            cmd+=['--code',str(B16/'code'/code)]
        receipt=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B',str(runner),action,'--spec',str(spec),'--scope',scope],text=True))
        save(ROOT/'resources/tasks'/f'{ident}.json',receipt);tasks.append(ident)
    save(ROOT/'random_raw_cost_v2'/name/'TASK_GRAPH_V2.json',dict(status='SUBMITTED_S214_OWN_REFERENCE_RAW_COST',
        tasks=tasks,old_v1_DSW_failure_preserved=True,protocol=ref(ROOT/'random_raw_cost_v2'/name/'PROTOCOL.json'),
        no_trajectory_or_choice_tolerance_relaxed=True,reference='same random bank own scientific TEST choices'))
    print('S214_CORRECT_OWN_REFERENCE_RAW_COST_SUBMITTED',flush=True)
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','watch','--group',group],check=True)
