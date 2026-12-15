"""Hosted preparation and whole-node16 independent replicas, fixed first seed."""
from s215_common_v1 import *
import fcntl,subprocess

if __name__=='__main__':
    bank=read(read(ROOT/'resources/S213_LIBRARIES_V1.json')['libraries'][0]);assert bank['construction_seed']==2026110881
    cfg=B16/'configs/NEW/n24.json';name=read(cfg)['name'];runner=ROOT/'code/s213_s214_raw_cost_v1.py'
    rows=[dict(name='S213_FIRST_RANDOM_LATENT',config=ref(cfg),fixed_delta=True,
            ready=B16/'accepted'/(name+'.json'),official_nav2=False),
        dict(name='S214_FIRST_RANDOM_NATIVE',config=ref(cfg),fixed_delta=True,
            ready=ROOT/'S214_native_random/C2026110881/ACCEPTANCE.json',official_nav2=True)]
    submitted=set()
    while len(submitted)<2:
        for row in rows:
            name=row['name']
            if name in submitted or not row['ready'].exists():continue
            spec=ROOT/'random_raw_cost_v1/specs'/(name+'.json')
            if not spec.exists():save(spec,{k:v for k,v in row.items() if k!='ready'})
            logs=ROOT/'random_raw_cost_v1/logs';logs.mkdir(parents=True,exist_ok=True)
            with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                with (logs/(name+'_DSW.log')).open('x') as handle:
                    subprocess.run([sys.executable,'-u','-B',str(runner),'prepare','--spec',str(spec)],stdout=handle,stderr=subprocess.STDOUT,check=True)
                    subprocess.run([sys.executable,'-u','-B',str(runner),'worker','--spec',str(spec),'--scope','DSW','--card','0'],
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=handle,stderr=subprocess.STDOUT,check=True)
            tasks=[];prefix='b16_'+name.lower()+'_raw';group='b16_s213_s214_raw_cost_v1'
            for action,scope,gpu,cpu,mem,deps in [('launch','REAL16',16,128,384,[]),
                ('launch','formal',16,128,384,[prefix+'_real16_v1']),('audit','audit',0,12,96,[prefix+'_formal_v1'])]:
                ident=prefix+'_'+scope.lower()+'_v1'
                command=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',group,'--gpus',str(gpu),
                    '--cpus',str(cpu),'--mem-gb',str(mem),'--priority','99','--stall-seconds','2400']
                for dep in deps:command+=['--after',dep]
                for code in ['deployment_amended_v1.py','deployment_internal_runtime_v2.py','deployment_nav2_runtime_v1.py','native_nav2_common_v1.py']:
                    command+=['--code',str(B16/'code'/code)]
                command+=['--','{python}','-u','-B',str(runner),action,'--spec',str(spec),'--scope',scope]
                result=json.loads(subprocess.check_output(command,text=True));save(ROOT/'resources/tasks'/f'{ident}.json',result);tasks.append(ident)
            save(ROOT/'random_raw_cost_v1'/name/'TASK_GRAPH_V1.json',dict(status='SUBMITTED_FIRST_PREDECLARED_RANDOM_SEED_RAW_COST',
                tasks=tasks,spec=ref(spec),ready=ref(row['ready']),no_timing_best_seed_selection=True,raw_inputs=True))
            print('RANDOM_ROUTE_RAW_COST_SUBMITTED',name,flush=True);submitted.add(name)
        if len(submitted)<2:time.sleep(60)
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','watch','--group','b16_s213_s214_raw_cost_v1'],check=True)
