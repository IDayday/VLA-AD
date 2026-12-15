"""Wait for queue receipts, trigger predeclared holdouts, and stop on failures."""
import json,sys,time,subprocess
from pathlib import Path
from cohorts import TASK
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import read,write,retry
work=TASK/'work'
pool=TASK.parents[1]/'compute-pool/pools/main'
while True:
    jobs=sorted(work.glob('navadapt1126-*-receipt.json'))
    states={}
    for j in jobs:
        tid=j.name.removesuffix('-receipt.json')
        result=pool/'results'/(tid+'.json')
        if result.exists():
            status=read(result)['status']
            if status!='COMPLETE':
                raise RuntimeError(f'{tid} {status}')
        elif (pool/'invalid'/(tid+'.json')).exists():
            raise RuntimeError(f'{tid} invalid')
        elif (pool/'claims'/tid/'STARTED.json').exists():
            status='running'
        else:
            status='queued'
        states[tid]=status
    policy={}
    for m in ['1.5','edge-single']:
        dev=[work/'dev'/m,work/'interpolation/dev'/m]
        if m=='1.5': dev.append(work/'navigation/dev'/m)
        choice=work/('choice-'+m+'.json')
        if not all((d/'ACCEPTED.json').exists() for d in dev):continue
        if not choice.exists():
            subprocess.run([sys.executable,'-B',TASK/'code/choose_policy.py',m],check=True)
        d=read(choice)['selected']
        root=work if d['phase']=='standard' else work/d['phase']
        folder=root/'holdout'/m
        if (folder/'ACCEPTED.json').exists():
            a,b=[read(folder/(d['variant']+f'-v{i}.json')) for i in (1,2)]
            policy[m]=d['variant'] if min(a['ci'][0],b['ci'][0])>0 else 'baseline'
    write(work/'progress.json',dict(jobs=states,policy=policy))
    print(time.strftime('%FT%TZ',time.gmtime()),{s:list(states.values()).count(s) for s in set(states.values())},policy,flush=True)
    if len(policy)==2 and all((work/'frequency/dev'/m/'ACCEPTED.json').exists() for m in policy):
        write(work/'policy.json',policy)
        break
    time.sleep(60)
