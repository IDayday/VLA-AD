"""Dispatch the frozen seed comparison, native finalists and fixed-reference ablations."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from pipeline import write, create
from selected_actor import HOME, ORIGINAL, read, selection, removals

FACILITY=HOME.parents[1]/'compute-pool'
POOL=ORIGINAL/'runtime/edge-external/dlc-dec07-production'
ADMISSION=ORIGINAL/'records/dlc-rotation-dec07/admission'
BIN=FACILITY/'bin/pool'
JOBS=('dlcxixhcbhkobgqd','dlc11yqzgrwk2fdt','dlcjguzuzzb9f98u')
GROUP='c4-ranked-head-selection'
THRESHOLDS={'v1':94.,'v2':92.5,'navhard':42.,'hug':.42}


def pool(args):
    return subprocess.check_output([str(BIN),'--pool',str(POOL),*map(str,args)],text=True)


def submit(key,job,prog,*argv,gpu=16,cpus=128,memory=750,priority=-75,requires=(),code=()):
    ident='c4-heads-'+key
    spec=POOL/'tasks'/f'{ident}.json'
    if spec.is_file(): return ident
    prefix=['submit','--id',ident,'--group',GROUP,'--cwd',str(HOME),'--gpus',gpu,
            '--cpus',cpus,'--mem-gb',memory,'--priority',priority,'--label','project=icml-candidate4-dec07']
    for p in (f'/dev/shm/icml-candidate4-1202-dec07/{job}',ADMISSION/job/'admission-ready.json',*requires):
        prefix.extend(['--require-path',p])
    for p in set((prog,*code)):
        prefix.extend(['--code',HOME/'code'/p])
    reply=pool([*prefix,'--','{python}','-Bu',HOME/'code'/prog,*argv])
    (HOME/'records'/f'{ident}.json').write_text(reply)
    print(ident,job,flush=True)
    return ident


def native(stage):
    feeds=[]
    for i,split in enumerate(('TEST','NAVHARD')):
        path=HOME/'results'/stage/split/'input.json'
        feeds.append(submit(stage+'-forward-'+split.lower(),JOBS[i],'pipeline.py','produce',stage,split,
                           cpus=96,memory=560,priority=-90,requires=(path,HOME/'records/numeric-smoke.json'),
                           code=('device_actor.py','selected_actor.py')))
    for protocol,i,split in (('v1',0,'TEST'),('v2',2,'TEST'),('navhard',1,'NAVHARD')):
        path=HOME/'results'/stage/split/'input.json'
        feeds.append(submit(stage+'-'+protocol,JOBS[i],'pipeline.py','score',stage,protocol,gpu=0,cpus=32,
                          memory=100,priority=-80,requires=(path,),code=('selected_actor.py',)))
    return feeds


def verify_native(stage,configs):
    outputs={name:{} for name in configs}
    for protocol,split,size in (('v1','TEST',12146),('v2','TEST',12146),('navhard','NAVHARD',5912)):
        proof=HOME/'results'/stage/split/'official'/protocol/'complete.json'
        if not proof.is_file(): return None
        row=read(proof)
        if row['scenes']!=size or not row['full_split_covered'] or set(row['models'])!=set(configs):
            raise ValueError(f'The original full {protocol} score was not reached for every configuration')
        for name in configs: outputs[name][protocol]=row['models'][name]['value']
    return outputs


def order(rows):
    def key(tag):
        values=rows[tag]; gates=sum(value>=THRESHOLDS[k] for k,value in values.items())
        return -gates,-(values['v1']+values['v2'])/2,-values['navhard'],tag
    return sorted(rows,key=key)


def launch_hug(group,ids,configs):
    engineering=HOME/'results/hugsim/engineering/smoke/complete.json'
    if not engineering.is_file(): return None
    proof=read(engineering)
    if proof['scenes']!=4 or proof['lanes_per_card']!=4 or not proof['paired_first_conditions']:
        raise ValueError('Four real simulator processes per PPU did not pass')
    result=[]
    for i,name in enumerate(ids):
        arm=group+'-'+name
        path=HOME/'inputs'/f'{arm}.json'
        if not path.is_file(): write(path,{'role':'B',**configs[name]})
        result.append(submit(group+'-hug-'+name,JOBS[i%3],'hug_heads.py','launch',arm,'full',cpus=136,memory=1000,
                             priority=-70,requires=(path,engineering),code=('selected_actor.py',)))
    return result


def join_hug(group,ids,metrics):
    joined={}
    for name in ids:
        receipt=HOME/'results/hugsim'/f'{group}-{name}'/'full/complete.json'
        if not receipt.is_file(): return None
        row=read(receipt)
        if row['scenes']!=436 or row['controller']!='corrected_heading_v1' or not row['paired_first_conditions']:
            raise ValueError('The ground-truth closed-loop protocol changed')
        joined[name]={**metrics[name],'hug':row['scores']['hdscore']}
    return joined


def initialize():
    if not (HOME/'records/numeric-smoke.json').is_file(): raise ValueError('Numerical smoke proof required')
    for job in JOBS:
        if read(ADMISSION/job/'admission-ready.json')['status']!='ADMITTED_REAL_16':
            raise ValueError('Required actual 16-card receipt missing')
        pool(['fill','off','--node',job+'-master-0'])
    native('selection')
    pool(['control','RUNNING'])


def tick():
    recipes=selection()
    score=verify_native('selection',recipes)
    if score is None: return False
    finalists=order(score)[:3]
    write(HOME/'results/selection/open.json',{'scores':score,'ordered':order(score),'HUG_finalists':finalists})
    if launch_hug('selection',finalists,recipes) is None: return False
    complete=join_hug('selection',finalists,score)
    if complete is None: return False
    chosen=order(complete)[0]
    final=dict(name=chosen,configuration=recipes[chosen],scores=complete[chosen],finalists=complete,weights='original ranked pair')
    path=HOME/'results/selected.json'
    if not path.is_file():
        write(path,final)
    elif read(path)!=final: raise ValueError('Closed-loop seed choice changed mid-ablation')
    if not (HOME/'results/ablation/TEST/input.json').is_file() or not (HOME/'results/ablation/NAVHARD/input.json').is_file():
        create('ablation')
    native('ablation')
    smaller=removals(final['configuration'])
    launch_hug('ablation',smaller,smaller)
    scores=verify_native('ablation',smaller)
    if scores is None: return False
    compared=join_hug('ablation',smaller,scores)
    if compared is None: return False
    write(HOME/'results/complete.json',{'status':'NATIVE_COMPLETE','selected':final,
          'ablation':{name:{'configuration':smaller[name],'scores':row,'changes':{k:v-final['scores'][k] for k,v in row.items()}}
                      for name,row in compared.items()}})
    return True


def watch():
    sys.path.insert(0,str(FACILITY))
    from poollib.common import Pool
    from poollib.monitor import snapshot
    with (HOME/'records/coordinate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                ready=tick()
                view=snapshot(Pool(POOL),GROUP,600)
                write(HOME/'records/status.json',{'utc':datetime.now(timezone.utc).isoformat(),
                                                 'tasks':view['tasks'],'science_complete':ready})
                if ready:
                    from render_results import publish
                    report=publish()
                    master=json.loads(pool(['fill','on']))
                    receipt={job:json.loads(pool(['fill','on','--node',job+'-master-0'])) for job in JOBS}
                    if not master['idle_fill']['enabled'] or not all(row['idle_fill']['enabled'] for row in receipt.values()):
                        raise ValueError('Idle fill is disabled in the effective scoped policy')
                    write(HOME/'records/fill-restored.json',{'pool':master,'nodes':receipt,'report':str(report),
                          'utc':datetime.now(timezone.utc).isoformat()})
                    print(report,flush=True)
                    break
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                print(type(error).__name__,str(error)[:400],flush=True)
            sleep(45)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('initialize','tick','watch'))
    {'initialize':initialize,'tick':tick,'watch':watch}[parser.parse_args().action]()
