"""Declared repetitions only; low priority, no artificial first-pass barrier."""
from pathlib import Path
import json
import subprocess
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
POOL='/mnt/workspace/compute-pool/bin/pool';GROUP='b16_s2_declared_repeats_v1'


def main():
    DSW=ROOT/'resources/S209_READY_REPEATS_DSW_V1.json'
    assert read(DSW)['status']=='PASS_S209_FIVE_REPEATED_ARCHITECTURES_DSW'
    prepared=read(ROOT/'resources/S209_READY_REPEAT_CONFIGS_V1.json');graphs=[]
    for row in prepared['models']:
        cp=Path(row['config']['path']);cfg=read(cp);name=cfg['name']
        assert cfg['seed'] in [20261026,20261028] and cfg['S209_predeclared']
        assert ref(cp)==row['config']
        codes=[cp,ROOT/'resources/EXECUTION_SCOPE_V2.json',B16/'resources/TRAIN_BUILD.json',
               B16/'code/score_ddp.py',ROOT/'code/accept_declared_workflow_v2.py',ROOT/'code/accept_matched_F_v2.py']
        def submit(tail,gpus,cpus,memory,priority,after,command):
            ident='b16_s209_'+name+'_'+tail+'_v1';receipt=ROOT/'resources/tasks'/(ident+'.json')
            if receipt.exists():return ident
            cmd=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),
                 '--mem-gb',str(memory),'--priority',str(priority),'--stall-seconds','1800']
            for parent in after:cmd+=['--after',parent]
            for code in codes:cmd+=['--code',str(code)]
            result=json.loads(subprocess.check_output(cmd+['--']+list(map(str,command)),text=True))
            save(receipt,result);return ident
        tasks=[]
        if row['kind']=='A_and_F':
            A=submit('A',16,96,384,250,[],['{python}','-u','-B',B16/'code/train_job.py','train','--config',cp])
            pred=submit('predict',16,96,384,255,[A],['{python}','-u','-B',B16/'code/train_job.py','predict','--config',cp])
            tasks+=[A,pred];parents=[pred];accept=ROOT/'code/accept_declared_workflow_v2.py';arguments=['--config',cp]
        else:
            assert row['kind']=='F_only' and cfg['auxiliary_not_used']
            parents=[];accept=ROOT/'code/accept_matched_F_v2.py';arguments=[cp]
        F=submit('F',16,96,384,250,parents,['{python}','-u','-B',B16/'code/score_launch_v2.py','--config',cp])
        final=submit('accept',0,8,128,240,[F],['{python}','-u','-B',accept,*arguments])
        tasks+=[F,final];graphs.append(dict(config=row['config'],label=row['label'],seed=row['seed'],tasks=tasks))
    save(ROOT/'resources/S209_READY_REPEATS_TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_TWELVE_DECLARED_READY_REPEATS',group=GROUP,models=graphs,
        scope=ref(ROOT/'resources/EXECUTION_SCOPE_V2.json'),DSW=ref(DSW),
        low_priority_not_scientific_gate=True,remaining_declared_repeats=prepared['remaining_declared_repeats'],
        first_construction_not_best_TEST=True,existing_27_results_retained=True))
    print('READY_REPEATS_PUBLIC_QUEUED',len(graphs),flush=True)


if __name__=='__main__':main()
