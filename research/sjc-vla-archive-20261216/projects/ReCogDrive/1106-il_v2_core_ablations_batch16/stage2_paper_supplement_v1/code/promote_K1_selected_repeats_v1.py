"""Choose each K1 width's dose by full TUNE, then declared repetitions/costs."""
from pathlib import Path
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
POOL='/mnt/workspace/compute-pool/bin/pool'

def select():
    source=read(ROOT/'resources/S203_SIX_K1_WORKFLOW_INPUTS_V1.json');rows=[];selected=[]
    for model in source['models']:
        cfg=read(model['config']['path']);accepted=ROOT/'accepted'/(cfg['name']+'.json')
        result=read(accepted)
        assert result['status']=='PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
        row=dict(width=model['width'],dose=model['dose'],config=model['config'],
                 TUNE_ePDMS=result['population_metrics']['TUNE']['ePDMS'],accepted=ref(accepted))
        rows.append(row)
    for width in [256,512]:
        group=[row for row in rows if row['width']==width];assert len(group)==3
        selected.append(max(group,key=lambda row:(row['TUNE_ePDMS'],-row['dose'])))
    target=ROOT/'resources/S203_DOSE_SELECTION_V1.json'
    save(target,dict(status='FROZEN_STRONG_K1_DOSES_BY_COMPLETE_TUNE',rows=rows,selected=selected,
        no_TEST_based_dose_choice=True,strict_lambda1_single_seed_results_retained=True,
        repeats_apply_to_selected_dose_only=True))
    return selected

def prepare_repeats(selected):
    models=[]
    for row in selected:
        original=read(row['config']['path'])
        for seed in [20261026,20261028]:
            cfg=dict(original);cfg.update(seed=seed,name=original['name'].replace('S20261027',f'S{seed}'),
                S209_predeclared=True,S209_strong_K1_TUNE_dose=True,
                selected_by=ref(ROOT/'resources/S203_DOSE_SELECTION_V1.json'))
            cp=ROOT/'configs'/(cfg['name']+'.json');save(cp,cfg)
            models.append(dict(width=row['width'],dose=row['dose'],seed=seed,config=ref(cp)))
    save(ROOT/'resources/S209_STRONG_K1_REPEAT_CONFIGS_V1.json',dict(
        status='PREPARED_FOUR_DECLARED_TUNE_SELECTED_K1_REPEATS',models=models))
    return models

def smoke(models):
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment('S209_strong_K1_DSW')
    import torch
    from b13_v1_core import Data,make_model
    assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count()==1
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checked=[]
    for row in models:
        if row['seed']!=20261026:continue
        cfg=read(row['config']['path']);torch.manual_seed(cfg['seed']);data=Data(cfg)
        model=make_model(cfg).cuda().eval();frozen=model.frozen_hash()
        value={key:item.cuda() for key,item in data.batch([int(data.ids[0])]).items()}
        result=model(value);loss=16*(result['endpoints'][:,:,-1]-value['target']).square().mean();loss.backward()
        gradient=torch.nn.utils.clip_grad_norm_(model.bridge.parameters(),1.,error_if_nonfinite=True)
        assert float(gradient)>0 and model.frozen_hash()==frozen and torch.isfinite(loss)
        checked.append(dict(config=row['config'],gradient=float(gradient),loss=float(loss),calls=model.calls))
        del data,model,value,result,loss;torch.cuda.empty_cache()
    assert len(checked)==2
    save(ROOT/'resources/S209_STRONG_K1_REPEATS_DSW_V1.json',dict(
        status='PASS_TWO_STRONG_K1_REPEAT_ARCHITECTURES_DSW',rows=checked,
        seed28_uses_same_architecture_and_feedback=True))

def dispatch(models):
    graphs=[]
    for row in models:
        cp=Path(row['config']['path']);cfg=read(cp);tasks=[]
        def submit(tail,gpu,cpu,mem,priority,after,command):
            ident=f'b16_s209_{cfg["name"]}_{tail}_v1'
            cmd=[POOL,'submit','--id',ident,'--group','b16_s2_declared_repeats_v1',
                 '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority',str(priority),
                 '--stall-seconds','1800','--code',str(cp),'--code',str(B16/'code/score_ddp.py'),
                 '--code',str(ROOT/'code/accept_declared_workflow_v2.py')]
            for parent in after:cmd+=['--after',parent]
            task=json.loads(subprocess.check_output(cmd+['--']+list(map(str,command)),text=True))
            save(ROOT/'resources/tasks'/(ident+'.json'),task);return ident
        A=submit('A',16,64,384,250,[],['{python}','-u','-B',B16/'code/train_job.py','train','--config',cp])
        prediction=submit('predict',16,64,384,255,[A],['{python}','-u','-B',B16/'code/train_job.py','predict','--config',cp])
        F=submit('F',16,64,384,250,[prediction],['{python}','-u','-B',B16/'code/score_launch_v2.py','--config',cp])
        accepted=submit('accept',0,8,128,240,[F],['{python}','-u','-B',ROOT/'code/accept_declared_workflow_v2.py','--config',cp])
        graphs.append(dict(row,tasks=[A,prediction,F,accepted]))
    save(ROOT/'resources/S209_STRONG_K1_REPEAT_TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_FOUR_STRONG_K1_TUNE_SELECTED_REPEATS',models=graphs,
        source_selection=ref(ROOT/'resources/S203_DOSE_SELECTION_V1.json')))
    print('STRONG_K1_FOUR_DECLARED_REPEATS_QUEUED',flush=True)

def main():
    assert socket.gethostname().startswith('dsw-') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    sys.path.insert(0,str(B16/'frozen/train_v1'))
    source=ROOT/'resources/S203_SIX_K1_WORKFLOW_INPUTS_V1.json'
    while True:
        if source.exists():
            rows=read(source)['models']
            if all((ROOT/'accepted'/(read(row['config']['path'])['name']+'.json')).exists() for row in rows):break
        time.sleep(30)
    selected=select();models=prepare_repeats(selected)
    lock=ROOT/'runtime/DSW_SINGLE_GPU.lock'
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX);smoke(models);fcntl.flock(handle,fcntl.LOCK_UN)
    dispatch(models)
    print('STRONG_K1_DOSE_SELECTION_AND_REPETITION_PROMOTION_COMPLETE',flush=True)

if __name__=='__main__':main()
