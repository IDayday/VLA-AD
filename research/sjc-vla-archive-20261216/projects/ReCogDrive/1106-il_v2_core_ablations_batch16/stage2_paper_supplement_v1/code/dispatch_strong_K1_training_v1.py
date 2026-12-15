"""Each width/dose is Base + one repair, fresh A and F; never joint K6 routing."""
from pathlib import Path
import json
import subprocess
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
POOL='/mnt/workspace/compute-pool/bin/pool';GROUP='b16_s203_full_K1_feedback_v1'


def main():
    source=read(ROOT/'resources/S203_SIX_K1_WORKFLOW_INPUTS_V1.json');graphs=[]
    for model in source['models']:
        cp=Path(model['config']['path']);cfg=read(cp)
        assert cfg['strong_global_K1'] and cfg['K']==1 and cfg['delta_multiplier']==1.
        assert cfg['lambda_fixed']==model['dose'] and cfg['seed']==20261027
        assert read(model['source_accept']['path'])['status']=='PASS_B16_FULL_FEEDBACK_AND_TEACHER'
        codes=[cp,B16/'resources/TRAIN_BUILD.json',B16/'code/score_ddp.py',
               ROOT/'code/accept_declared_workflow_v2.py',ROOT/'resources/EXECUTION_SCOPE_V2.json']
        def submit(tail,gpus,cpus,memory,priority,after,command):
            ident='b16_s203_'+cfg['name']+'_'+tail+'_v1';receipt=ROOT/'resources/tasks'/(ident+'.json')
            if receipt.exists():return ident
            cmd=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),
                 '--mem-gb',str(memory),'--priority',str(priority),'--stall-seconds','1800']
            for parent in after:cmd+=['--after',parent]
            for code in codes:cmd+=['--code',str(code)]
            task=json.loads(subprocess.check_output(cmd+['--']+list(map(str,command)),text=True));save(receipt,task);return ident
        A=submit('A',16,64,384,140,[],['{python}','-u','-B',B16/'code/train_job.py','train','--config',cp])
        prediction=submit('predict',16,64,384,145,[A],['{python}','-u','-B',B16/'code/train_job.py','predict','--config',cp])
        F=submit('F',16,64,384,140,[prediction],['{python}','-u','-B',B16/'code/score_launch_v2.py','--config',cp])
        accepted=submit('accept',0,8,128,128,[F],['{python}','-u','-B',ROOT/'code/accept_declared_workflow_v2.py','--config',cp])
        graphs.append(dict(width=model['width'],dose=model['dose'],config=model['config'],tasks=[A,prediction,F,accepted]))
    save(ROOT/'resources/S203_SIX_K1_TRAIN_TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_SIX_INDEPENDENT_STRONG_K1_FULL_WORKFLOWS',group=GROUP,models=graphs,
        no_A_F_reuse_from_main_or_other_dose=True,global_scene_exposure_unchanged=True,
        CPU_reservation_64_for_16_single_threaded_ranks_with_loader_threads=True))
    print('SIX_STRONG_K1_FRESH_A_AND_F_WORKFLOWS_SUBMITTED',flush=True)


if __name__=='__main__':main()
