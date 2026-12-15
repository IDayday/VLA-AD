"""A bounded 2,048-case TRAIN-heldout G calibration; no full A/F grid yet."""
from pathlib import Path
import json
import subprocess
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
POOL='/mnt/workspace/compute-pool/bin/pool';GROUP='b16_s2_K1_calibration_v1'


def main():
    path=ROOT/'libraries/S203_INNER_CAL/COMPLETE.json'
    assert read(B16/'feedback/S2/S203_INNER_CAL/K12/DSW_GATE.json')['status']=='PASS_B13_IL_FULL_FEEDBACK_DSW'
    frozen=list((ROOT/'frozen/feedback_v3').glob('*.py'))
    gate=ROOT/'code/static_workflow_dispatch_v1.py';job=ROOT/'code/conditional_feedback_job_v1.py'
    selection=ROOT/'code/K1_CAL_accept_and_refit_v1.py'
    def submit(tail,gpus,cpus,memory,priority,parents,argv):
        ident='b16_s2_K1_CAL_'+tail+'_v1';receipt=ROOT/'resources/tasks'/(ident+'.json')
        if receipt.exists():return ident
        cmd=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),
             '--mem-gb',str(memory),'--priority',str(priority),'--stall-seconds','1200']
        for parent in parents:cmd+=['--after',parent]
        for code in frozen+[selection,ROOT/'code/s203_K1_fit_v1.py',ROOT/'code/k1_math_v1.py']:
            cmd+=['--code',str(code)]
        task=json.loads(subprocess.check_output(cmd+['--']+list(map(str,argv)),text=True));save(receipt,task);return ident
    real=submit('real16',16,160,512,143,[],['{python}','-u','-B',job,'pool','--library',path,'--scope','real16'])
    check=submit('real16_accept',0,8,48,128,[real],['{python}','-u','-B',gate,'real16_accept','--library',path])
    formal=submit('G2048',16,160,512,148,[check],['{python}','-u','-B',job,'pool','--library',path,'--world','64'])
    chosen=submit('select',0,8,48,128,[formal],['{python}','-u','-B',selection,'select'])
    refit=submit('ALLTRAIN_refit',0,8,48,130,[chosen],['{python}','-u','-B',selection,'refit'])
    save(ROOT/'resources/S203_K1_CAL_TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_S203_HELD_TRAIN_CALIBRATION_AND_ALLTRAIN_REFIT',library=ref(path),
        tasks=[real,check,formal,chosen,refit],group=GROUP,
        no_TUNE_or_TEST_calibration=True,no_scoring_of_full_TEST_candidates_yet=True))
    print('K1_CAL_FIVE_TASKS_SUBMITTED',flush=True)


if __name__=='__main__':main()
