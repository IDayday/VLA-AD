"""Keep one GPU phase per route; score LR panels on CPU asynchronously."""
from b22_common_v1 import *
import subprocess
CLI='/mnt/workspace/compute-pool/bin/pool'

def submit(ident,gpus,cpus,mem,priority,deps,args,requires=()):
    path=ROOT/'resources/submissions'/(ident+'.json')
    if path.exists():return ident
    cmd=[CLI,'submit','--id',ident,'--group','b22_v1','--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),
        '--priority',str(priority),'--cwd',str(ROOT),'--env','PYTHONDONTWRITEBYTECODE=1','--stall-seconds','1800']
    for dep in deps:cmd+=['--after',dep]
    for p,status in requires:cmd+=['--require-status',str(p)+'='+status]
    for name in ['b22_common_v1.py','b22_original_v3.py','b22_model_v1.py','b22_model_v2.py','b22_v2_cpu_v1.py',
                 'b22_evaluate_v1.py','b22_score_v1.py','b22_eval_bundle_v1.py','b22_eval_gate_v1.py','b22_lr_select_v1.py','b22_signal_g16_v1.py']:
        cmd+=['--code',str(ROOT/'code'/name)]
    for p in [ROOT/'manifests/DATA_V2.json',ROOT/'manifests/NEIGHBORS_V1.json',ROOT/'manifests/ORIGINAL_MODELS_V1.json',
        ROOT/'manifests/LR_TUNE_PANEL_V1.json',ROOT/'configs/EVAL_ENGINEERING_E0_V1.json',ROOT/'acceptance/EVAL_CONCURRENCY_DSW_V1.json']:
        cmd+=['--code',str(p)]
    if 'real16' in ident:cmd+=['--no-fill']
    receipt=json.loads(subprocess.check_output(cmd+['--']+list(map(str,args)),text=True));save(path,receipt);return ident

def main():
    graph=read(ROOT/'resources/TRAINING_TASK_GRAPH_V1.json');by_group={r['group']:r for r in graph['routes']}
    gate=submit('b22_native_eval_real16_v1',16,160,256,-85,[by_group['B22-SFT-NAT']['pilot_tasks'][-1]],
        ['{python}','-u','-B',ROOT/'code/b22_eval_gate_v1.py','run'])
    accept=submit('b22_native_eval_real16_accept_v1',0,8,32,-86,[gate],
        ['{python}','-u','-B',ROOT/'code/b22_eval_gate_v1.py','accept'])
    signal=submit('b22_GRPO_policy_reference_signal_real16_v1',16,160,640,-85,[by_group['B22-GRPO-NAT']['pilot_tasks'][-1],accept],
        ['{python}','-u','-B',ROOT/'code/b22_signal_g16_v1.py','pool'])
    routes=[]
    for r in graph['routes']:
        group=r['group'];slug=group.lower().replace('-','_');deps=[r['pilot_tasks'][-1],accept]
        if group=='B22-GRPO-NAT':deps.append(signal)
        infer=submit(slug+'_six_LR_panel_predictions_v1',16,160,256,-80,deps,
            ['{python}','-u','-B',ROOT/'code/b22_eval_bundle_v1.py','--group',group])
        score=submit(slug+'_six_LR_panel_scores_and_freeze_v1',0,8,64,-81,[infer],
            ['{python}','-u','-B',ROOT/'code/b22_lr_select_v1.py','--group',group])
        routes.append(dict(group=group,LR_predictions=infer,LR_scoring_and_selection=score))
    save(ROOT/'resources/LR_EVALUATION_TASK_GRAPH_V1.json',dict(status='SUBMITTED_LR_PANEL_AND_NATIVE_EVAL_GATES',time=stamp(),routes=routes,
        native_eval_gate=gate,native_eval_accept=accept,policy_reference_real16_probe=signal,
        no_extra_scientific_configurations=True,no_TEST_selection=True,route_GPU_phases_serial=True))
    print('B22_LR_PANELS_AND_SEPARATE_SIGNAL_GATES_SUBMITTED',flush=True)

if __name__=='__main__':main()
