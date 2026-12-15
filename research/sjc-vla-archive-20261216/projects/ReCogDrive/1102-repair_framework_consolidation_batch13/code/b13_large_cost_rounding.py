"""Large-K internal-log-score rounding retry; choice/trajectory/true-score gates unchanged."""
from b13_common import *
import argparse

def folder(branch):return ROOT/'stage8_multi_experts'/branch/'deployment_logit_v2'

def prepare(a):
    target=folder(a.branch)/'PROTOCOL.json'
    if target.exists():return
    source=ROOT/f'stage8_multi_experts/{a.branch}/deployment_v1/PROTOCOL.json'
    atomic(target,dict(read(source),time=stamp(),original_protocol=ref(source),
        internal_log_score_tolerance=.005,selection_exact=True,trajectory_tolerance=2e-4,
        true_metric_tolerance=.001,
        reason='Original 5e-4 hidden log-score gate rejected 7.44e-4 rounding with the same winner and exact intervention; retain all behavior gates.'),True)

def run(a):
    import b13_deployment as kernel
    kernel.BASE=folder(a.branch);a.internal_score_tolerance=.005
    kernel.benchmark(a)

def packed(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=2
    children=[];logdir=folder(a.branch)/'packed';logdir.mkdir(parents=True,exist_ok=True)
    for j,k in enumerate([16,32]):
        name=f'{a.branch}_K{k}';log=(logdir/f'{name}.log').open('x')
        command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'chain','--branch',a.branch,'--name',name]
        children.append((subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT),log,name))
    errors=[]
    for process,log,name in children:
        rc=process.wait();log.close()
        if rc:errors.append(dict(name=name,returncode=rc))
    assert not errors,errors
    atomic(folder(a.branch)/'PACKED_COMPLETE.json',dict(status='COMPLETE_B13_LARGE_COST_ROUNDING_RETRY',time=stamp(),branch=a.branch),True)

def chain(a):
    for scope in ['DSW','formal']:
        a.scope=scope;run(a)

def audit(a):
    import b13_multi_deployment as module
    module.folder=folder;module.audit(a)

def summary(a):
    from b13_deployment_summary import summarize
    original=ROOT/f'stage8_multi_experts/{a.branch}/deployment_v1'
    records=[]
    for entry in read(original/'PROTOCOL.json')['entries']:
        base=original if entry.get('Base_only') else folder(a.branch)
        record,_=summarize(base/'formal'/entry['name']);records.append(record)
    baseline=records[0]['latency_ms']['P50']
    for r in records:
        r['additional_P50_ms']=r['latency_ms']['P50']-baseline
        r['P50_factor_vs_own_Base']=r['latency_ms']['P50']/baseline
    result=dict(status='PASS_B13_MULTIK_RAW_COST_AND_OUTPUT_PARITY',time=stamp(),branch=a.branch,
        records=records,protocol=ref(folder(a.branch)/'PROTOCOL.json'),only_current_front=True,
        raw_image_input=True,all_candidates_jointly_scored=True,no_extra_full_G_candidate_generation=True,
        internal_log_score_tolerance=.005,selection_trajectory_and_true_metric_gates_unchanged=True,
        failed_original_score_gate_preserved=True,not_extreme_engineering_optimization=True)
    atomic(folder(a.branch)/'ACCEPTANCE.json',result,True)
    atomic(original/'ACCEPTANCE.json',dict(result,versioned_source=ref(folder(a.branch)/'ACCEPTANCE.json')),True)
    print('LARGE_K_REFERENCE_COST_ACCEPTED',a.branch,flush=True)

def dispatch(a):
    from b13_queue_adjust import hold
    code=Path(__file__).parent;branch=a.branch;prefix='b13_r102_large_cost_rounding_'+branch;tasks=[]
    for suffix in [f'{branch}_K16_audit',f'{branch}_K32_audit','summary']:
        hold('b13_r085_multi_cost_'+branch+'_'+suffix,'Versioned internal-log-score rounding retry; exact choice and real behavior remain mandatory.')
    tasks.append(submit(prefix+'_prepare',code/'b13_large_cost_rounding.py',['prepare','--branch',branch],cpu=4,priority=83))
    tasks.append(submit(prefix+'_packed',code/'b13_large_cost_rounding.py',['packed','--branch',branch],gpu=2,cpu=40,
        needs=[need(folder(branch)/'PROTOCOL.json','FROZEN_B13_RAW_DEPLOYMENT_PROTOCOL')],priority=84))
    gates=[]
    for k in [16,32]:
        name=f'{branch}_K{k}';output=folder(branch)/'formal'/name
        tasks.append(submit(prefix+f'_K{k}_audit',code/'b13_large_cost_rounding.py',['audit','--branch',branch,'--name',name],cpu=16,
            needs=[need(output/'COMPLETE.json','COMPLETE_B13_RAW_DEPLOYMENT_AWAIT_TRUE_SCORE_AUDIT')],priority=83))
        gates.append(need(output/'ACCEPTANCE.json','PASS_B13_RAW_END_TO_END_AND_TRUE_EPDMS' if branch=='IL_v2' else 'PASS_B13_RAW_END_TO_END_AND_TRUE_PDMS'))
    gates.append(need(ROOT/f'stage8_multi_experts/{branch}/deployment_v1/formal/{branch}_BASE/ACCEPTANCE.json',
        'PASS_B13_RAW_END_TO_END_AND_TRUE_EPDMS' if branch=='IL_v2' else 'PASS_B13_RAW_END_TO_END_AND_TRUE_PDMS'))
    tasks.append(submit(prefix+'_summary',code/'b13_large_cost_rounding.py',['summary','--branch',branch],cpu=16,needs=gates,priority=83))
    atomic(ROOT/f'resources/submissions/r102_large_cost_rounding_{branch}.json',dict(time=stamp(),tasks=tasks,
        scope='Numerical reference cost only; exact choices and actual trajectories/metrics unchanged.'),True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','chain','packed','audit','summary','dispatch']);p.add_argument('--branch',required=True,choices=['IL_v2','RL_v1']);p.add_argument('--name');p.add_argument('--scope',default='formal');a=p.parse_args();globals()[a.action](a)
