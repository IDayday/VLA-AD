"""Bounded initial courses: one learning checkpoint ahead of full-TUNE CPU work."""
from native_common_v1 import *
import argparse,subprocess
def submit(ident,script,args,gpus,cpus,mem,priority,needs=(),requirements=()):
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b16_native_posttraining_v1','--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),'--cwd',str(W)]
    for code in [ROOT/'code/native_common_v1.py',ROOT/'code/native_model_v3.py',ROOT/'code/native_model_v1.py',ROOT/'resources/ACTIVE_TRAINING_SCOPES_V1.json']:cmd+=['--code',str(code)]
    for n in needs:cmd+=['--after',n]
    for path,status in requirements:cmd+=['--require-status',str(path)+'='+status]
    cmd+=['--','python','-u','-B',str(script)]+list(map(str,args))
    result=subprocess.run(cmd,capture_output=True,text=True,check=True);save(ROOT/'resources/submitted'/f'{ident}.json',json.loads(result.stdout));return ident
def main(segment):
    assert 0<=segment<=5;graph=[]
    for n in range(219,225):
        exp=f'S{n}';scope=read(ROOT/'resources/ACTIVE_TRAINING_SCOPES_V1.json')[exp]
        if False: # training tasks already queued; only replace the evaluation graph

            req=[(ROOT/f'runs/{exp}/{scope}/segment{segment-1:02d}/COMPLETE.json','COMPLETE_NATIVE_TRAINING_SEGMENT'),(ROOT/f'evaluation/{exp}/segment{segment-2:02d}/TUNE/COMPLETE.json','PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION')]
            ident=f'b16_s{n}_segment{segment:02d}_train_v4'
            graph.append(submit(ident,ROOT/'code/native_train_v4.py',['pool','--experiment',exp,'--scope',scope,'--segment',segment],16,96,384,120,requirements=req))
        prefix=f'b16_s{n}_seg{segment:02d}_TUNE';ready=ROOT/f'runs/{exp}/{scope}/segment{segment:02d}/COMPLETE.json'
        for action,gpus,cpus,mem,needs in [('gpu_pool',16,128,384,[]),('metric',0,64,160,[prefix+'_plans_v4']),('merge',0,8,96,[prefix+'_metric_v4'])]:
            name='plans' if action=='gpu_pool' else action;ident=prefix+'_'+name+'_v4'
            args=[action,'--experiment',exp,'--population','TUNE','--segment',segment]
            if action=='metric':args+=['--workers','56']
            graph.append(submit(ident,ROOT/'code/native_evaluate_v4.py',args,gpus,cpus,mem,110 if gpus else 105,needs=needs,
               requirements=[(ready,'COMPLETE_NATIVE_TRAINING_SEGMENT'),(ROOT/'acceptance/REAL16_EVALUATION_V2.json','PASS_UPDATED_NATIVE_POLICY_FULL16_EVALUATION')]))
    save(ROOT/f'resources/SEGMENT{segment:02d}_EVALUATION_GRAPH_V4.json',dict(status='FINITE_NATIVE_INITIAL_COURSE_QUEUED_WITH_BOUNDED_LOOKAHEAD',tasks=graph,segment=segment,full_TUNE_scenes=17475,noises=5,needs_TUNE_two_checkpoints_back_before_further_learning=segment>=2))
    print('NATIVE_FINITE_SEGMENT_GRAPH_READY',segment,len(graph),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('segment',type=int);main(p.parse_args().segment)
