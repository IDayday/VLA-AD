"""Dispatch complete TRAIN/TEST only after full-TUNE sufficiency freezes a model."""
from native_common_v1 import *
import argparse,subprocess
def main(exp):
    pointer=ROOT/f'selection/{exp}/CURRENT_REVIEW.json';review=Path(read(pointer)['path']);d=read(review)
    assert d['status']=='FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE' and not d['decision_uses_TEST']
    segment=d['selected_segment'];tasks=[]
    for population in ['TRAIN','TEST']:
        prefix=f'b16_{exp.lower()}_selected_{population}_extended';previous=None
        for action,gpus,cpus,mem in [('gpu_pool',16,96,384),('metric',0,64,160),('merge',0,8,96)]:
            name='plans' if action=='gpu_pool' else action;ident=prefix+'_'+name+'_v4';cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b16_native_posttraining_v1','--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority','105' if gpus else '100','--cwd',str(W)]
            for path in [ROOT/'code/native_common_v1.py',ROOT/'code/native_model_v1.py',ROOT/'resources/ACTIVE_TRAINING_SCOPES_V1.json',review]:cmd+=['--code',str(path)]
            if previous:cmd+=['--after',previous]
            cmd+=['--require-status',str(review)+'=FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE','--','python','-u','-B',str(ROOT/'code/native_evaluate_v4.py'),action,'--experiment',exp,'--population',population,'--segment',str(segment),'--training-scope',('formal' if exp in ['S221_S10','S222_H25'] else read(ROOT/'resources/ACTIVE_TRAINING_SCOPES_V1.json')[exp])]
            if action=='metric':cmd+=['--workers','56']
            result=subprocess.run(cmd,check=True,capture_output=True,text=True);save(ROOT/'resources/submitted'/f'{ident}.json',json.loads(result.stdout));tasks.append(ident);previous=ident
    save(ROOT/f'selection/{exp}/FULL_EVALUATION_EXTENDED_GRAPH_V1.json',dict(status='SELECTED_UPDATED_NATIVE_FULL_TRAIN_TEST_SUBMITTED',experiment=exp,selected_segment=segment,review=ref(review),tasks=tasks,TRAIN=85813,TEST=12146,noises=5,source_selection_before_TEST=True))
    print('NATIVE_SELECTED_TRAIN_TEST_SUBMITTED',exp,segment,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('experiment');main(p.parse_args().experiment)
