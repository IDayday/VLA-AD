"""Own joint per-execution Oracle for a timing-frozen Base candidate prefix."""
from pathlib import Path
import argparse
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'frozen/train_v1'))
from b13_v2_policy_math import oracle,compose

def main(count):
    frozen=ROOT/'resources/S202_BUDGET_N_FROZEN_V1.json';budget=read(frozen)
    assert count==budget['selected_N'] and count in [2,4,8,16]
    accepted=ROOT/'resources/S202_SOURCE_ACCEPTANCE_V1.json';source=read(read(accepted)['full_feedback']['path'])
    arrays=source['arrays'];terms=np.load(arrays['terms'],mmap_mode='r')
    edges=np.load(arrays['edge'],mmap_mode='r');previous=np.load(source['previous'])
    meta=read(ROOT.parent.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    rows=[]
    for population in ['TRAIN','TUNE','TEST']:
        ids=np.asarray(meta['indices'][population]);lookup={int(index):i for i,index in enumerate(ids)}
        prev=np.asarray([lookup.get(int(previous[index]),-1) for index in ids])
        t=np.asarray(terms[ids,:count]);e=np.asarray(edges[ids,:,:count,:count])
        choices=[];values=[]
        for n in range(5):
            pick,score=oracle(t[:,:,n:n+1],e[:,n:n+1],prev)
            check=compose(t[:,:,n:n+1],e[:,n:n+1],prev,pick)
            assert np.max(abs(check-score))<1e-10
            choices.append(pick);values.append(score[:,0])
        choices=np.stack(choices,1);values=np.stack(values,1)
        out=ROOT/f'cache/S202_BASE{count}_Oracle/{population}';out.mkdir(parents=True,exist_ok=False)
        artifact=out/'PER_EXECUTION_ORACLE.npz';np.savez(artifact,indices=ids,choice=choices,values=values)
        rows.append(dict(population=population,scenes=len(ids),per_execution_Oracle=float(values.mean()),
                         per_noise_Oracle=values.mean(0).tolist(),result=ref(artifact)))
    save(ROOT/f'resources/S202_BASE{count}_SOURCE_ACCEPTANCE_V1.json',dict(
        status='PASS_B16_BASE_PREFIX_OWN_JOINT_PER_EXECUTION_ORACLE',candidate_count=count,
        rows=rows,source=ref(accepted),timing_frozen_N=ref(frozen),
        exact_candidate_prefix=True,noise_mapping_unchanged=True,
        joint_Oracle_recomputed_not_sliced=True,joint_F_training_still_required=True))
    print('BASE_PREFIX_JOINT_ORACLE_ACCEPTED',count,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,required=True);main(p.parse_args().count)
