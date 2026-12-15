"""Constraint-matched Oracle for the existing repair candidates at each noise."""
from pathlib import Path
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT.parent/'frozen/train_v1'),'/mnt/workspace/compute-pool']
from b13_v2_policy_math import oracle,compose
from poollib.monitor import progress

def main():
    baseline=read(ROOT.parent/'resources/NEW_BASELINE.json');source=read(baseline['feedback']['path'])
    terms=np.load(source['arrays']['terms'],mmap_mode='r');edges=np.load(source['arrays']['edge'],mmap_mode='r')
    previous=np.load(source['previous'])
    meta=read(ROOT.parent.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json');rows=[]
    for population in ['TRAIN','TUNE','TEST']:
        ids=np.asarray(meta['indices'][population]);lookup={int(index):j for j,index in enumerate(ids)}
        prev=np.asarray([lookup.get(int(previous[index]),-1) for index in ids])
        t=np.asarray(terms[ids]);e=np.asarray(edges[ids]);choices=[];values=[]
        for n in range(5):
            choice,value=oracle(t[:,:,n:n+1],e[:,n:n+1],prev)
            actual=compose(t[:,:,n:n+1],e[:,n:n+1],prev,choice)
            assert np.max(abs(value-actual))<1e-10
            choices.append(choice);values.append(value[:,0])
        choices=np.stack(choices,1);values=np.stack(values,1)
        fixed=next(row['Oracle_ePDMS'] for row in source['rows'] if row['population']==population)
        assert values.mean()>=fixed-1e-9
        out=ROOT/f'cache/S201_current_noise_Oracle/{population}';out.mkdir(parents=True,exist_ok=False)
        artifact=out/'ORACLE.npz';np.savez(artifact,indices=ids,choice=choices,values=values)
        rows.append(dict(population=population,scenes=len(ids),per_execution_Oracle=float(values.mean()),
                         per_noise_Oracle=values.mean(0).tolist(),fixed_scene_Oracle=fixed,result=ref(artifact)))
        progress(len(rows),3,'repair_current_noise_joint_Oracle')
    save(ROOT/'resources/S201_CURRENT_NOISE_ORACLE_V1.json',dict(
        status='PASS_EXISTING_REPAIR_PER_EXECUTION_JOINT_ORACLE',rows=rows,
        source_feedback=baseline['feedback'],constraint='Independent noise choices, joint EC within each noise',
        ordinary=False,no_new_candidates_or_model_selection=True))
    print('REPAIR_CURRENT_NOISE_JOINT_ORACLE_ACCEPTED',rows,flush=True)

if __name__=='__main__':main()
