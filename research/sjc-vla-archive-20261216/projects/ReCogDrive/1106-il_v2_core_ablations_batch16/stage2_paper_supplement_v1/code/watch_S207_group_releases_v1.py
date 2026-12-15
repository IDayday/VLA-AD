"""Scientifically gated group handover; never creates the initial release gate."""
from pathlib import Path
import time
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1]


def main():
    for K,indices in [(32,[5,8,11]),(8,[4,7,10]),(4,[3,6,9])]:
        out=ROOT/f'resources/S207_K{K}_GROUP_ACCEPTANCE_V1.json'
        if out.exists():assert read(out)['status']==f'PASS_B16_S207_K{K}_THREE_DATA_AMOUNTS';continue
        while True:
            paths=[]
            for index in indices:
                cfg=read(ROOT/f'configs/static{index:02d}.json')
                path=ROOT/'accepted'/(cfg['name']+'.json')
                if not path.exists():break
                d=read(path);assert d['status']=='PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
                assert d['K']==K and set(d['population_metrics'])=={'TRAIN','TUNE','TEST'}
                paths.append(ref(path))
            if len(paths)==3:break
            time.sleep(30)
        save(out,dict(status=f'PASS_B16_S207_K{K}_THREE_DATA_AMOUNTS',K=K,
                      fractions=[.25,.5,.75],accepted_models=paths,
                      uses_all_predeclared_results_without_selection=True))
        print('S207_K_GROUP_SCIENTIFICALLY_ACCEPTED',K,flush=True)


if __name__=='__main__':main()
