"""Frozen before new TEST: repetitions of the declared first bank, not best bank."""
from pathlib import Path
import copy
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent


def main():
    sources=[('A1_FIRST',B16/'configs/NEW/n00.json'),('A3_FIRST',B16/'configs/NEW/n03.json'),
             ('A4_FIRST',B16/'configs/NEW/n06.json'),('A6_DIRECT',B16/'configs/NEW/A6_DIRECT.json'),
             ('K1_CENTER',B16/'configs/NEW/n13.json')]
    rows=[]
    for label,path in sources:
        source=read(path)
        assert source['seed']==20261027 and source['lambda_fixed']==1.
        assert (B16/'accepted'/(source['name']+'.json')).exists()
        for seed in [20261026,20261028]:
            cfg=copy.deepcopy(source)
            cfg.update(name=f'B16_S209_{label}_S{seed}',seed=seed,
                       workflow_root=str(ROOT/'workflow'),S209_predeclared=True,
                       repeated_first_seed_source=ref(path),no_TEST_dependent_repeat_selection=True)
            cfg.pop('engineering_recovery',None)
            cp=ROOT/f'configs/S209_{label}_S{seed}.json';save(cp,cfg)
            rows.append(dict(label=label,seed=seed,config=ref(cp),kind='A_and_F',
                             existing_27=ref(B16/'accepted'/(source['name']+'.json'))))
    # Actual-input F-only repetitions reuse the same exact G material, not A.
    source_path=ROOT/'configs/S2_01_ACTUAL_FIXED.json';source=read(source_path)
    prediction=ROOT/'workflow/predictions'/source['name']/'formal/COMPLETE.json'
    for seed in [20261026,20261028]:
        cfg=copy.deepcopy(source);cfg.update(name=f'B16_S209_ACTUAL_FIXED_S{seed}',seed=seed,
                                           S209_predeclared=True,repeated_first_seed_source=ref(source_path))
        cp=ROOT/f'configs/S209_ACTUAL_FIXED_S{seed}.json';save(cp,cfg)
        destination=ROOT/'workflow/predictions'/cfg['name']/'formal/COMPLETE.json'
        save(destination,dict(read(prediction),exact_material_reuse_from=ref(prediction)))
        rows.append(dict(label='ACTUAL_FIXED',seed=seed,config=ref(cp),kind='F_only',
                         existing_27=ref(ROOT/'accepted/S2_01_ACTUAL_FIXED_V1.json')))
    save(ROOT/'resources/S209_READY_REPEAT_CONFIGS_V1.json',dict(
        status='PREPARED_DECLARED_READY_REPEATS',scope=ref(ROOT/'resources/EXECUTION_SCOPE_V2.json'),
        models=rows,remaining_declared_repeats=['MLP256_TUNE_dose','MLP512_TUNE_dose','BASE33'],
        fixed_first_construction_seed=2026111601,not_best_TEST_bank=True,
        timing='Lower priority than distinct scientific questions; may fill resources when higher-priority prerequisites are unmet.'))
    print('DECLARED_READY_REPETITIONS_PREPARED',len(rows),flush=True)


if __name__=='__main__':main()
