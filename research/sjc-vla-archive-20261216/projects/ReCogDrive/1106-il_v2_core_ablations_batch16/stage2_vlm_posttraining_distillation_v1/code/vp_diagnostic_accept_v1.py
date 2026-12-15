"""Independent CPU-only teacher diagnostic identity, coverage and numeric acceptance."""
from vp_common_v2 import *
import math,collections

def main():
    import numpy as np
    panels=read(ROOT/'manifests/DIAGNOSTIC_PANELS_V1.json')['panels']
    bank=Path(read(B16/'resources/NEW_BASELINE.json')['feedback']['path']);choices={};oracle_refs={}
    for pop in ['TRAIN','TUNE','TEST']:
        pp=bank.parent/f'{pop}_ORACLE.npz';oracle_refs[pop]=ref(pp)
        with np.load(pp) as z:choices[pop]={int(i):int(k) for i,k in zip(z['indices'],z['choice'])}
    rows=[]
    for exp in [*[f'S{i}' for i in range(234,240)],'S242','S243']:
        ap=ROOT/'acceptance'/f'{exp}_FULL_V1.json';accepted=read(ap)
        assert accepted['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL'
        selection=read(ROOT/'selection'/exp/'BEST_TUNE.json');assert selection['status']=='COMPLETE_TUNE_SELECTED'
        seg=selection['best']['segment'];source=ref(ROOT/'runs'/exp/'formal'/f'segment{seg:02d}/COMPLETE.json')
        for pop in ['TRAIN','TUNE','TEST']:
            expected_eval=ROOT/'evaluation'/exp/f'segment{seg:02d}'/pop/'COMPLETE.json'
            assert Path(accepted['populations'][pop]['source']['path'])==expected_eval
            folder=ROOT/'analysis/diagnostic'/exp/'formal'/pop;combined=read(folder/'COMPLETE.json')
            assert combined['status']=='PASS_FROZEN_VLM_ERROR_DIAGNOSTIC_PANELS' and combined['not_population_PDMS_or_TEST_selection']
            all_records=[];workers=[]
            for rank in range(16):
                p=folder/'workers'/f'rank{rank:02d}_COMPLETE.json';d=read(p)
                assert d['status']=='COMPLETE_VLM_DIAGNOSTIC_PANEL_RANK' and d['source']==source and not d['engineering_only']
                assert d['only_diagnostics_teacher_not_used_to_select_checkpoint']
                all_records+=d['records'];workers.append(ref(p))
            assert combined['records']==all_records and len(all_records)==640
            for panel,count in [('natural_512',512),('extra_hard_S0_lt70',128)]:
                rr=[x for x in all_records if x['panel']==panel]
                assert len(rr)==count and collections.Counter(x['index'] for x in rr)==collections.Counter(panels[pop][panel])
                summary=next(x for x in combined['summaries'] if x['panel']==panel)
                for x in rr:
                    assert x['teacher_k']==choices[pop][x['index']]
                    for key in ['H','Base_H','H_D48_contribution','H_perpendicular_contribution','T','Base_T','student_shift_RMS','H_edited','H_unedited']:
                        assert math.isfinite(x[key]) and x[key]>=0
                    assert len(x['T_per_noise'])==5 and all(math.isfinite(v) and v>=0 for v in x['T_per_noise'])
                    assert abs(float(np.mean(x['T_per_noise']))-x['T'])<1e-12
                    assert abs(x['H_D48_contribution']+x['H_perpendicular_contribution']-x['H'])<1e-5*max(1.,x['H'])
                for key in ['H','Base_H','H_D48_contribution','H_perpendicular_contribution','T','Base_T','student_shift_RMS','H_edited','H_unedited']:
                    assert abs(float(np.mean([x[key] for x in rr]))-summary[key])<1e-12
                for output,numerator,denominator in [('H_error_absorbed','H','Base_H'),('T_error_absorbed','T','Base_T')]:
                    value=1-summary[numerator]/summary[denominator] if summary[denominator] else None
                    assert (summary[output] is None and value is None) or abs(summary[output]-value)<1e-12
            rows.append(dict(experiment=exp,population=pop,selected_segment=seg,source_model=source,accepted=ref(ap),diagnostic=ref(folder/'COMPLETE.json'),oracle=oracle_refs[pop],workers=workers,records=640,panel_counts=[512,128],teacher_choice_matches_population_oracle=True))
    save(ROOT/'acceptance/TEACHER_DIAGNOSTICS_IDENTITY_V1.json',dict(status='PASS_TEACHER_DIAGNOSTIC_SELECTED_SOURCE_POPULATION_AND_NUMBERS',rows=rows,count=len(rows),source_panels=ref(ROOT/'manifests/DIAGNOSTIC_PANELS_V1.json'),not_population_scores_and_not_selection_inputs=True,time=stamp()))
    print('TEACHER_DIAGNOSTIC_IDENTITY_ALL24_ACCEPTED',flush=True)

if __name__=='__main__':main()
