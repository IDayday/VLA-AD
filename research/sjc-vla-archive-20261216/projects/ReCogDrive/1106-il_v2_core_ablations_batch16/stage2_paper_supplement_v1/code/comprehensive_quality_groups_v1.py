"""Common natural-population repair/damage breakdown from accepted policies."""
from pathlib import Path
import numpy as np
from comprehensive_data_v1 import ROOT,B16,X,POPS,read,ref


def compute(data):
    meta=read(B16.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    rows=[]
    for model in [data['main']]+data['models']:
        receipt=read(model['receipt']['path'])
        for pop in POPS:
            if model['group']=='DIRECT_A_DRIVING':
                source=receipt['result'];artifact=np.load(source['path'])
                ids=np.asarray(meta['indices'][pop]);policy=1 if model['K']==0 else 2
                selected=artifact['scores'][ids,policy];base=artifact['scores'][ids,0]
                choices=np.zeros(len(ids),np.int64) if policy==1 else artifact['main_expert'][ids]
            else:
                if model['group']=='MAIN':
                    path=Path(data['baseline']['scorer']['path']).parent/f'evaluation/{pop}/COMPLETE.json'
                    record=read(path);source=record['result']
                elif model['group'] in ['A7_OFFICIAL','S214_NATIVE']:
                    official=read(receipt['source']['path'])
                    assert ref(receipt['source']['path'])==receipt['source']
                    source=next(row['result'] for row in official['rows'] if row['population']==pop)
                elif model['group']=='S217_EXTRA':
                    variant=next(row for row in receipt['rows'] if row['kind']==model['extra_kind'])
                    metric=next(row for row in variant['metrics'] if row['population']==pop)
                    source=read(metric['source']['path'])['result']
                else:
                    pointer=receipt['population_metrics'][pop]['source']
                    source=read(pointer['path'])['result']
                artifact=np.load(source['path']);ids=artifact['indices']
                selected=artifact['selected_per_noise'];base=artifact['Base_per_noise'];choices=artifact['choice']
            assert np.array_equal(ids,np.asarray(meta['indices'][pop]))
            assert selected.shape==base.shape==(len(ids),5)
            assert abs(float(selected.mean())-model['metrics'][pop])<1e-9
            assert abs(float(base.mean())-data['base']['metrics'][pop])<1e-8
            delta=(selected-base).mean(1);quality=base.mean(1);groups=[]
            for label,mask in [('Base均分<70',quality<70),('Base均分70—90',(quality>=70)&(quality<=90)),('Base均分>90',quality>90)]:
                n=int(mask.sum());assert n>0
                groups.append(dict(group=label,scenes=n,fraction=n/len(ids),
                    selected_ePDMS=float(selected[mask].mean()),Base_ePDMS=float(base[mask].mean()),
                    delta_Base=float(delta[mask].mean()),population_contribution=float(delta[mask].sum()/len(ids)),
                    positive_change_fraction=float((delta[mask]>1e-8).mean()),
                    negative_change_fraction=float((delta[mask]<-1e-8).mean())))
            assert abs(sum(row['population_contribution'] for row in groups)-float(delta.mean()))<1e-10
            rows.append(dict(label=model['label'],group=model['group'],population=pop,scenes=len(ids),
                ePDMS=float(selected.mean()),delta_Base=float(delta.mean()),groups=groups,
                nonzero_candidate_fraction=float((choices!=0).mean()),
                selection_is_per_execution=choices.ndim==2,
                nonzero_index_is_not_representation_repair_for_Base_sampling=model['group']=='BASE_SAMPLING',
                source=source,scientific_acceptance=model['receipt']))
            artifact.close()
    return dict(status='COMPLETE_COMMON_QUALITY_GROUP_BREAKDOWN',rows=rows,
        group_definition='Original native IL Base five-noise mean: <70, [70,90], >90; natural population weights.',
        tiny_change_tolerance=1e-8,not_new_training_or_model_selection=True,
        all_group_contributions_reproduce_population_delta=True)
