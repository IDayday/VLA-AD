"""Replay only the frozen sampler, not training, to count actual source exposure."""
from native_common_v1 import *
import importlib

def main():
    data=read(ROOT/'manifests/DATA_V1.json');hard=set(data['hard_offsets'])
    real={id(row):i for i,row in enumerate(data['real'])};synthetic={id(row):i for i,row in enumerate(data['synthetic'])}
    rows=[]
    for exp in ['S219','S220','S221','S222','S223','S224','S221_S10','S222_H25']:
        pointer=ROOT/f'selection/{exp}/CURRENT_REVIEW.json';path=Path(read(pointer)['path']) if pointer.exists() else ROOT/f'selection/{exp}/CURVE_REVIEW_V1.json';review=read(path)
        assert review['status']=='FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE'
        course=read(ROOT/f'manifests/{exp}_COURSE_V1.json');module=importlib.import_module('native_train_v5' if exp in ['S221_S10','S222_H25'] else 'native_train_v4')
        counts=dict(REAL=0,SYNTHETIC=0,REAL_original_S0_hard=0);seen_real=set();seen_syn=set();chosen=None
        def snapshot():
            total=counts['REAL']+counts['SYNTHETIC']
            return dict(counts,successful_update_examples=total,unique_real_pool_entries=len(seen_real),unique_synthetic_pool_entries=len(seen_syn),
                        actual_original_hard_fraction_all_examples=counts['REAL_original_S0_hard']/total,
                        actual_synthetic_fraction=counts['SYNTHETIC']/total)
        for point,state in zip(review['curves'],review['training']):
            segment=point['segment'];before=dict(counts)
            for batch in module.batches(course,data,segment,course['segment_steps']):
                for row in batch:
                    identity=id(row)
                    if identity in real:
                        i=real[identity];counts['REAL']+=1;counts['REAL_original_S0_hard']+=i in hard;seen_real.add(i)
                    else:
                        i=synthetic[identity];counts['SYNTHETIC']+=1;seen_syn.add(i)
            for domain in ['REAL','SYNTHETIC']:
                assert counts[domain]-before[domain]==state['domain_exposure'][domain]
            if segment==review['selected_segment']:chosen=snapshot()
        assert chosen is not None
        rows.append(dict(experiment=exp,kind=course['kind'],strategy=course['strategy'],selected_segment=review['selected_segment'],
            selected_updated_checkpoint=chosen,all_completed_training=snapshot(),review=ref(path),course=ref(ROOT/f'manifests/{exp}_COURSE_V1.json'),
            sampler_code=ref(module.__file__),E0_fallback_has_zero_new_training_exposure=review['E0_better']))
    save(ROOT/'analysis/NATIVE_ACTUAL_SOURCE_EXPOSURE_V1.json',dict(status='PASS_NATIVE_ACTUAL_SUCCESSFUL_UPDATE_SOURCE_EXPOSURE',rows=rows,
        real_pool=len(data['real']),synthetic_pool=len(data['synthetic']),hard_pool=len(hard),source_manifest=ref(ROOT/'manifests/DATA_V1.json'),
        exactly_replayed_frozen_sampler_only=True,no_training_or_model_selection=True,no_TEST_read=True,
        unique_entries_not_independent_statistical_samples=True,AMP_failed_retries_not_extra_successful_update_examples=True))
    print('NATIVE_ACTUAL_SOURCE_EXPOSURE_AUDITED',[(r['experiment'],r['selected_updated_checkpoint']['unique_real_pool_entries'],r['selected_updated_checkpoint']['unique_synthetic_pool_entries']) for r in rows],flush=True)

if __name__=='__main__':main()
