"""Count actual unique scenes and replay at selected and completed horizons.

Source sampling, realized S0-hard membership and five-noise evaluation cohorts
are different objects. Preserve that distinction and never add segment uniques.
"""
from vp_common_v2 import *

def main():
    import numpy as np
    data=read(ROOT/'manifests/DATA.json');allowed=np.asarray([x['global_index'] for x in data['real']],np.int64)
    hard=np.asarray([data['real'][i]['global_index'] for i in data['hard_offsets']],np.int64)
    experiments=[f'S{i}' for i in range(226,244)]
    for path in sorted((ROOT/'resources/conditional_models').glob('*_ACTIVATED.json')):
        exp=read(path)['experiment']
        if exp not in experiments:experiments.append(exp)
    summaries=[]
    def describe(parts):
        values=np.concatenate(parts);ids=values[:,0];origins=values[:,1];unique,counts=np.unique(ids,return_counts=True)
        assert np.isin(ids,allowed).all() and np.isin(origins,[0,1]).all() and np.isin(ids[origins==1],hard).all()
        return dict(exposures=len(values),unique_scenes=len(unique),repeated_exposures=len(values)-len(unique),
            scenes_seen_more_than_once=int((counts>1).sum()),source_NAT=int((origins==0).sum()),source_HARD=int((origins==1).sum()),
            unique_NAT_source_scenes=len(np.unique(ids[origins==0])),unique_HARD_source_scenes=len(np.unique(ids[origins==1])),
            actual_S0_hard_exposures=int(np.isin(ids,hard).sum()),unique_actual_S0_hard_scenes=int(np.isin(unique,hard).sum()),
            natural_source_may_also_be_S0_hard=True,original_training_pool_coverage=len(unique)/len(allowed))
    for exp in experiments:
        accepted=read(ROOT/'acceptance'/f'{exp}_FULL_V1.json');selection=read(ROOT/'selection'/exp/'BEST_TUNE.json')
        assert accepted['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL' and selection['status']=='COMPLETE_TUNE_SELECTED'
        parts=[];selected=[];sources=[];matched=[];cfg=read(ROOT/'configs'/f'{exp}.json')
        for point in selection['rows']:
            s=point['segment'];p=ROOT/'runs'/exp/'formal'/f'segment{s:02d}/COMPLETE.json';d=read(p);local=[]
            assert d['world']==16 and not d['engineering_only']
            for rank in range(16):
                exposure=d['rank_statistics'][rank]['exposure_file'];assert sha(exposure['path'])==exposure['sha256']
                value=np.load(exposure['path']);assert value.shape==(cfg['segment_steps']*cfg['global_batch']//16,2)
                parts.append(value);local.append(value)
                if s<=selection['best']['segment']:selected.append(value)
            sources.append(ref(p))
            parent_path=ROOT/'runs'/cfg.get('conditional_parent','not_conditional')/'formal'/f'segment{s:02d}/COMPLETE.json'
            if cfg.get('conditional_parent') and parent_path.exists():
                parent=read(parent_path)
                for rank,value in enumerate(local):assert np.array_equal(value,np.load(parent['rank_statistics'][rank]['exposure_file']['path']))
                matched.append(dict(segment=s,parent=ref(ROOT/'runs'/cfg['conditional_parent']/'formal'/f'segment{s:02d}/COMPLETE.json'),all_rank_exposure_streams_exactly_equal=True))
        summaries.append(dict(experiment=exp,sampling=cfg['sampling'],selected_segment=selection['best']['segment'],
            completed_course=describe(parts),selected_weight_history=describe(selected),sources=sources,conditional_parent_matches=matched,unmatched_extra_continuation_segments=[p['segment'] for p in selection['rows'] if cfg.get('conditional_parent') and p['segment'] not in {x['segment'] for x in matched}]))
    save(ROOT/'analysis/VLM_SAMPLING_COVERAGE_V2.json',dict(status='PASS_ACTUAL_SOURCE_EXPOSURE_AND_UNIQUE_COVERAGE',rows=summaries,
        total_original_TRAIN_scenes=len(allowed),original_S0_hard_pool=len(hard),
        selected_weight_exposure_is_not_full_completed_budget=True,segment_unique_counts_not_added=True,
        actual_training_hard_membership_not_five_noise_evaluation_groups=True,time=stamp()))
    print('VLM_ACTUAL_SAMPLING_COVERAGE_ACCEPTED',len(summaries),flush=True)

if __name__=='__main__':main()
