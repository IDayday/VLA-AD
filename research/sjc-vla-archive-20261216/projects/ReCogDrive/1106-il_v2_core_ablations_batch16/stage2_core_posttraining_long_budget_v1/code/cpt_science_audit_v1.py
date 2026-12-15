"""Independent complete-course, data exposure, selected final population audit.

Writes a science-only receipt. It cannot release nodes or assert report delivery.
"""
from cpt_common_v1 import *
import math


def run():
    import numpy as np
    cfgs={e:read(ROOT/'configs'/(e+'.json')) for e in ['S248','S249','S250','S251']}
    rows=[]
    initial_heads=[]
    data=read(ROOT/'manifests/DATA_V1.json')
    hard_indices={data['real'][i]['global_index'] for i in data['hard_offsets']}
    for exp,cfg in cfgs.items():
        early=read(ROOT/'acceptance'/(exp+'_EARLY_FORMAL_CONTENT_V1.json'))
        init=read(early['initialization']['path'])
        assert init['inherited_updates']==0 and init['parent'] is None
        assert init['original_IL']==ref(IL/'resources/MODEL.json')
        assert init['manifest']['trainable_parameters']==(1344669827 if cfg['kind']=='SFT' else 34329219)
        initial_heads.append(init['manifest']['original_head_digest'])
        selected=read(ROOT/'analysis'/exp/'SELECTED_V1.json')
        end=selected['finished_budget_epochs']
        assert end in ((20,30) if cfg['kind']=='SFT' else (10,))
        expected=([335,670] if cfg['kind']=='GRPO' else [])+[1341*j for j in range(1,end+1)]
        assert [r['update'] for r in selected['complete_curve']]==expected
        prev=0
        counts=dict(exposures=0,hard_origin=0,hard_membership=0,AMP_skipped_attempts=0)
        peaks=[]
        unique_indices=set()
        for update in expected:
            train_path=ROOT/'runs'/exp/'formal'/f'U{update:08d}_COMPLETE.json'
            training=read(train_path)
            assert training['world']==16 and not training['engineering_only']
            assert training['completed_updates']==update
            assert prev<=training['initial_updates']<update
            # A resumed chunk may include a previously checkpointed prefix: inspect
            # successful attempt exposure separately instead of inventing lost data.
            assert training['actual_updates']==update-training['initial_updates']
            assert Path(training['weights']['path']).is_file()
            finals=training['rank_statistics']
            assert len(finals)==16 and {v['rank'] for v in finals}==set(range(16))
            exposure=0
            for final in finals:
                values=np.load(final['exposure_file']['path'])
                assert values.shape==(final['exposures'],3)
                unique_indices.update(int(i) for i in np.unique(values[:,0]))
                assert np.isin(values[:,1:],[0,1]).all()
                assert int(values[:,1].sum())==final['hard_origin']
                assert int(np.isin(values[:,0],list(hard_indices)).sum())==final['hard_actual']
                assert final['effective_updates']==training['actual_updates']
                exposure+=len(values)
                for key,field in [('hard_origin','hard_origin'),('hard_membership','hard_actual'),('AMP_skipped_attempts','AMP_skipped_attempts')]:
                    counts[key]+=final[field]
                peaks.append(final['peak_GiB'])
            assert exposure==training['actual_updates']*64
            counts['exposures']+=exposure
            # Current campaign has no lost training attempt. If that changes,
            # demand an explicit completed-prefix exposure recovery receipt.
            if training['initial_updates']!=prev:
                proof=ROOT/'acceptance/recovered_exposures'/exp/f'U{update:08d}.json'
                d=read(proof)
                assert d['status']=='PASS_RESTORED_PREFIX_EXPOSURE_IDENTITIES'
                assert d['updates']==training['initial_updates']-prev
                counts['exposures']+=d['exposures']
                counts['hard_origin']+=d['hard_origin']
                counts['hard_membership']+=d['hard_membership']
            prev=update
            evaluation=read(ROOT/'evaluation'/exp/f'U{update:08d}'/'TUNE/COMPLETE.json')
            values=np.load(evaluation['result']['path'])
            assert values.shape==(17475,5) and np.isfinite(values).all()
            assert abs(values.mean()-evaluation['ePDMS'])<1e-10
            assert evaluation['exact_actual_policy_joint_EC'] and evaluation['full_population']
        counts['unique_scenes_in_successful_attempts']=len(unique_indices)
        assert prev==end*1341 and counts['exposures']==end*1341*64
        assert counts['hard_origin']==(counts['exposures']//2 if cfg['sampling']=='H50' else 0)
        assert selected['chosen']['update'] in expected
        outcome=read(ROOT/'analysis'/exp/'OUTCOMES_V1.json')
        for row,n in zip(outcome['rows'],[85813,17475,12146]):
            assert row['scenes']==n
            source=read(row['result']['path'])
            values=np.load(source['result']['path'])
            assert values.shape==(n,5) and np.isfinite(values).all()
            assert abs(values.mean()-row['ePDMS'])<1e-10
            assert source['update']==selected['chosen']['update']
        rows.append(dict(experiment=exp,kind=cfg['kind'],sampling=cfg['sampling'],completed_epochs=end,
             completed_updates=prev,exposures=counts,selected=selected['chosen'],peak_GiB=max(peaks),
             selection=ref(ROOT/'analysis'/exp/'SELECTED_V1.json'),outcomes=ref(ROOT/'analysis'/exp/'OUTCOMES_V1.json'),
             costs=ref(ROOT/'analysis'/exp/'COSTS_V1.json')))
    assert len(set(initial_heads))==1
    e0=read(ROOT/'evaluation/S249/U00000000/TEST/COMPLETE.json')
    assert e0['scenes']==12146 and abs(e0['ePDMS']-86.30030967784087)<1e-10
    save(ROOT/'acceptance/SCIENCE_COMPLETE_V1.json',dict(status='PASS_CPT_ALL_FOUR_COMPLETE_NATIVE_COURSES_AND_FULL_RESULTS',time=stamp(),rows=rows,
         official_original_IL_initialization=True,original_IL=ref(IL/'resources/MODEL.json'),data=ref(ROOT/'acceptance/ASSET_DATA_IDENTITY_V1.json'),
         full_curves_complete_and_TEST_not_used_for_selection=True,source_native_objectives_audited=True,
         not_final_report_or_resource_release_authorization=True))
    print('CPT_FOUR_COMPLETE_COURSES_SCIENCE_AUDIT_PASS',flush=True)


if __name__=='__main__':
    run()
