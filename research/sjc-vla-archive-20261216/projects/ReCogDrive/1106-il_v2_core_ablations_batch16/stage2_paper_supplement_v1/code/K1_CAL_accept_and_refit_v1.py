"""TRAIN-heldout selection per capacity; refit the selected recipe on all pairs."""
from pathlib import Path
import argparse
import concurrent.futures
import multiprocessing
import pickle
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent


def select():
    library_path=ROOT/'libraries/S203_INNER_CAL/COMPLETE.json';library=read(library_path)
    manifest=read(ROOT/'S203_K1/SOURCE_MANIFEST.json')
    folder=B16/'feedback/S2/S203_INNER_CAL/K12/formal'
    markers=[read(folder/f'workers/rank{rank:03d}/COMPLETE.json') for rank in range(64)]
    assert sum(row['scenes'] for row in markers)==2048
    assert len({row['physical_device'] for row in markers})==16
    assert all(row['K']==12 for row in markers)
    value=np.zeros(12);absolute=np.zeros(12);seen=set();per_case=[]
    for case in manifest['CAL_cases']:
        path=folder/'cases'/case['token']/'COMPLETE.json';record=read(path)
        assert record['index']==case['global_index'] and record['population']=='TRAIN'
        assert record['library']==ref(library_path) and record['index'] not in seen
        seen.add(record['index']);arrays=np.load(record['arrays']['path'])
        assert arrays['trajectories'].shape==(1,13,5,8,3)
        assert arrays['conditional_marginal'].shape==(1,13,5)
        marginal=arrays['conditional_marginal'][0,1:].mean(1)
        own=arrays['conditional_own'][0,1:].mean(1)
        assert np.isfinite(marginal).all() and np.isfinite(own).all()
        value+=case['natural_weight']*marginal;absolute+=case['natural_weight']*own
        per_case.append(marginal);arrays.close()
    assert len(seen)==2048
    rows=[dict(row,weighted_population_marginal=float(value[j]),weighted_conditional_own=float(absolute[j]))
          for j,row in enumerate(library['candidates'])]
    selected=[]
    for width in [256,512]:
        candidates=[row for row in rows if row['width']==width]
        assert len(candidates)==6
        selected.append(max(candidates,key=lambda row:(row['weighted_population_marginal'],-row['updates'],-row['seed'])))
    target=ROOT/'S203_K1/CAL_SELECTION_V1.json'
    save(target,dict(status='FROZEN_S203_MLP_RECIPES_BY_HELD_TRAIN_G_FEEDBACK',
        library=ref(library_path),source_manifest=ref(ROOT/'S203_K1/SOURCE_MANIFEST.json'),
        candidates=rows,selected=selected,scenes=2048,noises=5,
        natural_weight_sum=sum(row['natural_weight'] for row in manifest['CAL_cases']),
        criterion=manifest['CAL_rule'],no_TUNE_or_TEST_selection=True,
        only_initialization_and_update_count_selected_per_width=True,
        not_an_ordinary_model_performance=True))
    print('K1_RECIPES_FROZEN_BY_HELD_TRAIN',selected,flush=True)


def refit():
    import s203_K1_fit_v1 as fitting
    selection_path=ROOT/'S203_K1/CAL_SELECTION_V1.json';selection=read(selection_path)
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn')) as executor:
        futures=[executor.submit(fitting.fit,row['width'],row['seed'],'ALLTRAIN',row['updates'])
                 for row in selection['selected']]
        for future in futures:future.result()
    manifest=read(ROOT/'S203_K1/SOURCE_MANIFEST.json')
    states=pickle.loads(Path(manifest['artifact']['path']).read_bytes());source=states['ALLTRAIN']
    operators=[];rows=[]
    for row in selection['selected']:
        checkpoint=ROOT/f'S203_K1/fit/ALLTRAIN/MLP_W{row["width"]}_S{row["seed"]}/U{row["updates"]:05d}/COMPLETE.json'
        receipt=read(checkpoint);assert receipt['stage']=='ALLTRAIN' and receipt['pairs']==2386
        saved=pickle.loads(Path(receipt['artifact']['path']).read_bytes())
        for dose in [1.,1.5,2.]:
            rows.append(dict(slot=len(rows)+1,width=row['width'],seed=row['seed'],updates=row['updates'],
                             dose=dose,checkpoint=ref(checkpoint)))
            operators.append(dict(snapshot=saved,lambda_fixed=dose,source=ref(checkpoint)))
    folder=ROOT/'libraries/S203_ALLTRAIN_PACK6';folder.mkdir(parents=True,exist_ok=False)
    with (folder/'CONDITIONAL.pkl').open('xb') as stream:
        pickle.dump(dict(basis=source['basis'],center=source['center'],D0=source['D0'],operators=operators),stream,protocol=5)
    np.savez(folder/'PLACEHOLDER.npz',delta=np.zeros((7,384),np.float32))
    save(folder/'COMPLETE.json',dict(status='FROZEN_B16_S2_CONDITIONAL_LIBRARY',branch='S2',
        variant='S203_ALLTRAIN_PACK6',kind='S203_CONDITIONAL_MLP',K=6,dose=1.,
        artifact=ref(folder/'PLACEHOLDER.npz'),conditional_operator_payload=ref(folder/'CONDITIONAL.pkl'),
        candidates=rows,CAL_selection=ref(selection_path),source_manifest=ref(ROOT/'S203_K1/SOURCE_MANIFEST.json'),
        no_TUNE_or_TEST_fitting=True,
        pack_only_for_shared_G_feedback=True,
        requires_six_separate_Base_plus_one_candidate_workflows=True,
        not_a_deployed_six_expert_library=True))
    save(ROOT/'resources/S203_ALLTRAIN_REFIT_COMPLETE_V1.json',dict(
        status='COMPLETE_S203_BOTH_CAPACITY_ALLTRAIN_REFITS',selection=ref(selection_path),
        library=ref(folder/'COMPLETE.json'),same_2386_source_pairs_as_main=True))
    print('K1_ALLTRAIN_TWO_CAPACITIES_REFITTED_SIX_DOSES_PACKED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['select','refit']);a=p.parse_args()
    select() if a.action=='select' else refit()
