"""Replay the exact same six-head policies on all accepted Waymo causal features."""

import argparse
from pathlib import Path
import sys

import numpy as np

TASK = Path(__file__).resolve().parents[2]
ROOT = TASK/'runtime/edge-external/proposal-ensemble'
OUT = ROOT/'WOD'
SOURCE = TASK/'runtime/edge-waymo/extensions'
BC = SOURCE/'heads/anchor-bc-mean-joint-a33/dlc'
sys.path.insert(0,str(TASK/'src/edge_waymo'))
import extension_heads as native
from common import FREEZE, RUNTIME, bind, once, read, sha


def infer():
    import torch
    from proposal_ensemble_actor import Ensemble

    torch.set_num_threads(6)
    proof = ROOT/'policy-authority.json'
    modes = read(proof)['policy_sha256']
    data = SOURCE/'dlc/features-complete.json'
    manifest = read(data)
    parity = read(data.with_name('independent-parity.json'))
    if (manifest['status']!='FEATURE_REPLAY_BITWISE_ACCEPTED' or parity['status']!='WOD_REPLAY_COMPLETE_BINARY_PARITY'
            or manifest['freeze_sha256']!=sha(FREEZE) or parity['manifest_sha256']!=sha(data)
            or len(manifest['frames'])!=479 or set(manifest['frames'])!=set(read(FREEZE)['targets'])):
        raise ValueError('Must use all independently verified matched Waymo observations')
    native.ROOT = OUT
    model = Ensemble(ROOT/'frozen-policy.json')
    expected = read(BC/'accepted.json')['predictions']
    if sha(expected['path'])!=expected['sha256']:
        raise ValueError('Changed original single-proposal Waymo BC output')
    baseline = read(expected['path'])['trajectories']
    if set(baseline)!=set(manifest['frames']):
        raise ValueError('Baseline Waymo population differs')
    records={name:{} for name in modes}
    worst=0.
    with torch.inference_mode():
        for key, row in manifest['frames'].items():
            item = row['feature']
            if sha(item['path'])!=item['sha256']:
                raise ValueError(f'Changed Waymo causal tensor {key}')
            with np.load(item['path'],allow_pickle=False) as z:
                visual, query = [torch.from_numpy(z[n]).view(torch.bfloat16)[None] for n in ('z','query')]
                aux=torch.from_numpy(z['aux'])[None]
            values,*_=model.automatic(visual,query,aux)
            observed=values['baseline'][0]
            worst=max(worst,float(np.max(np.abs(observed-np.asarray(baseline[key])))))
            for name in modes:
                arr=values[name][0]
                if arr.shape!=(8,3) or not np.isfinite(arr).all():
                    raise ValueError('Invalid deployed Waymo plan')
                records[name][key]=arr.tolist()
    if worst > .00007:
        raise ValueError(f'Original WOD actor failed source-exact replay: {worst}')
    actor=TASK/'src/edge_external/proposal_ensemble_actor.py'
    for mode, forecasts in records.items():
        cfg=ROOT/'policies'/mode/'policy.json'
        native.freeze(mode,cfg,actor,proof,modes[mode])
        folder=OUT/'heads'/mode
        once(folder/'dlc/predicted.json', {'arm':mode,'freeze':bind(folder/'freeze.json'),
             'paired_feature_manifest':bind(data),'trajectories':forecasts})
    once(OUT/'replay.json',{'shared_original_baseline_absolute_error':worst,'frames':479,'feature_manifest':bind(data),
                          'baseline_waymo_predictions':expected,'compared_strategies':list(modes)})


def score():
    from score_validation import combine, paired_intervals
    native.ROOT=OUT
    old=read(BC/'accepted.json'); baseline=read(old['row_scores']['path'])['rfs']
    if sha(old['row_scores']['path'])!=old['row_scores']['sha256']:
        raise ValueError('Changed original BC official rating data')
    modes=read(OUT/'replay.json')['compared_strategies']
    labels = read(RUNTIME/'labels.json')
    freeze=read(FREEZE)
    paired={}
    for mode in modes:
        native.score(mode,'dlc')
        home=OUT/'heads'/mode/'dlc'
        fresh=read(home/'row-scores.json')['rfs']
        output=read(home/'accepted.json')
        if set(fresh)!=set(baseline) or set(fresh)!=set(freeze['targets']):
            raise ValueError('Wrong official WOD actor coverage')
        comparisons={}
        for split,frames in (('paired',list(fresh)),('complete_history_only',[k for k in fresh if k not in freeze['padding_targets']])):
            categories={}
            for key in frames:
                categories.setdefault(labels[key]['category'],[]).append(key)
            v=paired_intervals({'native-soft-mix':fresh,'original':baseline},categories,True)['original']
            comparisons[split]={'frames':len(frames),'reference':combine(baseline,categories)['rfs_overall'],
                'current':output['results'][split]['rfs_overall'],'RFS_delta':v['main_minus_comparator'],'CI95':v['ci95'],
                'current_ADE4':output['results'][split]['common_4s']['ade_4s_m']}
        paired[mode]={'official_scores':bind(home/'accepted.json'),'paired_with_original_bc':comparisons}
    once(OUT/'full-paired.json',{'native_overall':paired,'feature_manifest':read(OUT/'replay.json')['feature_manifest'],
              'baseline_single_generator':bind(BC/'accepted.json'),'official_waymo_targets':479,'physical_sequences':478})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('infer','score'))
    {'infer':infer,'score':score}[p.parse_args().action]()
