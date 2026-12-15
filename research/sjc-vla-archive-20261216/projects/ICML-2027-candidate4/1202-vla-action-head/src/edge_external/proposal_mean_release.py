"""Bind the single nominated mean ensemble to full native scores and the real live bridge."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from gtrs_teacher_source import TASK, digest, read, verify, write
from proposal_ensemble_actor import Ensemble, MODES
from proposal_ensemble_eval import ACTOR, LOCK, NAV, ROOT

MODE = MODES[0]
LIVE = TASK/'runtime/edge-external/navsafe/proposal-ensemble-engineering'
FEATURE = LIVE/'dsw-v1/cache/rank-00/proposal-ensemble-live-first.npz'


def release():
    location = ROOT/'policies'/MODE
    capsule = location/'same-actor-proof.json'
    if capsule.exists():
        return
    parity = LIVE/'real-feature-parity.json'
    live = read(parity)
    verify(FEATURE,live['first_raw_feature_dump_sha256'])
    if live['max_abs_repeat_by_arm'][MODE]>.00007 or live['first_actor_frame']!=0:
        raise ValueError('Real live first action has no valid offline same-feature match')
    same = read(NAV/'paired.json')
    if same['scenes']!=12146 or not same['qualification'][MODE]['B_v2']:
        raise ValueError('Mean ensemble did not pass full native NAVTEST v2')
    candidates = read(NAV/'exports.json')
    prediction = NAV/(MODE+'.json')
    verify(prediction,candidates['files'][MODE])
    for version in ('v1','v2'):
        native=NAV/('native-'+version)/'complete.json'
        verify(native,same['source_versions'][version])
        if read(native)['predictions'][MODE]['sha256']!=digest(prediction):
            raise ValueError('Mean ensemble v1/v2 must use the same commands')
    wod = ROOT/'WOD/full-paired.json'
    paired = read(wod)
    if paired['official_waymo_targets']!=479 or MODE not in paired['native_overall']:
        raise ValueError('Mean ensemble needs full original matched official WOD')
    policy = location/'policy.json'
    if read(policy)['freeze_sha256']!=digest(LOCK) or read(policy)['mode']!=MODE:
        raise ValueError('Mean ensemble deployment differs from its parameter lock')
    torch.set_num_threads(6)
    model = Ensemble(LOCK)
    ticks={'single':[],'ensemble':[]}
    with np.load(FEATURE,allow_pickle=False) as raw:
        args = tuple(raw[k] for k in ('z','query','aux'))
        table={'single':model.original,'ensemble':model.automatic}
        with torch.inference_mode():
            for op in table.values():
                op(*args)
            for r in range(40):
                order = ('single','ensemble') if r%2==0 else ('ensemble','single')
                for name in order:
                    start=perf_counter();table[name](*args);ticks[name].append(1e3*(perf_counter()-start))
    latency = location/'real-input-head-latency.json'
    write(latency,{'hardware':'DSW host CPU, six threads, a captured real NavSafe G2 observation, batch one',
                   'feature_sha256':digest(FEATURE),'encoder_included':False,'per_inference_ms':ticks,
                   'median_ms':{k:float(np.median(v)) for k,v in ticks.items()},
                   'p90_ms':{k:float(np.percentile(v,90)) for k,v in ticks.items()}})
    entry=location/'hug-entry.json'
    write(entry,{'kind':'custom','method':MODE,'plugin':str(ACTOR),'plugin_sha256':digest(ACTOR),
                'weights':str(policy),'weights_sha256':digest(policy)})
    write(capsule,{'name':MODE,'role':'B','single_new_closed_loop_panel_candidate':True,'scenes':12146,
         'prediction_sha256':digest(prediction),'prediction_file':str(prediction),
         'v1_native':same['navtest']['v1'][MODE], 'v2_native':same['navtest']['v2'][MODE],
         'waymo':paired['native_overall'][MODE]['paired_with_original_bc']['paired'],
         'realtime':{'path':str(parity),'sha256':digest(parity)},'full_waymo_receipt_sha256':digest(wod),
         'native_receipts':same['source_versions'],'head_latency_sha256':digest(latency),'seed_authority_sha256':digest(LOCK),
         'exact_hug_entry':{'path':str(entry),'sha256':digest(entry)},'weights_sha256':digest(policy)})


if __name__=='__main__':
    release()
