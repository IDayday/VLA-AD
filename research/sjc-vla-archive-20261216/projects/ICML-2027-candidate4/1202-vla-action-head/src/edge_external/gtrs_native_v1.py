"""Score existing GTRS command archives in v1 and bind the eligible deployed actors."""

import argparse
import sys

from gtrs_teacher_adaptive import ACTOR as ALTERNATE_ACTOR, OUTPUT, POLICIES, V2
from gtrs_teacher_native import ACTOR, CONFIGS, NAMES, SOURCE
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from gtrs_teacher_training import FORMAL

MERGED = FORMAL / 'gtrs-eligible-for-navsafe.json'


def score(branch):
    sys.path[:0] = [str(TASK/'src/edge_evening'), str(TASK/'src')]
    import official

    root, folder = (FORMAL, SOURCE) if branch=='first' else (OUTPUT, V2)
    official.ROOT = root
    official.score('TEST','v1')
    export = read(folder/'exports.json')
    old_v2 = read(folder/'v2-verified.json')
    new_v1 = read(folder/'v1-verified.json')
    for receipt in (old_v2,new_v1):
        if receipt['rows']!=12146 or receipt['export_sha256']!=digest(folder/'exports.json') or receipt['scores'].keys()!=export['files'].keys():
            raise ValueError('V1 and v2 must score the same 12,146 frozen commands')
    write(folder/'navtest-v1-v2.json',{'branch':branch,'rows':12146,'v1':new_v1['scores'],'v2':old_v2['scores'],
            'same_commands':export['files'],'native_receipts':{v:digest(folder/(v+'-verified.json')) for v in ('v1','v2')}})


def merge():
    candidates = {}
    for folder, actor, names in ((SOURCE,ACTOR,{NAMES['gtrs']:CONFIGS[NAMES['gtrs']]}), (V2,ALTERNATE_ACTOR,POLICIES)):
        report_path = folder/'navtest-v1-v2.json'
        report = read(report_path)
        if report['rows']!=12146:
            raise ValueError('Incomplete original or alternate GTRS eligibility report')
        for v in ('v1','v2'):
            verify(folder/(v+'-verified.json'), report['native_receipts'][v])
        for name, policy in names.items():
            v1,v2 = [report[v][name] for v in ('v1','v2')]
            verify(folder/(name+'.json'), report['same_commands'][name])
            candidates[name] = {'config':str(policy),'config_sha256':digest(policy),'actor':str(actor),'actor_sha256':digest(actor),
                'navtest_v1':v1,'navtest_v2':v2,'quals_as_A':v1>=94.,'quals_as_B':v2>=92.,'receipt':str(report_path),
                'receipt_sha256':digest(report_path),'forecast_sha256':report['same_commands'][name]}
    possible = [key for key,v in candidates.items() if v['quals_as_A']]
    if possible:
        name = max(possible,key=lambda k:candidates[k]['navtest_v1'])
        role = 'A'
    else:
        possible = [key for key,v in candidates.items() if v['quals_as_B']]
        name = max(possible,key=lambda k:candidates[k]['navtest_v2']) if possible else None
        role = 'B' if name else None
    write(MERGED,{'after_source_readout_attempts':utc(),'attempts':candidates,'selected':name,'role':role,
                   'priority':'Retain eligible source GTRS A by highest complete v1; otherwise highest qualified complete v2.',
                   'training_weight_configurations':1,'full_test_readouts':len(candidates),'navsafe_selection':False})


def export_control():
    arm = NAMES['g2']
    actor = ACTOR
    cfg = CONFIGS[arm]
    native = SOURCE/'v2-verified.json'
    receipt = read(native)
    if receipt['scores'][arm] < 92. or receipt['rows'] != 12146 or read(FORMAL/'frozen-policy.json')['policies'][arm] != digest(cfg):
        raise ValueError('Require the certified complete v2 G2-reference control')
    write(cfg.with_name('hug-entry.json'),{'kind':'custom','method':arm,'plugin':str(actor),'plugin_sha256':digest(actor),
          'weights':str(cfg),'weights_sha256':digest(cfg)})
    write(cfg.with_name('source-control-b.json'),{'role':'B eligibility before any new closed-loop test','name':arm,
          'same_hug_entry_sha256':digest(cfg.with_name('hug-entry.json')),'score_v2':receipt['scores'][arm],'scenes':12146,
          'native_v2_sha256':digest(native),'trained_sha256':digest(FORMAL/'trained/complete.json')})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('first','adaptive','merge','export-control'))
    action = parser.parse_args().action
    if action=='merge':
        merge()
    elif action=='export-control':
        export_control()
    else:
        score(action)
