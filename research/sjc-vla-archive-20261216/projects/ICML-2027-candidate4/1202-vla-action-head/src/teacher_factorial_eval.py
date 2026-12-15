"""Freeze and evaluate the native-observation side of the teacher factorial study."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from features_data import TASK
from qwen_isolated_final import (SOURCE_FILES, checkpoint, cohort_projection, frozen as front_frozen,
                                 infer_proof, native_tools, observations, read, sha, staged, store)
from qwen_isolated_final_report import contrast
from teacher_factorial import CONTROLS, RESOURCE, bound, locked, verify


FAMILY = 'native_teacher_factorial'
ROOT = TASK/'runtime/teacher_factorial_final'
FRONT = TASK/'runtime/extra_teacher_final_v1'
RESULTS = TASK/'results/native-teacher-factorial'
SEEDS = (270781,270782,270783)
SOURCE = (*SOURCE_FILES, 'teacher_factorial_eval.py')


def freeze():
    verify(False)
    binding_path, binding, training = bound(False)
    fit = read(training/'matched-exposure.json')
    front_fit = TASK/'runtime/extra_teacher_full_students/matched-exposure.json'
    front = read(front_fit)
    if (front['seed_signatures'] != fit['seed_signatures'] or fit['TUNE_opened'] or front['TUNE_opened']
            or len(fit['checkpoints']) != 16 or int(fit['representative_seed']) != SEEDS[0]):
        raise ValueError('Observations must be the only change between the matched teacher studies')
    dest = ROOT/'freeze'
    if dest.exists():
        frozen()
        return
    roster = []
    with staged(dest) as stage:
        for trial in binding['trials']:
            name = trial['name']
            original = training/name/'weights.pt'
            digest = fit['checkpoints'][name]
            provenance = checkpoint(original, digest, 26000)
            if provenance != read(training/name/'complete.json')['identity'] or provenance['resource'] != RESOURCE:
                raise ValueError(f'Changed native teacher checkpoint {name}')
            file = stage/(name+'.pt')
            shutil.copyfile(original, file)
            if sha(file) != digest:
                raise ValueError('Failed to bind the retained weight bytes')
            file.chmod(0o400)
            roster.append({'name':name, 'seed':trial['seed'], 'arm':trial['teacher']+'/'+trial['mode'],
                           'checkpoint':str(dest/file.name), 'sha256':digest})
        store(stage/'models.json', roster)
        store(stage/'complete.json', {'family':FAMILY, 'status':'frozen_before_native_test', 'resource':RESOURCE,
              'all_heads':16, 'factorial_heads':12, 'imitation_controls':4, 'primary':'v1-rank-s1',
              'representative_seed':SEEDS[0], 'contract_sha256':locked(), 'control_contract_sha256':sha(CONTROLS),
              'data_sha256':sha(binding_path), 'native_training_sha256':sha(training/'matched-exposure.json'),
              'front_exposure_sha256':sha(front_fit), 'equal_scene_action_exposures':True,
              'TUNE_opened':False, 'weight_roster_sha256':sha(stage/'models.json'),
              'source_sha256':{n:sha(TASK/'src'/n) for n in SOURCE}})


def frozen():
    d = ROOT/'freeze'
    receipt = read(d/'complete.json')
    models = read(d/'models.json')
    expected = {f'{teacher}-{loss}-s{s}' for teacher in ('v1','static') for loss in ('rank','single')
                for s in range(1,4)} | {f'v1-distill-s{s}' for s in range(1,4)} | {'static-distill-s1'}
    if (receipt['family'] != FAMILY or receipt['contract_sha256'] != locked()
            or receipt['control_contract_sha256'] != sha(CONTROLS) or receipt['TUNE_opened']
            or receipt['primary'] != 'v1-rank-s1' or receipt['weight_roster_sha256'] != sha(d/'models.json')
            or {m['name'] for m in models} != expected or len(models) != len(expected)
            or receipt['source_sha256'] != {n:sha(TASK/'src'/n) for n in SOURCE}):
        raise ValueError('The frozen native-teacher roster or source changed')
    for m in models:
        if Path(m['checkpoint']) != d/(m['name']+'.pt') or sha(m['checkpoint']) != m['sha256']:
            raise ValueError('Changed retained model')
    return models, receipt, {FAMILY:sha(d/'complete.json')}


def infer(split, devices):
    models, _, freeze_sha = frozen()
    if devices != 16 or torch.cuda.device_count() != devices:
        raise ValueError('Formal inference uses the physical 16-card allocation')
    dest = ROOT/'inference'/split
    if dest.exists():
        infer_proof(ROOT, FAMILY, split, models, freeze_sha)
        return
    payload, cohort, official_sha = cohort_projection(split)
    with staged(dest) as stage:
        binding = stage/'scoring-cohort.json'
        binding.write_bytes(payload)
        corpus, tokens, rep = observations('native', split, binding, cohort)
        roster = stage/'models.json'
        store(roster, [{'name':m['name'], 'checkpoint':m['checkpoint']} for m in models])
        plans = stage/'plans'
        subprocess.run([sys.executable, '-B', str(TASK/'src/infer_policies.py'), '--corpus', str(corpus),
                        '--split', split, '--models', str(roster), '--out', str(plans), '--devices',str(devices),
                        '--batch','256'], cwd=TASK, check=True)
        envelopes = {}
        with native_tools(binding) as (ev, _, __):
            for m in models:
                name = m['name']
                f = plans/name/(split+'-plans.json')
                proof = read(f.parent/'complete.json')
                digest = sha(f)
                if (proof['state_sha256'],proof['predictions_sha256'],proof['count']) != (m['sha256'],digest,len(tokens)):
                    raise ValueError('Native teacher inference did not preserve weight or population')
                ev.resource_table(f,tokens)
                envelopes[name] = {'path':str(dest/'plans'/name/f.name), 'sha256':digest,
                                   'state_sha256':m['sha256'], 'count':len(tokens)}
        store(stage/'complete.json', {'status':'inferred_observation_only', 'family':FAMILY, 'split':split,
              'groups':freeze_sha, 'scenes':len(tokens), 'binding_sha256':sha(binding),
              'official_source_binding_sha256':official_sha, 'representation':rep,
              'inference_source_sha256':sha(TASK/'src/infer_policies.py'), 'models':envelopes})


def score(protocol, workers):
    models, _, freeze_sha = frozen()
    split = 'NAVHARD' if protocol == 'navhard' else 'TEST'
    binding, forecasts = infer_proof(ROOT, FAMILY, split, models, freeze_sha)
    destination = ROOT/'scores'/protocol
    if destination.exists():
        with native_tools(binding) as (_, __, audit):
            audit.scoring_data(ROOT,protocol,models,freeze_sha)
        return
    with staged(destination) as stage, native_tools(binding) as (ev, native, _):
        options = SimpleNamespace(protocol=protocol, split=split, output=stage/'native', smoke=False, panel=None,
                                  verify_scenes=4, workers=workers,
                                  predictions=[f"{name}={v['path']}" for name,v in forecasts.items()])
        native.evaluate_exact(options)
        evidence = native.check_output(options.output,protocol,split,sorted(ev.world_binding(split)),forecasts,smoke=False)
        store(stage/'complete.json', {'status':'official_qwen_frozen_full','family':FAMILY,**evidence,
              'groups_freeze':freeze_sha, 'inference_receipt_sha256':sha(ROOT/'inference'/split/'complete.json'),
              'predictions':forecasts})


def report():
    native_models, native_d, native_sha = frozen()
    front_models, _, front_sha = front_frozen(FRONT, 'extra')
    summary = {}
    with staged(RESULTS) as dest:
        for protocol in ('v1','v2','navhard'):
            split = 'NAVHARD' if protocol == 'navhard' else 'TEST'
            binding, _ = infer_proof(ROOT,FAMILY,split,native_models,native_sha)
            front_binding, _ = infer_proof(FRONT,'extra',split,front_models,front_sha)
            if sha(binding) != sha(front_binding):
                raise ValueError('Sensor families must be scored on identical official scenarios')
            with native_tools(binding) as (_, __, audit):
                front_scores, f, units, blocks = audit.scoring_data(FRONT,protocol,front_models,front_sha)
                native_scores, n, nu, nb = audit.scoring_data(ROOT,protocol,native_models,native_sha)
                if not np.array_equal(nu,units) or not np.array_equal(nb,blocks):
                    raise ValueError('Group order or recording differs across the crossed design')
                effects = {}
                arrays = {}
                for mode in ('rank','single'):
                    teacher = [f'v1-{mode}-s{k}' for k in (1,2,3)]
                    static = [f'static-{mode}-s{k}' for k in (1,2,3)]
                    delta_native = np.stack([n[a]-n[b] for a,b in zip(teacher,static)])
                    delta_front = np.stack([f[a]-f[b] for a,b in zip(teacher,static)])
                    for key,values in [('native_teacher_gain',delta_native),('front_teacher_gain',delta_front),
                                       ('teacher_by_observation',delta_native-delta_front)]:
                        tag = mode+'__'+key
                        arrays[tag] = values
                        effects[tag] = {'paired_seed_mean':contrast(audit.stat_unit,values.mean(0),blocks,protocol),
                                        'each_seed':[contrast(audit.stat_unit,row,blocks,protocol) for row in values]}
                for comp in ('single','distill'):
                    diff = np.stack([n[f'v1-rank-s{k}']-n[f'v1-{comp}-s{k}'] for k in (1,2,3)])
                    tag = 'native_v1_rank_minus_'+comp
                    arrays[tag] = diff
                    effects[tag] = {'paired_seed_mean':contrast(audit.stat_unit,diff.mean(0),blocks,protocol),
                                    'each_seed':[contrast(audit.stat_unit,row,blocks,protocol) for row in diff]}
                file = dest/(protocol+'.npz')
                np.savez_compressed(file, units=units,recordings=blocks,**arrays)
                summary[protocol] = {'front':front_scores, 'native':native_scores, 'effects':effects,
                                     'arrays_sha256':sha(file)}
        store(dest/'complete.json',{'status':'accepted_matched_input_teacher_factorial','contract_sha256':locked(),
              'primary':'rank__teacher_by_observation on NAVTEST v1','native_nominee':native_d['primary'],
              'native_freeze':native_sha,'front_freeze':front_sha, 'protocols':summary,
              'selection':'fixed source-training seed 270781 with declared TRAIN-only teacher eligibility'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest='command', required=True)
    s.add_parser('freeze')
    s.add_parser('report')
    f = s.add_parser('infer')
    f.add_argument('--split', choices=('TEST','NAVHARD'), required=True)
    f.add_argument('--devices', type=int, default=16)
    m = s.add_parser('score')
    m.add_argument('--protocol', choices=('v1','v2','navhard'), required=True)
    m.add_argument('--workers', type=int, default=32)
    a = p.parse_args()
    if a.command == 'freeze':
        freeze()
    elif a.command == 'infer':
        infer(a.split,a.devices)
    elif a.command == 'score':
        score(a.protocol,a.workers)
    else:
        report()
