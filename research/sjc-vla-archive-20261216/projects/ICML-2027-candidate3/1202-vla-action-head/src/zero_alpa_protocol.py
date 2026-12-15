"""Bind AlpaSim's frozen 875-scene suite, original IL recipe and policy artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import statistics

from zero_hug_protocol import IL_ORIGINAL, IL_SHA256, TASK, VLM, assert_file, check_model, deploy_sources
from zero_hug_protocol import digest, fingerprint, local, model_spec, read, write

ALPA=Path('/mnt/workspace/Alpamayo')
BASELINE=ALPA/'1121-first-baselines'
FORMAL=BASELINE/'work/formal'
AGGREGATE=BASELINE/'work/aggregation/final-913/campaign-metrics.json'
TEMPLATE=BASELINE/'config/1.5'
COMMON=ALPA/'public/envs/alpasim-common/bin/python'
DRIVER=BASELINE/'work/recogdrive/env/bin/python'
DRIVER_SOURCE=BASELINE/'recogdrive'
QWEN=Path('/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration')
PROFILE=QWEN/'work/alpasim-sdk20'
NATIVE=ALPA/'config/nurec-ppu'
DATA=ALPA/'public/alpasim/data'
CSV=ALPA/'public/manifests/nurec-26.01-eval875.csv'
ASSETS=ALPA/'public/datasets/NuRec-26.01/all-usdzs'
ROUTES=DATA/'nav/v5_anonymized/route_indices.json'
HOODS=DATA/'ego-textures/public_carline_transformed/banks'
STEPS=199
SEEDS=(20261121,20261122,20261123)
POLICIES=('il_base','action_head')
REVISION='ebbb8d5b433bcf072451a55e3d8b86c5ed7a9396'
NODE='dlcapsaa397jh5ti-master-0'
STATIC={'dataset':'NuRec 26.01','renderer':'NuRec 26.10 native PPU, SDK 2.0 build','navigation':'recorded V5',
        'controller':'AlpaSim original config','n_sim_steps':STEPS,'control_timestep_us':100000,
        'force_gt_duration_us':2200000,'camera':'camera_front_wide_120fov',
        'vs_historical':'matched historical protocol, both policies re-run in current identical environment'}


def scenes(verify_assets):
    with CSV.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    ids=[r['clip_id'] for r in rows]
    if len(rows)!=875 or len(set(ids))!=875 or any(r['revision']!=REVISION for r in rows):
        raise ValueError('Published eval875 population or revision changed')
    if verify_assets:
        route=read(ROUTES)
        for row in rows:
            clip,uuid=row['clip_id'],row['uuid']
            path=ASSETS/f'{uuid}.usdz'
            if path.stat().st_size!=int(row['bytes']) or clip.removeprefix('clipgt-') not in route:
                raise ValueError(f'Missing exact-size USDZ or V5 route {clip}')
    return {r['clip_id']:r for r in rows}


def mask_lookup(expected):
    source={}
    plans_used=[]
    for path in sorted(FORMAL.glob('alpa1121-recog-il-*/plan.json')):
        plan=read(path)
        if plan['navigation']!='recorded':
            continue
        plans_used.append(path)
        for clip,hood in plan['hoods'].items():
            if clip in expected:
                if plan['scenes'][clip]!=expected[clip] or source.get(clip,hood)!=hood:
                    raise ValueError(f'Historical fixture inputs disagree for {clip}')
                if not (HOODS/hood['rig_config_id']).is_dir():
                    raise FileNotFoundError(HOODS/hood['rig_config_id'])
                source[clip]=hood
    if source.keys()!=expected.keys():
        raise ValueError('Historic hood metadata does not cover all 875 scenes')
    return source,plans_used


def cases(rows,scope,ranks):
    ids=sorted(rows)
    if scope=='single':
        return [{'clip_id':ids[0],'seed':SEEDS[0]}]
    if scope=='gate':
        return [{'clip_id':ids[i*len(ids)//ranks],'seed':SEEDS[i%3]} for i in range(ranks)]
    return [{'clip_id':clip,'seed':seed} for clip in ids for seed in SEEDS]


def source_files():
    return [CSV,ROUTES,*TEMPLATE.glob('*.yaml'),BASELINE/'work/recogdrive/driver-resolved.yaml',
            NATIVE/'native_services.py',NATIVE/'alpasim_rpc.py',
            QWEN/'bin/nurec-ppu',QWEN/'code/runtime.sh',PROFILE/'public/nurec-26.10/nurec/grpc/serve.py',
            PROFILE/'gsplat-install/gsplat/lib/libgsplat_core.so',
            *(BASELINE/'code'/name for name in ('run_batch.py','campaign.py','aggregate_campaign.py')),
            DRIVER_SOURCE/'recog_model.py',DRIVER_SOURCE/'alpasim_driver/main.py',
            DRIVER_SOURCE/'vendor/model/recogdrive_backbone.py',DRIVER_SOURCE/'vendor/model/recogdrive_agent.py',
            *(TASK/'src'/name for name in ('zero_alpa_protocol.py','zero_alpa_actor.py','zero_alpa_run.py',
                                          'zero_alpa_driver.sh','zero_hug_actor.py','vlm_prefix.py')),
            *deploy_sources()]


def archive(expected):
    historic=read(AGGREGATE)
    if set(historic['paired_clips']['eval875'])!=set(expected):
        raise ValueError('Historical 875 population differs from current manifest')
    receipts={}
    for path in sorted(FORMAL.glob('alpa1121-recog-il-*/output/rank-*/receipts/*.json')):
        row=read(path)
        if row['success'] and row['clip_id'] in expected:
            key=(row['clip_id'],row['seed'])
            if key in receipts:
                raise ValueError(f'Duplicate historical successful IL rollout {key}')
            receipts[key]=row['seconds']
    wanted={(clip,seed) for clip in expected for seed in SEEDS}
    if set(receipts)!=wanted:
        raise ValueError(f'Expected {len(wanted)} historical IL durations, found {len(receipts)}')
    numbers=list(receipts.values())
    return {'source':fingerprint(AGGREGATE),'by_seed':historic['results']['eval875']['recog-il'],
            'rpc':historic['rpc_version_tags']['recog-il'],'historic_rollout_count':len(numbers),
            'runtime_seconds':{'median':statistics.median(numbers),'p90':statistics.quantiles(numbers,n=10)[-1],
                               'max':max(numbers),'sum':sum(numbers)}}


def static(output):
    rows=scenes(verify_assets=True)
    mask,plans=mask_lookup(rows)
    report={'status':'PASS_STATIC_ALPASIM_875','protocol':STATIC,'seeds':list(SEEDS),'rows':len(rows),
            'dataset_revision':REVISION,'asset_bytes':sum(int(r['bytes']) for r in rows.values()),
            'manifest':fingerprint(CSV),'route_indices':fingerprint(ROUTES),'coverage':'USDZ exact sizes and 875 recorded route entries',
            'source_plan_count':len(plans),'hood_banks':len({v['rig_config_id'] for v in mask.values()}),
            'historic_baseline':archive(rows)}
    write(output,report)


def freeze(config,output):
    rows=scenes(verify_assets=True)
    mask,_=mask_lookup(rows)
    base=fingerprint(IL_ORIGINAL)
    if base['sha256']!=IL_SHA256:
        raise ValueError('Unexpected released ReCogDrive IL weights')
    write(output,{'status':'FROZEN_ZERO_SHOT_ALPASIM','model':model_spec(config),'published_il':base,
                  'vlm_sha256':digest(VLM/'model.safetensors'),'protocol':STATIC,'scenes':rows,'hoods':mask,
                  'seeds':list(SEEDS),'source':{str(p):digest(p) for p in source_files()}},immutable=True)


def check_plan(plan):
    if (plan['status']!='FROZEN_ZERO_SHOT_ALPASIM' or plan['protocol']!=STATIC or tuple(plan['seeds'])!=SEEDS
        or plan['scenes']!=scenes(verify_assets=False) or plan['hoods'].keys()!=plan['scenes'].keys()):
        raise ValueError('Expected the frozen 875-clip, 199-step AlpaSim protocol')
    check_model(plan['model'])
    assert_file(plan['published_il'])
    for source,checksum in plan['source'].items():
        if digest(source)!=checksum:
            raise ValueError(f'Mutated frozen AlpaSim source {source}')
    if digest(VLM/'model.safetensors')!=plan['vlm_sha256']:
        raise ValueError('Changed ReCogDrive backbone')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='command',required=True)
    for name in ('static','freeze'):
        g=s.add_parser(name)
        g.add_argument('--output',required=True,type=Path)
        if name=='freeze':
            g.add_argument('--model',required=True,type=Path)
    a=p.parse_args()
    if a.command=='static':
        static(local(a.output))
    else:
        freeze(a.model,local(a.output))
