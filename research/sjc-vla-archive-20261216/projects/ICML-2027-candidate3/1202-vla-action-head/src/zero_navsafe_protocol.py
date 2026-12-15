"""Track official NavSafe v0.2 data, renderer requirements and frozen policies."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from zero_hug_protocol import IL_NATIVE, IL_ORIGINAL, IL_SHA256, TASK, VLM, assert_file, check_model, deploy_sources, digest, fingerprint, local, model_spec, read, write

DATA = Path('/mnt/data/NavSafe')
ZHANG = Path('/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation')
SOURCE = TASK/'cache/zero_navsafe-official'
INDEX = SOURCE/'dataset-inventory.json'
TREE = SOURCE/'navsafe-tree.bin'
RECIPE_AUDIT = TASK/'evidence/zero_navsafe/recipe-audit.json'
RELEASE = '84dbc86e48b47461703e41d4eb91da926deb25e4'
REVISION = '6d9abd26e1d2e35e363d8d0d539984908e000d1a'
RENDERER_VERSION = '26.04'
HARMONIZER_NAME = 'harmonizer_nontemporal.pt'
SEEDS = (0,1,1024)
POLICIES = ('il_base','action_head')
NODE = 'dlcapsaa397jh5ti-master-0'
FORMAL_ARGS = {'controller':'lqr','execution_mode':'controller','sim_hz':10,'ego_replay_frames':8,'replan_rate':5,
               'route_time_limit_s':120,'eval_frames':1200,'camera_scale':1.0,'terminate_on_collision':True,
               'traffic_mode':'semi_reactive plus official recipe selection','edits':'auto','render_backend':'nurec_grpc'}


def roster(verify_sizes):
    index = read(INDEX)
    if index['revision'] != REVISION or len(index['files']) != 6687:
        raise ValueError('Unexpected frozen release inventory')
    files = {line['path']:line['size'] for line in index['files']}
    if len(files)!=6687 or sum(files.values())!=index['total_bytes']:
        raise ValueError('Duplicate or truncated source inventory')
    tokens = sorted({p.split('/')[1] for p in files if p.startswith('full_test/') and p.endswith('/manifest.json')})
    if len(tokens)!=280 or set(tokens)!={p.name for p in (DATA/'full_test').iterdir() if p.is_dir()}:
        raise ValueError('Expected exactly the 280 published scenario bundles')
    if verify_sizes:
        for name,size in files.items():
            if (DATA/name).stat().st_size!=size:
                raise FileNotFoundError(f'File size differs from the official inventory: {DATA/name}')
    return tokens, files


def identity_of_snapshot():
    if not SOURCE.is_dir():
        raise FileNotFoundError(f'Extract the read-only upstream Git tag {RELEASE} into {SOURCE}')
    # Git's object list proves both stored evaluator and recipes are inherited.
    stream = TREE.read_bytes()
    result = hashlib.sha256()
    count = 0
    for row in stream.split(b'\0'):
        if not row:
            continue
        key, raw_path = row.split(b'\t',1)
        mode,typ,oid = key.decode().split()
        path = SOURCE/os.fsdecode(raw_path)
        if typ!='blob' or mode not in ('100644','100755'):
            continue
        data = path.read_bytes()
        active = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        if active!=oid:
            raise ValueError(f'Upstream NavSafe source diverged from the v0.2.0 Git tag: {path}')
        result.update(row+b'\0')
        count += 1
    if count<500:
        raise ValueError('Partial official evaluator snapshot')
    return {'commit':RELEASE,'git_tree_fingerprint':result.hexdigest(),'source_files':count}


def archived_baseline(tokens):
    result_path = ZHANG/'dlc_deployment/final_summary.json'
    rows_path = ZHANG/'dlc_deployment/final_paired_scenes.csv'
    final = read(result_path)['policies']['il-base']
    with rows_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    return {'experimental_ppu_only':final,'zhangt_scope':'280 scenes on single historical seed with experimental renderer',
            'summary':fingerprint(result_path),'detail':fingerprint(rows_path),'detail_rows':len(rows),
            'benchmark_reference':{'scope':'official leaderboard v0.2.0, 280 scenes and 3 seeds',
                'IL_DS':49.77,'IL_DS_sample_std':.76,'IL_SR_pct':31.07,'IL_SR_sample_std':.94,
                'URL':'https://navsafe-vail.github.io/#leaderboard'}}


def source_paths():
    return [*(TASK/'src'/name for name in ('zero_navsafe_protocol.py','zero_navsafe_adapter.py','zero_navsafe_run.py',
               'zero_navsafe_actor.py','zero_navsafe_python.sh','zero_hug_actor.py','zero_hug_protocol.py','vlm_prefix.py','action_head.py','tracking_geometry.py')),
            INDEX,TREE,RECIPE_AUDIT,SOURCE/'navsafe/benchmark/eval/run_bundle_eval.sh',
            SOURCE/'navsafe/benchmark/eval/run_full_benchmark.sh',SOURCE/'navsafe/policy/sensor/recogdrive.py',
            SOURCE/'navsafe/modelzoo/navsim/vla_server/recogdrive_server.py',IL_NATIVE/'COMPLETE.json']


def prepare(model,output):
    tokens,_ = roster(verify_sizes=True)
    paths = {str(p):digest(p) for p in set(source_paths()+deploy_sources())}
    il = read(IL_NATIVE/'COMPLETE.json')['weights']
    assert_file(il)
    upstream = fingerprint(IL_ORIGINAL)
    if upstream['sha256']!=IL_SHA256:
        raise ValueError('Unexpected published IL weights')
    frozen = {'status':'FROZEN_ZERO_SHOT_NAVSAFE_V0_2_0','protocol':FORMAL_ARGS,'data_revision':REVISION,'tokens':tokens,
              'seeds':list(SEEDS),'policies':list(POLICIES),'source':identity_of_snapshot(),'hashes':paths,
              'model':model_spec(model),'native_il':il,'published_il':upstream,'vlm_sha256':digest(VLM/'model.safetensors')}
    write(output,frozen,immutable=True)


def check_plan(plan):
    tokens,_ = roster(verify_sizes=False)
    if (plan['status']!='FROZEN_ZERO_SHOT_NAVSAFE_V0_2_0' or plan['tokens']!=tokens or tuple(plan['seeds'])!=SEEDS or
        tuple(plan['policies'])!=POLICIES or plan['protocol']!=FORMAL_ARGS or plan['source']!=identity_of_snapshot()):
        raise ValueError('Wrong NavSafe v0.2 protocol or evaluation population')
    check_model(plan['model'])
    for name in ('native_il','published_il'):
        assert_file(plan[name])
    for name, checksum in plan['hashes'].items():
        if digest(name)!=checksum:
            raise ValueError(f'Frozen artifact differs: {name}')
    if digest(VLM/'model.safetensors')!=plan['vlm_sha256']:
        raise ValueError('Frozen VLM changed')


def endpoints(spec, lanes):
    """Bind one verified, caller-owned lane per mutable official renderer endpoint."""
    data = read(spec)
    if (data.get('backend')!='official_nurec_grpc' or data.get('nre_release')!=RENDERER_VERSION or
        data.get('dataset_revision')!=REVISION or data.get('dataset_absolute_root')!=str(DATA) or
        data.get('harmonizer')!=HARMONIZER_NAME or data.get('editing_actors') is not True):
        raise ValueError('Formal sweep requires NRE 26.04 with official edited actors, matching absolute paths and active harmonizer')
    provenance = data.get('qualification_receipt')
    if provenance is not None:
        assert_file(provenance)
    choices = data['endpoints']
    if len(choices)!=lanes:
        raise ValueError(f'Expected {lanes} isolated NuRec server endpoints, one per evaluation process')
    addresses = []
    for choice in choices:
        name,port = choice['host'],choice['port']
        if not isinstance(name,str) or not name or not isinstance(port,int) or not 1<=port<=65535:
            raise ValueError('Every renderer must have a valid caller-supplied host and port')
        addresses.append((name,port))
    if len(set(addresses))!=lanes:
        raise ValueError('Multiple official evaluations would mutate the same renderer')
    return addresses


def static(output):
    write(INDEX,read(ZHANG/'official_download_inventory.json'),immutable=True)
    stream = subprocess.check_output(['git','-C',str(ZHANG/'NavSafe-infty'),'ls-tree','-r','-z',RELEASE,'navsafe'])
    if TREE.exists() and TREE.read_bytes()!=stream:
        raise ValueError('Existing official Git tree manifest changed')
    if not TREE.exists():
        TREE.write_bytes(stream)
    tokens,files = roster(verify_sizes=True)
    count = dict(Counter(path.split('/',1)[0] for path in files))
    hello_path = Path(f'/mnt/workspace/compute-pool/pools/main/nodes/{NODE}/HELLO.json')
    live_path = hello_path.with_name('LIVE.json')
    hello = read(hello_path)
    live = {}
    for attempt in range(5):
        try:
            live = read(live_path)
            break
        except OSError:
            time.sleep(.1*2**attempt)
    dsw = {'PPU_device_nodes':[x.name for x in Path('/dev').glob('alixpu_ppu*')],
           'NVIDIA_device_nodes':[x.name for x in Path('/dev').glob('nvidia[0-9]*')]}
    image = subprocess.run(['docker','image','inspect','nvcr.io/nvidia/nre/nre-ga:26.04','--format','{{.Id}}'],
                           capture_output=True,text=True,timeout=5)
    dsw['local_nre_container_present'] = image.returncode==0
    log_ids = {read(DATA/'full_test'/t/'manifest.json')['log'] for t in tokens}
    training = {}
    for split in ('TRAIN','TUNE','TEST'):
        rows = read(TASK/'cache/vlm-manifests'/f'{split}.json')['rows']
        training[split]={'exact_token_overlap':len({r['token'] for r in rows}&set(tokens)),
                         'source_log_overlap':len({r['log_name'] for r in rows}&log_ids)}
    result = {'status':'STATIC_NAVSAFE_ASSET_AND_PROTOCOL_AUDIT', 'source':identity_of_snapshot(),
              'dataset':{'files_by_directory':count,'bytes':sum(files.values()),'tokens':tokens,
                         'revision':REVISION,'source_logs':len(log_ids), 'navsim_overlap':training,
                         'verification':'filesystem presence and byte lengths of the inventory; every scene manifest opened'},
              'dsw':dsw,'bound_node':{'name':NODE,'devices':len(hello['devices']),'device_names':sorted(set(hello['gpu_names'])),
                                    'snapshot_time':hello['time'],'live_time':live.get('time'),'source':str(hello_path)},
              'baseline':archived_baseline(tokens),'protocol':FORMAL_ARGS,'seeds':list(SEEDS),
              'official_renderer_status':'no matching caller-owned NRE 26.04 + actor editing + harmonizer service verified',
              'official_script_budget_note':'released shell quotes roughly 10 min per full episode and ~3 min renderer startup; current 16-lane/DSW throughput unknown'}
    write(output,result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd',required=True)
    s = sub.add_parser('static');s.add_argument('--output',type=Path,required=True)
    f = sub.add_parser('freeze');f.add_argument('--output',type=Path,required=True);f.add_argument('--model',type=Path,required=True)
    args = p.parse_args()
    if args.cmd=='static':
        static(args.output)
    else:
        prepare(args.model,args.output)
