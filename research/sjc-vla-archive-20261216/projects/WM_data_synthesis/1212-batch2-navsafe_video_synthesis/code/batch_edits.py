"""Prepare pool argv locally, or collect completed episode renders and build the nCoC index."""

import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from anchor_reference import use_anchor
from camera import sha
from geometry import save_json
from prepare_inputs import TASK
from render_episode import condition_vehicles, freeze, verify_camera
from render_node import balance


def read(path):
    return json.loads(path.read_text())


def episodes(preflight):
    cameras = defaultdict(list)
    seen = set()
    split = read(preflight/'anchor-split/anchor-plan.json')
    anchors = split['anchor_cameras']
    for line in (preflight/'camera-edits.jsonl').open():
        row = json.loads(line)
        condition_vehicles(row)
        key, camera = row['sample_id'].split('--')
        if row['sample_id'] in seen:
            raise ValueError('Repeated camera in preflight')
        cameras[key].append(row)
        seen.add(row['sample_id'])
    if set(cameras) != set(anchors) or len(seen) != split['anchor_camera_edits'] + split['dependent_camera_edits']:
        raise ValueError('Input and cross-view plans differ')
    for key, group in cameras.items():
        available = {row['sample_id'].split('--')[1]: {obj['track_id'] for obj in row['objects']} for row in group}
        if (set(anchors[key])!=set().union(*available.values()) or
                any(track not in available.get(cam,set()) for track,cam in anchors[key].items())):
            raise ValueError(f'Anchor camera missing its own target in {key}')
        yield dict(sample_id=key, cameras=group, anchor_cameras=anchors[key])


def smoke_episodes(rows, cases):
    """Exercise the requested category set in 32 edits, two per card."""
    groups = defaultdict(lambda: defaultdict(list))
    for i, (row, case) in enumerate(zip(rows, cases, strict=True)):
        groups[case['event']['kind']][len(row['cameras'])].append(i)
    if len(groups) not in (20,28):
        raise ValueError('The batch smoke test needs the full base or expanded category set')

    # Prefer the two-view path on multi-actor templates, then use score order.
    required = {code for code, counts in groups.items() if not counts[1]}
    eligible = [code for code, counts in groups.items() if counts[2] and code not in required]
    eligible.sort(key=lambda code: not any(len(cases[i]['actors'])>1 for i in groups[code][2]))
    n_double=32-len(groups)
    if len(groups)==28:
        sensitive=('C-4','I-3','V-5','I-2','V-3')
        eligible.sort(key=lambda c:sensitive.index(c) if c in sensitive else len(sensitive))
    if len(required)>n_double or len(required)+len(eligible)<n_double:
        raise ValueError('Unable to cover all categories with 32 cameras')
    double = required | set(eligible[:n_double-len(required)])

    def priority(i):
        actors = cases[i]['actors']
        refs = {a['ref'] for a in actors}
        both = {'car_1','car_2'} <= refs
        shared = min(len(camera['objects']) for camera in rows[i]['cameras'])
        variation=any('variant' in obj for camera in rows[i]['cameras'] for obj in camera['objects'])
        return both, shared, len(actors), variation, 'alternative' in cases[i]

    result = []
    for width in (2, 1):
        for code, choices in groups.items():
            if width == (2 if code in double else 1):
                if not choices[width]:
                    raise ValueError(f'Missing {width}-camera smoke choice for {code}')
                result.append(rows[max(choices[width], key=priority)])
    if [sum(len(row['cameras']) for row in shard) for shard in balance(result,16)] != [2]*16:
        raise ValueError('Unequal smoke workload')
    return result


def prepare(args):
    preflight = args.preflight.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.nodes < 1 or args.steps < 1:
        raise ValueError('Expected positive node count and denoising steps')
    rows = list(episodes(preflight))
    source = preflight/'scenes-for-training.json'
    cases = read(source)
    if [row['sample_id'] for row in rows] != [case['sample_id'] for case in cases]:
        raise ValueError('Episode IDs or ordering differ from prepared training labels')
    if args.smoke:
        if args.nodes != 1:
            raise ValueError('The smoke test uses one 16-card node')
        rows = smoke_episodes(rows, cases)
    if len(rows) < 16 * args.nodes:
        raise ValueError('Every card must receive at least one episode')
    per_node = balance(rows, args.nodes)
    commands = []
    for index, group in enumerate(per_node):
        name = f'node-{index:03d}'
        manifest = root/f'{name}.jsonl'
        freeze(manifest,group)
        digest = sha(manifest)
        run = root/name
        worker = ['bash','code/run.sh','render_node',str(manifest),str(run),'--episodes',
                  '--expected-sha256',digest,'--seed',str(args.seed),'--steps',str(args.steps)]
        identifier = f'wm2-{args.group}-{index:03d}-{digest[:10]}-s{args.steps}-{args.seed}'
        command = ['/mnt/workspace/compute-pool/bin/pool','submit','--id',identifier,'--group',f'wm2-{args.group}',
                   '--gpus','16','--cpus',str(args.cpus),'--mem-gb',str(args.memory_gb),'--priority','1',
                   '--label','accelerator=ppu','--cwd',str(TASK),'--require-path',str(manifest),
                   '--require-path','/mnt/data/nuplan-full/unzip',
                   '--require-path','/mnt/data_and_weight/WM_Group/taoweirun_workspace/Weight/Wan2.1-VACE-14B']
        for script in ('render_node.py','render_shard.py','render_episode.py','anchor_reference.py',
                       '../../1211-batch1-edge_six_view_synthesis/code/run_vace.py'):
            command.extend(['--code',str((TASK/'code'/script).resolve())])
        loads = [sum(len(row['cameras']) for row in rank) for rank in balance(group,16)]
        commands.append(dict(manifest=str(manifest), sha256=digest, run=str(run), episodes=len(group),
                             cameras=sum(loads), rank_loads=loads, worker_argv=worker, pool_argv=command+['--',*worker]))
    plan = dict(status='LOCAL_PREVIEW',submitted=False,steps=args.steps,seed=args.seed,smoke=args.smoke,
                preflight=str(preflight),source_sha256=sha(source),episodes=len(rows),
                cameras=sum(node['cameras'] for node in commands),nodes=commands)
    path = root/'plan.json'
    if path.exists() and read(path)!=plan:
        raise ValueError('Existing plan differs, select a fresh output directory')
    save_json(path,plan)
    print('LOCAL_PREVIEW',plan['episodes'],plan['cameras'],[node['rank_loads'] for node in commands])


def check_episode(episode, run, plan):
    key = episode['sample_id']
    work = run/'episodes'/key
    proof = read(work/'complete.json')
    if (proof['status'] != 'PASS' or proof['sample_id'] != key or proof['steps'] != plan['steps']
            or proof['seed'] != plan['seed'] or set(proof['cameras']) != {r['sample_id'] for r in episode['cameras']}):
        raise ValueError(f'Different render contract: {key}')
    expected = defaultdict(list)
    for row in deepcopy(episode['cameras']):
        camera = row['sample_id'].split('--')[1]
        primary = camera in episode['anchor_cameras'].values()
        if not primary:
            for obj in row['objects']:
                crop = proof['references'].get(obj['track_id'])
                if crop is not None:
                    if sha(Path(crop['reference_path'])) != crop['reference_sha256']:
                        raise ValueError(f'Anchor crop changed for {key}')
                    use_anchor(obj,crop)
        expected['anchors' if primary else 'siblings'].append(row)
    for kind, rows in expected.items():
        digest = sha256(''.join(json.dumps(row,sort_keys=True)+'\n' for row in rows).encode()).hexdigest()
        if sha(work/f'{kind}.jsonl') != digest:
            raise ValueError(f'Unexpected per-camera input for {key}')
        for row in rows:
            camera = row['sample_id']
            verify_camera(run/'rendered',camera,digest,plan['seed'],plan['steps'])
            receipt = run/'rendered'/f'{camera}.json'
            if sha(receipt) != proof['cameras'][camera]['receipt_sha256']:
                raise ValueError(f'Changed render receipt for {camera}')
    return proof['fallback']


def collect(args):
    plan = read(args.plan)
    root = args.plan.resolve().parent
    source = Path(plan['preflight'])/'scenes-for-training.json'
    if sha(source) != plan['source_sha256']:
        raise ValueError('Training labels changed after freeze')
    consolidated = root/'collected'
    consolidated.mkdir(exist_ok=True)
    ready, pending, fallback = set(), set(), []
    variants=defaultdict(dict)
    for node in plan['nodes']:
        manifest = Path(node['manifest'])
        if sha(manifest) != node['sha256']:
            raise ValueError(f'Changed manifest: {manifest}')
        run = Path(node['run'])
        for line in manifest.open():
            episode = json.loads(line)
            key = episode['sample_id']
            if key in ready or key in pending:
                raise ValueError(f'Repeated episode: {key}')
            for camera in episode['cameras']:
                for obj in camera['objects']:
                    if 'variant' in obj:
                        prior=variants[key].setdefault(obj['track_id'],obj['variant'])
                        if prior!=obj['variant']:
                            raise ValueError(f'Reference changed across cameras: {key}')
            if not (run/'episodes'/key/'complete.json').is_file():
                pending.add(key)
                continue
            fallback.extend(check_episode(episode,run,plan))
            for row in episode['cameras']:
                for suffix in ('', '.json', '.mp4'):
                    src = run/'rendered'/(row['sample_id']+suffix)
                    dest = consolidated/src.name
                    if not dest.is_symlink():
                        dest.symlink_to(src)
                    if dest.resolve(strict=True) != src.resolve(strict=True):
                        raise ValueError(f'Unexpected output target for {src}')
            ready.add(key)
    if len(ready)+len(pending)!=plan['episodes']:
        raise ValueError('Plan cardinality mismatch')
    save_json(root/'collection.json',dict(status='PARTIAL' if pending else 'PASS', ready=sorted(ready),
                                         pending=sorted(pending),fallback=fallback))
    print(f'RENDERED {len(ready)}/{plan["episodes"]} episodes, {len(fallback)} reference fallbacks')
    if pending and args.package:
        raise RuntimeError(f'{len(pending)} episodes need rendering before assembly')
    if not args.package:
        return
    selection = [row for row in read(source) if row['sample_id'] in ready]
    for row in selection:
        if row['sample_id'] in variants:
            row['appearance_variants']=variants[row['sample_id']]
    if len(selection) != len(ready):
        raise ValueError('Missing training labels')
    labels = root/'labels.json'
    save_json(labels,selection)
    subprocess.run(['bash','code/run.sh','build_training',str(labels),str(consolidated),str(root/'train'),
                    '--workers',str(args.workers)],cwd=TASK,check=True)
    index = root/'train/index'
    if read(index/'assembly.json')['status'] != 'PASS':
        raise RuntimeError(f'Review assembly rejects in {index}')
    subprocess.run(['bash','code/run.sh','verify_index',str(index),str(root/'loader.json'),
                    '--workers',str(args.workers)],cwd=TASK,check=True)
    subprocess.run(['bash','code/run.sh','review_examples',str(labels),str(consolidated),
                    str(root/'review'),'--per-category','1'],cwd=TASK,check=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action',required=True)
    p = sub.add_parser('prepare')
    p.add_argument('preflight',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--nodes',type=int,required=True)
    p.add_argument('--group',required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--cpus',type=int,default=48)
    p.add_argument('--memory-gb',type=int,default=384)
    p.add_argument('--steps',type=int,default=30)
    p.add_argument('--seed',type=int,default=1212)
    c = sub.add_parser('collect')
    c.add_argument('plan',type=Path)
    c.add_argument('--package',action='store_true')
    c.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args)
    else:
        collect(args)


if __name__ == '__main__':
    main()
