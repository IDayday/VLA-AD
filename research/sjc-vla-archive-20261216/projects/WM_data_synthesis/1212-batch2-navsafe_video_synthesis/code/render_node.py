"""Run one independent packed manifest on a public-pool 16-PPU node."""

import argparse
from fcntl import flock, LOCK_EX, LOCK_NB
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

from geometry import save_json
from camera import sha


TASK=Path(__file__).resolve().parents[1]


def check_camera(row):
    if 'source_frames' in row:
        metadata=Path(row['source_frames'])
        payload=metadata.read_bytes()
        if sha256(payload).hexdigest()!=row['source_frames_sha256']:
            raise ValueError(f'Camera calibration changed: {metadata}')
        frames=json.loads(payload)['files']
        if len(frames)!=row['num_frames']:
            raise ValueError(f'Unexpected source exposure count in {metadata}')
        required=[Path(frames[0]),Path(frames[-1])]
    else:
        required=[Path(row['video'])]
    for obj in row['objects']:
        required.extend([Path(obj['reference_path']),Path(obj['mask']['path'])])
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'{row["sample_id"]} requires {path}')


def preflight(rows):
    with ThreadPoolExecutor(max_workers=6) as executor:
        for _ in executor.map(check_camera, rows):
            pass


def balance(episodes, count):
    """Preserve priority order in each queue and balance expected edited cameras."""
    shards = [[] for _ in range(count)]
    load = [0] * count
    for episode in episodes:
        index = min(range(count),key=load.__getitem__)
        shards[index].append(episode)
        load[index] += len(episode['cameras'])
    return shards


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('run',type=Path)
    parser.add_argument('--steps',type=int,default=30)
    parser.add_argument('--seed',type=int,default=1212)
    parser.add_argument('--episodes',action='store_true')
    parser.add_argument('--expected-sha256')
    parser.add_argument('--validate-inputs',action='store_true',help='check path availability without opening a GPU')
    args=parser.parse_args()
    if args.expected_sha256 and sha(args.manifest)!=args.expected_sha256:
        raise ValueError('Assigned node manifest has changed')
    jobs_input=[json.loads(line) for line in args.manifest.open()]
    rows=jobs_input
    if args.episodes:
        rows=[camera for episode in jobs_input for camera in episode['cameras']]
        if len({episode['sample_id'] for episode in jobs_input})!=len(jobs_input):
            raise ValueError('Duplicate episode on a node')
        for episode in jobs_input:
            if any(not row['sample_id'].startswith(episode['sample_id']+'--') for row in episode['cameras']):
                raise ValueError('Camera belongs to another episode')
    keys=[row['sample_id'] for row in rows]
    if not keys or len(keys)!=len(set(keys)):
        raise ValueError('Expected a nonempty immutable camera manifest')
    preflight(rows)
    if args.validate_inputs:
        print(f'INPUTS_AVAILABLE {len(rows)}',flush=True)
        return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:
        raise ValueError('Expected 16 pool-assigned PPUs')
    args.run.mkdir(parents=True,exist_ok=True)
    lock=(args.run/'.render.lock').open('a')
    flock(lock,LOCK_EX|LOCK_NB)
    destination=args.run/'rendered'
    shards=balance(jobs_input,len(devices)) if args.episodes else [rows[i::len(devices)] for i in range(len(devices))]
    assignments=[]
    for i,device in enumerate(devices):
        shard=shards[i]
        if not shard:
            continue
        manifest=args.run/f'rank-{i:02}.jsonl'
        encoded=''.join(json.dumps(row)+'\n' for row in shard)
        if manifest.exists() and manifest.read_text()!=encoded:
            raise ValueError(f'Rank manifest changed since the initial run: {manifest}')
        if not manifest.exists():
            manifest.write_text(encoded)
        command=['bash','code/run.sh','render_shard',str(manifest.resolve()),str(destination.resolve()),
                 '--steps',str(args.steps),'--seed',str(args.seed)]
        if args.episodes:
            command.append('--episodes')
        assignments.append((command,device,args.run/f'rank-{i:02}.log'))
    jobs=[]
    try:
        for command,device,path in assignments:
            with path.open('a') as log:
                jobs.append(subprocess.Popen(command,cwd=TASK,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),
                                             stdout=log,stderr=log))
    except OSError:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
        for job in jobs:
            job.wait()
        raise
    previous=-1
    while True:
        completed=sum(1 for _ in destination.glob('*.json')) if destination.exists() else 0
        if completed!=previous:
            save_json(args.run/'progress.json',dict(completed=completed,total=len(keys)))
            print(f'CAMERA_EDITS {completed}/{len(keys)}',flush=True)
            if os.environ.get('COMPUTE_POOL_RUN_DIR'):
                subprocess.run(['/mnt/workspace/compute-pool/bin/pool','progress','--phase','vace',
                                '--completed',str(completed),'--total',str(len(keys))],check=False)
            previous=completed
        statuses=[job.poll() for job in jobs]
        if all(status is not None for status in statuses):
            break
        time.sleep(10)
    completed=sum((destination/f'{key}.json').is_file() for key in keys)
    if any(statuses) or completed!=len(keys):
        raise RuntimeError(f'Missing edits or a render process failed: {statuses}')
    if args.episodes and not all((args.run/'episodes'/row['sample_id']/'complete.json').is_file()
                                 for row in jobs_input):
        raise RuntimeError('Missing episode receipt')
    save_json(args.run/'complete.json',dict(status='PASS',completed=completed,cards=len(jobs),steps=args.steps,
                                             seed=args.seed,manifest_sha256=sha(args.manifest)))


if __name__=='__main__':
    main()
