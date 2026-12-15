"""Run explicitly approved paired NavSafe teams on the fixed 280-scene catalog."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

from navsafe_team_run_scene import atomic, sha

TASK=Path(__file__).resolve().parents[1]
ROOT=TASK/'runtime/navsafe_senior_ppu'
ARMS=('il-base','primary','control')
STATES={'PASS_SCORED_EXPERIMENTAL_PPU','UNSCORABLE_EVENT_NOT_MET'}


def load(p):
    return json.loads(p.read_bytes())


def trace(path):
    protocol=('scenario','frame','seed','rgb_shape','rgb_sha256','history_sha256','status_sha256')
    lines=[json.loads(line) for line in path.read_text().splitlines()]
    if not lines:
        raise ValueError('Empty native input trace')
    handoff=int(load(path.with_name('plan_records.json'))['handoff_frame'])
    before=[{k:r[k] for k in protocol} for r in lines if int(r['frame'])<=handoff]
    if not before or before[-1]['frame']!=handoff:
        raise ValueError('Missing input at first policy-controlled frame')
    return before,len(lines)


def member(args,lane,gpu,row,arm,out):
    dest=out/row['token']/arm
    if dest.exists():
        status=load(dest/'attempt_status.json')
        if status['state'] in STATES and status['token']==row['token'] and status['edited']==row['edited']:
            return status
        raise RuntimeError(f'Use a fresh or explicitly archived attempt directory after a failed scene: {dest}')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,
             NAVSAFE_WORKER_RUNTIME=str(ROOT/'cache'/f'{out.name}-lane{lane:02d}'),
             C4_NAVSAFE_ARM=arm)
    if arm!='il-base':
        env['NAVSAFE_TEAM_CALLBACK']=str(TASK/'src/navsafe_candidate_policy.py')
    command=[str(TASK/'src/navsafe_team_python.sh'),str(TASK/'src/navsafe_team_run_scene.py'),
             row['token'],str(dest),'--policy','il-base' if arm=='il-base' else 'callback',
             '--timeout-s',str(args.timeout_s)]
    proc=subprocess.run(command,env=env,capture_output=True,text=True)
    status_path=dest/'attempt_status.json'
    if not status_path.is_file():
        raise RuntimeError(f'Missing attempt status for {dest}: {proc.stderr[-1600:]}')
    status=load(status_path)
    if (proc.returncode or status['state'] not in STATES or status['token']!=row['token']
            or status['edited']!=row['edited'] or status['scene_manifest_sha256']!=row['manifest_sha256']):
        raise RuntimeError(f'Unaccepted or wrong attempt for {dest}')
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=('il-base','primary'))
    p.add_argument('--devices',type=int,required=True)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--timeout-s',type=int,default=3600)
    p.add_argument('--token',action='append',help='Strict subset for predeclared engineering lanes')
    args=p.parse_args()
    if 'il-base' not in args.arms or len(set(args.arms))!=len(args.arms) or not 0<=args.shard<args.shards:
        p.error('Include the baseline exactly once and declare a valid shard')
    out=args.out.resolve()
    if not out.is_relative_to(ROOT/'runs') or out==ROOT/'runs':
        p.error('Choose an explicit candidate4 private runs directory')
    source=ROOT/'catalog280.json'
    receipt=load(ROOT/'source-provenance.json')
    if sha(source)!=receipt['catalog_sha256']:
        raise ValueError('The historical scene panel changed')
    catalog=load(source)
    rows=catalog['scenes']
    if args.token:
        rows=[r for r in rows if r['token'] in args.token]
        if len(rows)!=len(set(args.token)):
            raise ValueError('Unauthorized or unknown scene')
    # Independently interleave the two scene types across shards, with assignment by token only.
    groups=[sorted((r for r in rows if r['edited']==edit),key=lambda r:r['token'])[args.shard::args.shards] for edit in (False,True)]
    assigned=sorted([*groups[0],*groups[1]],key=lambda r:r['token'])
    if not assigned or not 1<=args.devices<=len(assigned):
        p.error('Need at least one allocated scene per local PPU')
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    roster=gpu.split(',') if gpu else list(map(str,range(args.devices)))
    if len(roster)!=args.devices or len(set(roster))!=len(roster):
        p.error('CUDA_VISIBLE_DEVICES must bind exactly the declared local PPU roster')
    config={'catalog_sha256':sha(source),'scene_tokens':[r['token'] for r in assigned],
            'arms':args.arms,'shard':args.shard,'shards':args.shards,'devices':args.devices}
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'matrix_manifest.json'
    if manifest.exists() and load(manifest)!=config:
        raise ValueError('Do not mix results from different matrix configurations')
    if not manifest.exists():
        atomic(manifest,config)
    start=monotonic()
    def lane(j):
        results=[]
        for row in assigned[j::args.devices]:
            shared=None; report={}
            for arm in args.arms:
                r=member(args,j,roster[j],row,arm,out)
                id0,count=trace(out/row['token']/arm/'policy_inputs.jsonl')
                if shared is not None and shared!=id0:
                    raise ValueError(f'Not the same first policy RGB/history/status for {row["token"]}')
                shared=id0
                report[arm]={k:r.get(k) for k in ('score','state','frames','success','termination','elapsed_s')}
                report[arm]['trace_records']=count
            results.append({'token':row['token'],'edited':row['edited'],'inputs_through_first_controlled_frame':shared,'arms':report})
            print(f'lane {j}: paired {row["token"]}',flush=True)
        return results
    with ThreadPoolExecutor(max_workers=args.devices) as pool:
        rows=[r for stream in pool.map(lane,range(args.devices)) for r in stream]
    atomic(out/'matrix_complete.json',{'status':'PAIRED_EXPERIMENTAL_PPU_COMPLETE','panel':config,
        'matched_inputs_through_first_controlled_frame_every_scene':True,'score_count_per_arm':{a:sum(r['arms'][a]['state'].startswith('PASS_') for r in rows) for a in args.arms},
        'rows':sorted(rows,key=lambda r:r['token']),'wall_seconds':monotonic()-start})


if __name__=='__main__':
    main()
