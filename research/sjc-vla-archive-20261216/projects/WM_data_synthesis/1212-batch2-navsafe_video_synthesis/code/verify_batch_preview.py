"""Read both frozen edit plans and check the pool CLI offline, without submitting."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from batch_edits import episodes, read
from camera import sha
from geometry import save_json
from prepare_inputs import TASK
from render_node import balance
from source_spacing import case_spacing


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=None)
def reference_info(name):
    with Image.open(name) as image:
        size=image.size
        image.verify()
    return sha(Path(name)),size


def verify_assets(camera):
    dims=(camera['num_frames'],camera['height'],camera['width'])
    require(dims==(57,480,832) and camera['fps']==8,'Wrong camera format')
    for obj in camera['objects']:
        digest,(w,h)=reference_info(obj['reference_path'])
        require(digest==obj['reference_sha256'],'Unexpected reference image')
        l,t,r,b=obj.get('reference_crop_xyxy',(0,0,w,h))
        require(0<=l<r<=w and 0<=t<b<=h,'Invalid reference crop')
        mask=Path(obj['mask']['path'])
        with np.load(mask,allow_pickle=False) as data:
            valid=data['valid']
            packed=data['packed']
            require(str(data['track_id'].item())==obj['track_id'] and tuple(data['shape'])==dims
                    and valid.shape==(57,) and valid.any() and packed.shape==(57,480,104)
                    and np.array_equal(packed.any(axis=(1,2)),valid),f'Invalid actor mask {mask}')
    return len(camera['objects'])


def verify_group(path, expected, labels, prepared, smoke, cli):
    import json
    plan=read(path)
    require(plan['status']=='LOCAL_PREVIEW' and plan['submitted'] is False and plan['smoke']==smoke,
            'Incorrect preview state')
    require(Path(plan['preflight'])==prepared and plan['source_sha256']==sha(prepared/'scenes-for-training.json'),
            'Wrong preflight or changed trajectory labels')
    ids=set()
    loads=[]
    for node in plan['nodes']:
        args=cli.parse_args(node['pool_argv'][1:])
        worker=node['worker_argv']
        require(args.action=='submit' and args.gpus==16 and args.priority==1 and
                Path(args.cwd).samefile(TASK) and args.command==['--',*worker],
                'Pool arguments do not describe the planned worker')
        manifest=Path(node['manifest'])
        require(sha(manifest)==node['sha256'] and
                worker==['bash','code/run.sh','render_node',str(manifest),node['run'],'--episodes',
                         '--expected-sha256',node['sha256'],'--seed',str(plan['seed']),'--steps',str(plan['steps'])],
                'Worker arguments or manifest digest changed')
        with manifest.open() as stream:
            rows=[json.loads(line) for line in stream]
        ranks=balance(rows,16)
        rank_loads=[sum(len(row['cameras']) for row in rank) for rank in ranks]
        require(node['episodes']==len(rows) and node['rank_loads']==rank_loads and
                sum(rank_loads)==node['cameras'] and min(rank_loads)>0,'Incorrect rank totals')
        loads+=rank_loads
        for rank in ranks:
            for row in rank:
                key=row['sample_id']
                require(key not in ids and expected.get(key)==row,f'Duplicate or altered episode {key}')
                ids.add(key)
    require(plan['episodes']==len(ids) and sum(loads)==plan['cameras'],'Incorrect plan totals')
    counts=Counter(labels[key]['event']['kind'] for key in ids)
    if smoke:
        require(loads==[2]*16 and set(counts)=={r['event']['kind'] for r in labels.values()}
                and set(counts.values())=={1},'Incomplete smoke coverage')
    else:
        require(ids==set(labels),'Missing full-batch assignments')
    return dict(plan=str(path),episodes=len(ids),cameras=sum(loads),categories=len(counts),
                nodes=len(plan['nodes']),cameras_per_rank=loads,steps=plan['steps'],seed=plan['seed'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('ready',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,'/mnt/workspace/compute-pool')
    from poollib.cli import parser as pool_parser
    cli=pool_parser()
    ready=read(args.ready)
    stage=Path(ready['preflight'])
    prepared=stage/'combined'
    audit=read(stage/'visibility.json')
    source=read(stage/'source-acceptance.json')
    summary=read(prepared/'preflight.json')
    size=ready['scenes']
    require(size in (6000,7000),'Incomplete cohort')
    require(ready['status']=='INPUTS_VERIFIED' and not ready['dlc_submitted'] and
            read(stage/'stage-verified.json')['status']==source['status']==summary['status']=='PASS'
            and audit['checked']==size and not audit['failures'],'Incomplete staging checks')
    rows=read(prepared/'scenes-for-training.json')
    if size==7000:
        from verify_extension import verify
        verify(prepared,rows)
    labels={row['sample_id']:row for row in rows}
    rejected=set((TASK/'records/rejected-source-tokens.txt').read_text().split())
    require(not any(r['token'] in rejected for r in rows),'Visually rejected source was reallocated')
    counts=Counter(row['event']['kind'] for row in rows)
    ranking='navsafe-ranking-7000.json' if size==7000 else 'navsafe-ranking.json'
    required={r['category']:r['planned_samples'] for r in read(TASK/'inputs'/ranking)['ranking']
              if r['planned_samples']}
    require(size==len(rows)==len(labels)==len({r['token'] for r in rows}) and
            counts==required==summary['by_category']==ready['by_category'],'Quota or source mismatch')
    gaps=case_spacing(rows)
    require(len(gaps)==source['pairs_under_4s'] and (not gaps or source['min_training_exposure_gap_us']>0),
            'Training exposure spacing mismatch')
    expected={row['sample_id']:row for row in episodes(prepared)}
    results={key:verify_group(Path(ready[key]),expected,labels,prepared,key=='smoke',cli)
             for key in ('smoke','batch')}
    require(results['batch']['cameras']==summary['conditions']==ready['cameras'],'Incorrect camera total')
    cameras=[cam for episode in expected.values() for cam in episode['cameras']]
    with ThreadPoolExecutor(max_workers=4) as pool:
        masks=sum(pool.map(verify_assets,cameras))
    split=read(prepared/'anchor-split/anchor-plan.json')
    selected=read(Path(ready['selection']).with_suffix('.summary.json'))
    save_json(args.output,dict(status='OFFLINE_INPUTS_PASS',submitted=False,ready=str(args.ready.resolve()),
        by_category=counts,unique_source_decisions=len(labels),sources=summary['sources'],cities=summary['cities'],
        sessions=len({r['session'] for r in rows}),excluded_sessions=source['forbidden_sessions'],
        masks_checked=masks,references_checked=reference_info.cache_info().currsize,
        four_second_primary=selected['primary_samples'],two_second_fill=selected['cross_category_backfill_samples'],
        pairs_under_4s=len(gaps),min_training_exposure_gap_us=source['min_training_exposure_gap_us'],
        inferred_routes=len(source['inferred_route_scenes']),anchor_cameras=split['anchor_camera_edits'],
        dependent_cameras=split['dependent_camera_edits'],
        cameras_per_episode=Counter(len(row['cameras']) for row in expected.values()),**results))
    print('OFFLINE_INPUTS_PASS',len(labels),ready['cameras'])


if __name__=='__main__':
    main()
