"""Stage a selected corpus while reusing compatible camera and trajectory receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from accept_dataset import check_source_index
from geometry import save_json, session
from prepare_inputs import TASK, render_identity
from source_spacing import case_spacing


def run(script, *arguments):
    subprocess.run(['bash','code/run.sh',script,*map(str,arguments)],cwd=TASK,check=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('selection',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--prior',nargs=2,type=Path,action='append',default=[],
                        metavar=('CAMERA_MANIFEST','TRAJECTORY_MANIFEST'))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--reuse-delta',type=Path,action='append',default=[],
                        help='reuse successful rows from an earlier incomplete staging pass')
    args=parser.parse_args()
    target=args.output.resolve()
    target.mkdir(parents=True,exist_ok=True)
    scenes=json.loads(args.selection.read_text())
    selected={case['sample_id']:case for case in scenes}
    if not scenes or len(selected)!=len(scenes):
        raise ValueError('Expected a nonempty allocation and unique edit identities')
    source=json.loads((TASK/'records/source-inventory.json').read_text())
    forbidden=set().union(*map(set,source['forbidden_sessions'].values()))
    ledger=TASK/'records/rejected-source-tokens.txt'
    rejected=set(ledger.read_text().split()) if ledger.exists() else set()
    if len({row['token'] for row in scenes})!=len(scenes) or any(
            row['session']!=session(row['log']) or row['session'] in forbidden or row['token'] in rejected
            for row in scenes):
        raise ValueError('Ineligible source session or repeated decision')
    case_spacing(scenes)
    check_source_index([dict(scene_token=r['token'],log=r['log'],t0_us=r['t0_us'],
                             source_origin=r['origin'],map=r['map']) for r in scenes])
    existing={}
    plans=[(cameras.resolve(),labels.resolve()) for cameras,labels in args.prior]
    for stage in args.reuse_delta:
        plans.append((stage.resolve()/'new-camera-edits.jsonl',stage.resolve()/'new-scenes-for-training.json'))
    for _,label in plans:
        rejected_ids=set()
        camera_summary=label.parent/'new-camera-edits.summary.json'
        if label.name=='new-scenes-for-training.json' and camera_summary.is_file():
            rejected_ids={row['sample_id'] for row in json.loads(camera_summary.read_text())['rejected']}
        for row in json.loads(label.read_text()):
            key=row['sample_id']
            if key not in selected or key in rejected_ids:
                continue
            if render_identity(row)!=render_identity(selected[key]) or row['event']!=selected[key]['event']:
                raise ValueError(f'An existing receipt describes a different edited scene: {key}')
            existing[key]=row
    delta=[scene for scene in scenes if scene['sample_id'] not in existing]
    if delta:
        delta_cases=target/'new-scenes.json'
        delta_cameras=target/'new-camera-edits.jsonl'
        delta_labels=target/'new-scenes-for-training.json'
        save_json(delta_cases,delta)
        print(f'NEW_PREFLIGHT {len(delta)}/{len(scenes)}',flush=True)
        run('prepare_inputs',delta_cases,delta_cameras,'--workers',args.workers,'--direct-frames')
        failures=json.loads(delta_cameras.with_suffix('.summary.json').read_text())['rejected']
        if failures:
            save_json(target/'rejected.json',failures)
            successful=[scene for scene in delta if scene['sample_id'] not in
                        {entry['sample_id'] for entry in failures}]
            if successful:
                accepted=target/'accepted-scenes.json'
                save_json(accepted,successful)
                run('refine_expert',accepted,delta_labels,'--workers',args.workers)
            raise ValueError(f'Resolve {len(failures)} failed episodes before merging: {target}/rejected.json')
        run('refine_expert',delta_cases,delta_labels,'--workers',args.workers)
        plans.append((delta_cameras,delta_labels))
    combined=target/'combined'
    args_for_merge=[value for cameras,labels in plans for value in ('--cameras',cameras,'--labels',labels)]
    run('merge_preflight',args.selection.resolve(),combined,*args_for_merge)
    if len(scenes)==7000:
        run('extension_appearance',combined)
    run('plan_anchor_views',combined/'camera-edits.jsonl',combined/'anchor-split')
    run('make_render_plan',combined/'anchor-split'/'anchors.jsonl',combined/'anchor-dispatch')
    run('render_node',combined/'camera-edits.jsonl',combined/'unused','--validate-inputs')
    gaps=json.loads((combined/'source-spacing.json').read_text())
    save_json(target/'source-acceptance.json',dict(status='PASS',scenes=len(scenes),
              by_category=Counter(r['event']['kind'] for r in scenes),
              by_source=Counter(r['origin'] for r in scenes),forbidden_sessions=len(forbidden),
              pairs_under_4s=len(gaps),min_training_exposure_gap_us=min(
                  (row['training_exposure_gap_us'] for row in gaps),default=None),
              inferred_route_scenes=[row['sample_id'] for row in scenes if row.get('inferred_roadblock')]))
    save_json(target/'stage-verified.json',dict(status='PASS',scenes=len(scenes),reused=len(existing),
              new=len(delta),preflight=str(combined/'preflight.json'),
              anchors=str(combined/'anchor-dispatch'/'plan.json'),dlc_submitted=False))


if __name__=='__main__':
    main()
