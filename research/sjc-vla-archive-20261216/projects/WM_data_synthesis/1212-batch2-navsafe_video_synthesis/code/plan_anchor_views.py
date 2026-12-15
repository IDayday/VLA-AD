"""Split calibrated camera edits into anchor views and dependent views."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from anchor_reference import unobstructed_regions
from geometry import save_json
from prepare_inputs import TASK


def split_episode(episode,rows):
    root=TASK/'data/staged'/episode
    case=json.loads((root/'case.json').read_text())
    tracks={actor['id']:i for i,actor in enumerate(case['actors'])}
    strengths={}
    for camera,row in rows.items():
        view=json.loads((root/f'{camera}.json').read_text())
        boxes=np.asarray(view['projection_xyxy'])
        strengths[camera]={obj['track_id']:int(max((area for _,area,_ in unobstructed_regions(boxes,tracks[obj['track_id']])),
                                                  default=0)) for obj in row['objects']}
    left=set(tracks)
    assigned={}
    while left:
        def strength(camera):
            areas=[area for key,area in strengths[camera].items() if key in left]
            return sum(area>0 for area in areas),sum(areas),len(areas),camera=='CAM_F0'

        camera=max(rows,key=strength)
        covered={key for key,area in strengths[camera].items() if key in left and area>0}
        if not covered:
            covered=left&set(strengths[camera])
        if not covered:
            raise ValueError(f'A camera manifest omits inserted tracks in {episode}')
        for track in sorted(covered):
            assigned[track]=camera
        left-=covered
    return assigned


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(dict)
    for line in args.manifest.open():
        row=json.loads(line)
        key,camera=row['sample_id'].split('--')
        if camera in groups[key]:
            raise ValueError(f'Duplicate camera edit for {key}')
        groups[key][camera]=row
    if not groups:
        raise ValueError('No camera edits in manifest')
    first=[]; dependent=[]; anchors={}
    with ThreadPoolExecutor(max_workers=6) as executor:
        assignments=executor.map(split_episode,groups.keys(),groups.values())
        for (key,rows),selected in zip(groups.items(),assignments,strict=True):
            anchors[key]=selected
            active=set(selected.values())
            for camera,row in rows.items():
                (first if camera in active else dependent).append(row)
    for name,group in [('anchors',first),('siblings',dependent)]:
        pending=root/f'{name}.tmp'
        pending.write_text(''.join(json.dumps(row)+'\n' for row in group))
        pending.replace(root/f'{name}.jsonl')
    save_json(root/'anchor-plan.json',dict(status='READY_TO_REVIEW',episodes=len(groups),
        anchor_camera_edits=len(first),dependent_camera_edits=len(dependent),anchor_cameras=anchors,
        manifest=str(args.manifest.resolve()),queue_submitted=False))
    print(f'{len(first)} anchor edits, {len(dependent)} dependent edits',flush=True)


if __name__=='__main__':
    main()
