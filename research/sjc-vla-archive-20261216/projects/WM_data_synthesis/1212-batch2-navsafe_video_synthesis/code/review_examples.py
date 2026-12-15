"""Select a reproducible visual audit across classes, places and asset combinations."""

import argparse
from collections import defaultdict
from itertools import zip_longest
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw

from camera import HISTORY_INDICES, input_rgb
from geometry import save_json
from prepare_inputs import TASK


def select(cases, per_category):
    rng=random.Random(1212)
    groups=defaultdict(lambda:defaultdict(list))
    for case in cases:
        variants=case.get('appearance_variants',{})
        signature=(case['map'],tuple(sorted(variants.get(actor['id'],actor['ref']) for actor in case['actors'])),
                   case['event']['road_feature'],case['event'].get('observed_phase',''))
        groups[case['event']['kind']][signature].append(case)
    for group in groups.values():
        rows=[group[key] for key in sorted(group)]
        for subset in rows:
            rng.shuffle(subset)
        # Begin with examples from distinct contexts. Low clearance examples
        # remain covered by the retained overall risk list.
        rng.shuffle(rows)
        ordered=[case for batch in zip_longest(*rows) for case in batch if case]
        high_risk=min(ordered,key=lambda case:case['selected']['min_edit_margin_m'])
        yield high_risk
        yield from [x for x in ordered if x['sample_id']!=high_risk['sample_id']][:max(0,per_category-1)]


def preview(case, render, destination):
    key=case['sample_id']
    captures=[]
    for view in sorted((TASK/'data/staged'/key).glob('CAM_*.json')):
        data=json.loads(view.read_text())
        if not data['objects']:
            continue
        source=render/f'{key}--{view.stem}'
        if not source.is_dir():
            raise FileNotFoundError(source)
        captures.append((view.stem,data,source))
    width,height=224,126
    sheet=Image.new('RGB',(width*len(HISTORY_INDICES),3*(height+21)*len(captures)),'#13262f')
    draw=ImageDraw.Draw(sheet)
    for r,(camera,frame,source) in enumerate(captures):
        for i,t in enumerate(HISTORY_INDICES):
            origin=input_rgb(frame['files'][t])
            with Image.open(source/f'{t:02}.png') as file:
                result=file.convert('RGB')
            left=i*width
            top=r*3*(height+21)
            for j,(title,image) in enumerate((('source',origin),('edited',result))):
                position=top+j*(height+21)
                timestamp=(frame['capture_us'][t]-case['t0_us'])/1e6
                draw.text((left+5,position+3),f'{camera} {timestamp:+.2f}s {title}',fill='white')
                sheet.paste(image.resize((width,height),Image.Resampling.LANCZOS),(left,position+21))
            boxes=[b[t] for b in frame['projection_xyxy'] if b[t][2]>b[t][0]]
            if boxes:
                crop=(max(0,min(b[0] for b in boxes)-12),max(0,min(b[1] for b in boxes)-12),
                      min(result.width,max(b[2] for b in boxes)+12),min(result.height,max(b[3] for b in boxes)+12))
                detail=result.crop(crop)
                detail.thumbnail((width,height),Image.Resampling.LANCZOS)
                sheet.paste(detail,(left+(width-detail.width)//2,top+2*(height+21)+21))
    path=destination/f'{key}.jpg'; sheet.save(path,quality=91)
    return dict(sample_id=key,category=case['event']['kind'],source_log=case['log'],map=case['map'],
                cameras=[camera for camera,_,_ in captures],montage=str(path),status='AWAITING_VISUAL_REVIEW')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',type=Path)
    parser.add_argument('render',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--per-category',type=int,default=1)
    args=parser.parse_args()
    cases=json.loads(args.cases.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    audit=[preview(case,args.render,args.output) for case in select(cases,args.per_category)]
    save_json(args.output/'manifest.json',audit)
    print(f'REVIEW {len(audit)} sample comparisons',flush=True)


if __name__=='__main__':
    main()
