"""Use an edited, unobstructed view as the appearance reference for sibling cameras."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from camera import HEIGHT, HISTORY_INDICES, WIDTH, input_rgb, sha
from geometry import save_json
from prepare_inputs import TASK


def unobstructed_regions(projection,actor):
    for frame in HISTORY_INDICES:
        x0,y0,x1,y1=projection[actor,frame]
        area=(x1-x0)*(y1-y0)
        if area<400 or not (1<x0<x1<WIDTH-1 and 1<y0<y1<HEIGHT-1):
            continue
        regions=projection[:,frame]
        overlap=np.maximum(0,np.minimum(x1,regions[:,2])-np.maximum(x0,regions[:,0]))*np.maximum(
            0,np.minimum(y1,regions[:,3])-np.maximum(y0,regions[:,1]))
        overlap[actor]=0
        if overlap.sum()<=.4*area:
            yield frame,area,(x0,y0,x1,y1)


def crop_anchors(case,anchor,render,destination):
    key=case['sample_id']
    view=json.loads((TASK/'data/staged'/key/f'{anchor}.json').read_text())
    projection=np.asarray(view['projection_xyxy'])
    rendered=render/f'{key}--{anchor}'
    receipt=json.loads((render/f'{key}--{anchor}.json').read_text())
    if receipt['sample_id']!=rendered.name or receipt['video_sha256']!=sha(rendered.with_suffix('.mp4')):
        raise ValueError(f'Invalid anchor video for {key}')
    result={}
    for j,actor in enumerate(case['actors']):
        choices=[]
        for frame,area,(x0,y0,x1,y1) in unobstructed_regions(projection,j):
            with Image.open(rendered/f'{frame:02}.png') as im:
                image=im.convert('RGB')
            original=np.asarray(input_rgb(view['files'][frame]),dtype=np.int16)
            rgb=np.asarray(image,dtype=np.int16)
            difference=float(np.abs(rgb[y0:y1,x0:x1]-original[y0:y1,x0:x1]).mean())
            if difference>=4.:
                crop=(max(0,x0-5),max(0,y0-5),min(WIDTH,x1+5),min(HEIGHT,y1+5))
                choices.append((area,frame,tuple(map(int,crop)),image))
        if not choices:
            continue
        _,frame,crop,image=max(choices,key=lambda item:(item[0],item[1]))
        photo=destination/f'{key}--{anchor}--{actor["id"]}.png'
        image.crop(crop).save(photo)
        result[actor['id']]=dict(reference_path=str(photo),reference_sha256=sha(photo),
                                frame=frame,crop_xyxy=crop,asset=actor['ref'])
    return result


def use_anchor(obj, prior):
    obj.pop('reference_crop_xyxy',None)
    for field in ('reference_path','reference_sha256'):
        obj[field]=prior[field]
    if prior['asset']=='car_2' and 'variant' not in obj:
        obj['caption']+=' Match the uncovered low-sided pickup cargo bed and cab in the reference.'
    else:
        obj['caption']+=' Match the body style and proportions in the reference.'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',type=Path)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('render',type=Path)
    parser.add_argument('output',type=Path)
    anchors_argument=parser.add_mutually_exclusive_group(required=True)
    anchors_argument.add_argument('--anchor')
    anchors_argument.add_argument('--anchor-plan',type=Path)
    parser.add_argument('--ready-only',action='store_true',help='write camera rows whose anchor videos have finished')
    args=parser.parse_args()
    destination=args.output.resolve().parent/(args.output.stem+'-references')
    destination.mkdir(parents=True,exist_ok=True)
    cases={case['sample_id']:case for case in json.loads(args.cases.read_text())}
    siblings=[json.loads(line) for line in args.manifest.open()]
    if args.anchor_plan:
        selected=json.loads(args.anchor_plan.read_text())['anchor_cameras']
    else:
        selected={key:{actor['id']:args.anchor for actor in case['actors']} for key,case in cases.items()}
    rows=[]
    anchors={}; cropped={}; fallback=[]; pending=[]
    for row in siblings:
        key,camera=row['sample_id'].split('--')
        if camera==args.anchor:
            continue
        required={selected[key][obj['track_id']] for obj in row['objects'] if obj['track_id'] in selected[key]}
        if args.ready_only and any(not (args.render/f'{key}--{anchor}.json').is_file() for anchor in required):
            pending.append(row['sample_id'])
            continue
        for obj in row['objects']:
            actor=obj['track_id']
            anchor=selected[key].get(actor)
            if anchor is not None and (key,anchor) not in cropped:
                cropped[key,anchor]=crop_anchors(cases[key],anchor,args.render.resolve(),destination)
            prior=cropped.get((key,anchor),{}).get(actor)
            if prior is None:
                fallback.append(dict(sample_id=row['sample_id'],track_id=actor))
                continue
            anchors.setdefault(key,{})[actor]=prior
            use_anchor(obj,prior)
        rows.append(row)
    payload=''.join(json.dumps(row)+'\n' for row in rows)
    if args.output.is_file() and args.output.read_text()!=payload:
        raise ValueError(f'Refusing to overwrite an immutable sibling manifest: {args.output}')
    temporary=args.output.with_suffix('.tmp')
    temporary.write_text(payload)
    temporary.replace(args.output)
    save_json(args.output.with_suffix('.summary.json'),dict(
        status='PARTIAL' if pending else 'READY',anchor_camera=args.anchor,crops=anchors,
        source_manifest=str(args.manifest),render_directory=str(args.render),cameras=len(rows),
        pending=pending,fallback=fallback))


if __name__=='__main__':
    main()
