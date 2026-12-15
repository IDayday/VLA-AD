"""Run one persistent VACE editor on one PPU and resume from render receipts."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
import json
from pathlib import Path

import run_vace
from geometry import save_json


def prepare_direct(row):
    import numpy as np
    from PIL import Image, ImageOps
    from camera import input_rgb
    from diffsynth.pipelines.wan_object_edit_data import load_mask, region_from_mask

    scene=Path(row['source_frames'])
    if run_vace.digest(scene)!=row['source_frames_sha256']:
        raise ValueError(f'Calibrated source changed: {scene}')
    files=json.loads(scene.read_text())['files']
    if len(files)!=row['num_frames']:
        raise ValueError(f'Wrong source exposure count: {scene}')
    video=[input_rgb(path) for path in files]
    regions,references=[],[]
    for obj in row['objects']:
        photo=run_vace.shared_path(obj['reference_path'])
        if run_vace.digest(photo)!=obj['reference_sha256']:
            raise ValueError(f'Reference mismatch: {photo}')
        mask,_=load_mask(obj)
        regions.append(region_from_mask(mask,'expanded',8))
        with Image.open(photo) as reference:
            rgb=reference.convert('RGB')
            if 'reference_crop_xyxy' in obj:
                left,top,right,bottom=obj['reference_crop_xyxy']
                if not (0<=left<right<=rgb.width and 0<=top<bottom<=rgb.height):
                    raise ValueError(f'Invalid reference crop for {photo}')
                rgb=rgb.crop((left,top,right,bottom))
            references.append(ImageOps.pad(rgb,(832,480),
                method=Image.Resampling.LANCZOS,color=(127,127,127)))
    regions=np.stack(regions)
    edit=region_from_mask(np.logical_or.reduce(regions),'expanded',6)
    context=[]
    for frame,mask in zip(video,edit,strict=True):
        pixels=np.asarray(frame).copy()
        pixels[mask]=127
        context.append(Image.fromarray(pixels))
    return dict(video=video,context_video=context,edit_mask=edit,regions=regions,
                references=references,object_captions=[obj['caption'] for obj in row['objects']],
                global_caption=row['global_caption'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--seed', type=int, default=1212)
    parser.add_argument('--episodes', action='store_true')
    args = parser.parse_args()
    if args.episodes:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        lock=(args.output.parent/(args.manifest.stem+'.lock')).open('a')
        flock(lock,LOCK_EX|LOCK_NB)
    editor, pipe, receipt = run_vace.load_editor()
    native_prepare=run_vace.prepare

    def prepare(row):
        return prepare_direct(row) if 'source_frames' in row else native_prepare(row)

    run_vace.prepare=prepare
    try:
        if args.episodes:
            from functools import partial
            from render_episode import run_episode
            infer = partial(run_vace.infer_manifest, editor, pipe, receipt)
            failures=[]
            successes=0
            with args.manifest.open() as stream:
                for line in stream:
                    episode=json.loads(line)
                    try:
                        run_episode(episode,args.output.resolve(),args.seed,args.steps,infer)
                        successes+=1
                    except (OSError, ValueError, LookupError) as error:
                        failures.append(dict(sample_id=episode['sample_id'],reason=str(error)))
                        print('EPISODE_FAILED',failures[-1],flush=True)
                        if len(failures)>=3 and successes==0:
                            break
            save_json(args.output.parent/(args.manifest.stem+'-failures.json'),failures)
            if failures:
                raise RuntimeError(f'{len(failures)} incomplete episodes, see the rank failure receipt')
        else:
            run_vace.infer_manifest(editor, pipe, receipt, args.manifest, args.output, args.steps, args.seed)
    finally:
        run_vace.prepare=native_prepare


if __name__ == '__main__':
    main()
