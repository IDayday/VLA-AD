"""Run the shared direct-RGB editor with project-local inputs and outputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


TASK = Path(__file__).resolve().parents[1]
SHARED = Path('/mnt/data_and_weight/WM_Group/taoweirun_workspace')
EXPERIMENT = SHARED / 'Output/vace_object_edit_57f_480p'
SOURCE = SHARED / 'Code/DiffSynth-Studio-vace-object-edit-480p'
WEIGHTS = EXPERIMENT / 'run/checkpoints/step-1000.safetensors'
SMOKE = EXPERIMENT / 'reviews/stop_roller_workzone_step1000/world_fixed/inference.jsonl'


def shared_path(value):
    value = str(value)
    for old, new in (('/mnt/taoweirun_workspace/', str(SHARED) + '/'),
                     ('/mnt/Public_Space/', '/mnt/data/')):
        if value.startswith(old):
            return Path(new + value[len(old):])
    return Path(value)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_editor():
    import torch
    sys.path.insert(0, str(SOURCE))
    from diffsynth.pipelines import wan_object_edit as editor

    record = json.loads(WEIGHTS.with_suffix('.json').read_text())
    for path, expected in record['source']['modules'].items():
        if digest(shared_path(path)) != expected:
            raise ValueError(f'Checkpoint source file changed: {path}')
    inventory = json.loads((EXPERIMENT / 'initialization/base_manifest.json').read_text())
    for item in inventory['files']:
        stat = shared_path(item['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (item['size'], item['mtime_ns']):
            raise ValueError(f'Native weight inventory differs: {item["path"]}')
    torch.cuda.set_device(0)
    # Direct placement keeps the base model out of the DSW's 50 GiB host budget.
    pipe = editor.build_pipeline(SHARED / 'Weight/Wan2.1-VACE-14B', device='cuda:0')
    pipe.eval()
    # Translate only the legacy mount in the upstream strict loader's Path calls.
    editor.Path = shared_path
    try:
        receipt = editor.strict_load_export(pipe, WEIGHTS, record['contract_sha256'])
    finally:
        editor.Path = Path
    print('LOADED', receipt, flush=True)
    return editor, pipe, receipt


def prepare(row):
    import numpy as np
    from PIL import Image
    from diffsynth.pipelines.wan_object_edit_data import load_mask, read_video, region_from_mask

    row['video'] = str(shared_path(row['video']))
    objects = row['objects']
    masks = []
    references = []
    from PIL import ImageOps
    for obj in objects:
        obj['mask']['path'] = str(shared_path(obj['mask']['path']))
        photo = shared_path(obj['reference_path'])
        if digest(photo) != obj['reference_sha256']:
            raise ValueError(f'Reference mismatch: {photo}')
        mask, _ = load_mask(obj)
        masks.append(region_from_mask(mask, 'expanded', 8))
        with Image.open(photo) as image:
            references.append(ImageOps.pad(image.convert('RGB'), (832, 480),
                method=Image.Resampling.LANCZOS, color=(127, 127, 127)))
    regions = np.stack(masks)
    edit = region_from_mask(np.logical_or.reduce(regions), 'expanded', 6)
    video = read_video(row['video'])
    context = []
    for frame, mask in zip(video, edit):
        pixels = np.asarray(frame).copy()
        pixels[mask] = 127
        context.append(Image.fromarray(pixels))
    return dict(video=video, context_video=context, edit_mask=edit, regions=regions,
                references=references, object_captions=[o['caption'] for o in objects],
                global_caption=row['global_caption'])


def infer_manifest(editor, pipe, receipt, manifest, output, steps, seed):
    import cv2
    import numpy as np
    from diffsynth.utils.data import save_video

    output.mkdir(parents=True, exist_ok=True)
    source = digest(manifest)
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row['sample_id']
        path = output / (key + '.mp4')
        recorded = output / (key + '.json')
        if recorded.exists():
            earlier = json.loads(recorded.read_text())
            if (earlier['manifest_sha256'], earlier['seed'], earlier['steps'], earlier['video_sha256']) == (
                    source, seed, steps, digest(path)):
                continue
            raise ValueError(f'Existing output differs: {path}')
        t = time.monotonic()
        print('START', key, flush=True)
        sample = prepare(row)
        step = pipe.scheduler.step
        completed = 0

        def observed_step(*args, **kwargs):
            nonlocal completed
            result = step(*args, **kwargs)
            completed += 1
            if completed in (1, steps) or completed % 5 == 0:
                print('STEP', key, completed, steps, round(time.monotonic()-t, 2), flush=True)
            return result

        pipe.scheduler.step = observed_step
        try:
            generated = editor.infer_sample(pipe, sample, steps=steps, seed=seed)
        finally:
            pipe.scheduler.step = step
        # Restore exact source pixels outside the edit, and fade only inside the boundary.
        from PIL import Image
        composite = []
        for original, new, mask in zip(sample['video'], generated, sample['edit_mask']):
            alpha = np.minimum(cv2.distanceTransform(mask.astype('uint8'), cv2.DIST_L2, 3) / 4, 1)[..., None]
            rgb = np.rint(np.asarray(original) * (1 - alpha) + np.asarray(new) * alpha).astype('uint8')
            composite.append(Image.fromarray(rgb))
        temporary = path.with_name(key + '.partial.mp4')
        save_video(composite, str(temporary), fps=8, quality=9, ffmpeg_params=['-threads', '1'])
        os.replace(temporary, path)
        frame_dir = output / key
        frame_dir.mkdir(exist_ok=True)
        for i, frame in enumerate(composite):
            frame.save(frame_dir / f'{i:02d}.png')
        payload = dict(sample_id=key, manifest_sha256=source, seed=seed, steps=steps,
                       seconds=round(time.monotonic()-t, 2), video_sha256=digest(path),
                       edited_frames=int(sample['edit_mask'].any(axis=(1, 2)).sum()),
                       load=receipt)
        staging = recorded.with_suffix('.tmp')
        staging.write_text(json.dumps(payload, indent=2) + '\n')
        os.replace(staging, recorded)
        print('DONE', key, payload['seconds'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--wait-manifest', action='store_true')
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=TASK / 'data/vace')
    args = parser.parse_args()
    editor, pipe, receipt = load_editor()
    if args.smoke:
        infer_manifest(editor, pipe, receipt, SMOKE, TASK / 'work/vace-smoke', 30, 42)
    if args.manifest:
        if args.wait_manifest:
            deadline = time.monotonic() + 3600
            while not args.manifest.is_file():
                if time.monotonic() > deadline:
                    raise TimeoutError(args.manifest)
                time.sleep(3)
        infer_manifest(editor, pipe, receipt, args.manifest, args.output, args.steps, args.seed)


if __name__ == '__main__':
    main()
