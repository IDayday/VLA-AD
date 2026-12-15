"""Independent small CPU probe: can CLIP flag an oncoming rider in a following scene?"""
from collections import defaultdict
from hashlib import sha256

import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

from camera import HISTORY_INDICES
from common import TASK, lines, read, save_json
from semantic_check import MODEL
from video_audit import OUT, window


PROMPTS = [
    'a front view of a cyclist riding towards the camera',
    'a cyclist facing the viewer, face and handlebars visible',
    'a bicycle rider approaching head on',
    'a rear view of a cyclist riding away from the camera',
    'a cyclist seen from behind, the back of the rider is visible',
    'following a bicycle rider from behind',
]


def select(run):
    exclude = {s['sample_id'] for s in read(OUT / 'sample.json')}
    cases_by_id = {}
    for shard in ['shard-00', 'shard-01']:
        for case in read(run / 'quality' / shard / 'labels.json'):
            if case['event']['kind'] != 'R-2' or case['sample_id'] in exclude:
                continue
            cases_by_id[case['sample_id']] = case
    by_variant = defaultdict(list)
    for row in lines(OUT / 'population.jsonl'):
        sid = row['sample_id']
        if sid not in cases_by_id or row['stratum'] != 'NO_ALERT':
            continue
        case = cases_by_id[sid]
        actor, = case['actors']
        variant = case['appearance_variants'].get(actor['id'], actor['ref'])
        path = [p for p in actor['waypoints'] if -1.51 <= p[0] <= .01]
        if path[-1][1] <= path[0][1] or max(abs(p[3]) for p in path) > 0.52:
            continue
        by_variant[variant].append(dict(sample_id=sid, shard=row['shard'], variant=variant))
    for variant in sorted(by_variant):
        cases = sorted(by_variant[variant], key=lambda r: sha256(
            ('20261122:direction:' + r['sample_id']).encode()).digest())
        assert len(cases) >= 4
        yield from cases[:4]


def main():
    run = TASK / read(OUT / 'inspection.json')['run']
    rows = list(select(run))
    if (OUT / 'rider-observations.json').exists():
        annotated = read(OUT / 'rider-observations.json')
        if [r['sample_id'] for r in rows] != [r['sample_id'] for r in annotated]:
            raise ValueError('Probe sample differs from the annotated one')
    images = []
    sheet = Image.new('RGB', (1120, 6*155), '#122637')
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        sid = row['sample_id']
        view = read(TASK / 'data/staged' / sid / 'CAM_F0.json')
        folder = run / 'quality' / row['shard'] / 'train/index/pixels' / sid
        left, top = i//6*560, i%6*155
        draw.text((left+4, top+2), f"D{i+1:02}    {row['variant']}", fill='white')
        for j, t in enumerate(HISTORY_INDICES):
            box = window([view['projection_xyxy'][0][t]], 224, 224)
            if not box:
                raise ValueError(sid)
            with Image.open(folder / f'CAM_F0-{j}.png') as frame:
                patch = frame.convert('RGB').crop(box)
            images.append(patch)
            sheet.paste(patch.resize((136,136),Image.Resampling.LANCZOS),(left+j*138,top+17))
    sheet.save(OUT / 'riders.jpg', quality=95, subsampling=0)
    torch.set_num_threads(5)
    processor = CLIPProcessor.from_pretrained(MODEL, local_files_only=True)
    model = CLIPModel.from_pretrained(MODEL, local_files_only=True, use_safetensors=True).eval()
    with torch.inference_mode():
        for i, row in enumerate(rows):
            inputs = processor(text=PROMPTS, images=images[i*4:i*4+4], padding=True, return_tensors='pt')
            scores = model(**inputs).logits_per_image
            delta = scores[:,:3].mean(1) - scores[:,3:].mean(1)
            row.update(frame_delta=delta.tolist(), front_votes=int((delta > 0).sum()))
    save_json(OUT / 'rider-scores.json', dict(model=MODEL, prompts=PROMPTS, rows=rows))


if __name__ == '__main__':
    main()
