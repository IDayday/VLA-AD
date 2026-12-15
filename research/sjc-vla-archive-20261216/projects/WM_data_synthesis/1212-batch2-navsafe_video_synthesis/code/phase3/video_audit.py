"""Reproduce a stratified spot check of the two final, decoded video shards."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageOps

from camera import HISTORY_INDICES, HEIGHT, WIDTH, input_rgb
from common import REC, TASK, digest, emit, read, save_json
from package_edge import SLOTS


OUT = REC / 'video-audit'
SAMPLE_SIZE = {
    'NO_ALERT': 16, 'HOLD_barrier_cone': 6, 'HOLD_other': 10,
    'REVIEW_barrier_cone': 3, 'REVIEW_gain_only': 6, 'REVIEW_other': 7,
}
CAMERAS = {cam: label for label, slot, cam in SLOTS if slot != 6}
TIMES = (0, 12, 24, 36, 42, 44, 46, 48, 50, 52, 54, 56)


def stratum(item):
    if item['status'] == 'NO_ALERT':
        return 'NO_ALERT'
    differences = {(a['expected'], a['top']) for a in item['actors'] if a['expected'] != a['top']}
    if not differences:
        return 'REVIEW_gain_only'
    if differences == {('barrier', 'cone')}:
        return item['status'] + '_barrier_cone'
    return item['status'] + '_other'


def population(run):
    for shard in ('shard-00', 'shard-01'):
        root = run / 'quality' / shard
        semantic = read(root / 'semantic.json')
        loader = read(root / 'loader.json')
        rejected = {r['sample_id']: r['details'] for r in read(root / 'train/index/assembly.json')['rejected']}
        manifest = {r['sample_id']: r for r in read(root / 'train/index/manifest.json')}
        labels = read(root / 'labels.json')
        assert semantic['selection_sha256'] == digest(root / 'labels.json')
        assert loader['status'] == 'PASS' and list(manifest) == loader['ids']
        assert not rejected.keys() & manifest.keys()
        assert rejected.keys() | manifest.keys() == {r['sample_id'] for r in labels}
        for item, label in zip(semantic['items'], labels, strict=True):
            sid = item['sample_id']
            assert sid == label['sample_id']
            actors = []
            for score, actor in zip(item['actors'], label['actors'], strict=True):
                assert score['track'] == actor['id']
                actors.append(dict(ref=actor['ref'], track=score['track'], flag=score['flag'],
                                   expected=score['expected'], top=score['top'], motion=actor['motion'],
                                   gain=score['expected_gain'], gap=score['gap_to_top'],
                                   peak_area=max(p['area'] for p in score['patches'])))
            views = manifest.get(sid, {}).get('views', {})
            yield dict(sample_id=sid, shard=shard, category=label['event']['kind'], city=label['map'],
                       source_log=label['log'], event=label['event']['road_feature'],
                       behavior=label['selected']['family'], actors=actors,
                       cameras=[c for c, v in views.items() if v['model_generated']],
                       status=item['status'], stratum=stratum(item) if sid in manifest else 'ASSEMBLY_REJECT',
                       rejected=rejected.get(sid))


def draw(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['stratum']].append(row)

    def order(row, purpose):
        return sha256(f"20261122:{purpose}:{row['sample_id']}".encode()).digest()

    sample = []
    for group, count in SAMPLE_SIZE.items():
        assert len(groups[group]) >= count
        sample.extend(sorted(groups[group], key=lambda r: order(r, 'sample'))[:count])
    sample.sort(key=lambda r: order(r, 'display'))
    selected = [dict(row, number=i) for i, row in enumerate(sample, 1)]
    missing = {r['category'] for r in groups['NO_ALERT']} - {r['category'] for r in sample}
    for category in sorted(missing):
        cases = (r for r in groups['NO_ALERT'] if r['category'] == category)
        count = 3 if category == 'V-8' else 1
        for row in sorted(cases, key=lambda r: order(r, 'sample'))[:count]:
            selected.append(dict(row, number=len(selected)+1, targeted=True))
    return selected


def decode(path):
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1', '-i', str(path),
               '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    data = subprocess.check_output(command)
    size = WIDTH * HEIGHT * 3
    if len(data) != size * 57:
        raise ValueError(f'Unexpected decoded stream size {path}')
    return {i: Image.frombytes('RGB', (WIDTH, HEIGHT), data[i*size:(i+1)*size]) for i in TIMES}


def window(boxes, width, height):
    visible = [(a,b,c,d) for a,b,c,d in boxes if a<c and b<d]
    if not visible:
        return None
    left, top = min(b[0] for b in visible), min(b[1] for b in visible)
    right, bottom = max(b[2] for b in visible), max(b[3] for b in visible)
    scale = max((right-left)*1.38/width, (bottom-top)*1.38/height, 48/width)
    w, h = min(WIDTH, round(scale*width)), min(HEIGHT, round(scale*height))
    x = max(0, min(WIDTH-w, (left+right-w)//2))
    y = max(0, min(HEIGHT-h, (top+bottom-h)//2))
    return (x, y, x+w, y+h)


def paste(sheet, frame, box, size, xy):
    if box:
        tile = ImageOps.pad(frame.crop(box), size, method=Image.Resampling.LANCZOS)
        sheet.paste(tile, xy)


def inspect(run, row):
    sid, number = row['sample_id'], row['number']
    root = run / 'quality' / row['shard'] / 'train'
    sheet = Image.new('RGB', (1200, 28 + 232*len(row['cameras'])), '#152532')
    pen = ImageDraw.Draw(sheet)
    refs = ' / '.join(a['ref'] for a in row['actors'])
    pen.text((6, 6), f"{number:02d}  {row['category']}  {refs}   {row['event']}   |   raw  +  nCoC 44,48,52,56   |   MP4  0-56", fill='white')
    evidence = []
    for index, cam in enumerate(row['cameras']):
        view = read(TASK / 'data/staged' / sid / f'{cam}.json')
        video = root / 'streams' / sid / (CAMERAS[cam]+'.mp4')
        frames = decode(video)
        tracks = view['projection_xyxy']
        assert len(tracks) == len(row['actors'])
        top = 28 + index*232
        for j, t in enumerate(HISTORY_INDICES):
            box = window([a[t] for a in tracks], 162, 108)
            src = input_rgb(view['files'][t])
            with Image.open(root / 'index/pixels' / sid / f'{cam}-{j}.png') as image:
                actual = image.convert('RGB')
            paste(sheet, src, box, (162,108), (j*163,top))
            paste(sheet, actual, box, (162,108), (j*163,top+109))
        for j, t in enumerate(TIMES):
            box = window([a[t] for a in tracks], 90, 64)
            paste(sheet, frames[t], box, (90,64), (655+j%6*91,top+j//6*65))
        for j,t in enumerate((44,50,56)):
            sheet.paste(frames[t].resize((150,86),Image.Resampling.LANCZOS), (655+j*151, top+131))
        pen.text((1112,top+161),cam,fill='#ffd98c')
        evidence.append(dict(camera=cam, file=str(video.relative_to(TASK)), frames=57,
                             training_exposure_us=[view['capture_us'][t] for t in HISTORY_INDICES]))
    sheet.save(OUT / f'{number:02d}.jpg', quality=95, subsampling=0)
    return dict(number=number, sample_id=sid, videos=evidence)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    rows = list(population(run))
    receipt = read(run / 'foreground-complete.json')
    assert len(rows) == len({r['sample_id'] for r in rows}) == receipt['total_rendered_candidates']
    assert Counter(r['status'] for r in rows) == receipt['semantic_counts']
    sample = draw(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'observations.json').exists() and sample != read(OUT / 'sample.json'):
        raise ValueError('The existing visual observations belong to a different sample')
    emit(OUT / 'population.jsonl', rows)
    save_json(OUT / 'sample.json', sample)
    print(Counter(r['stratum'] for r in rows))
    print(Counter(r['category'] for r in sample), Counter(len(r['cameras']) for r in sample))
    with ThreadPoolExecutor(max_workers=3) as pool:
        evidence = list(pool.map(lambda row: inspect(run, row), sample))
    save_json(OUT / 'inspection.json', dict(run=str(run.relative_to(TASK)), reviewed_times=TIMES,
              training_times=HISTORY_INDICES, videos=sum(len(x['videos']) for x in evidence), items=evidence))


if __name__ == '__main__':
    main()
