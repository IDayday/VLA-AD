"""Make labeled source-image contact sheets for conservative visual qualification.

This tool makes no acceptance decision. Only original four-frame histories are
shown; future imagery, teacher scores and learner outputs are not consulted.
"""
import argparse
import json
import pickle
from pathlib import Path
from PIL import Image, ImageDraw

CAMERAS = ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']
SENSORS = Path('/mnt/navsim/trainval_sensor_blobs/trainval')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--coverage', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scene-id', action='append')
    p.add_argument('--history', action='store_true')
    args = p.parse_args()
    allowed = set(json.loads(args.coverage.read_text())['qualified_scene_ids'])
    rows = [r for r in json.loads(args.index.read_text()) if r['scene_id'] in allowed
            and r['research_split'] == 'train' and r['source_reference_images_complete']]
    if args.scene_id:
        rows = [r for r in rows if r['scene_id'] in set(args.scene_id)]
        assert {r['scene_id'] for r in rows} == set(args.scene_id)
    rows.sort(key=lambda r: r['scene_id'])
    args.output.mkdir(parents=True, exist_ok=False)
    tiles = []
    for i, r in enumerate(rows):
        scene = pickle.load(open(r['path'], 'rb'))
        meta = scene['metadata']
        frames = [meta['openscene_data_infos_dict'][t] for t in meta['nuplan_lidar_pc_tokens'][:4]]
        for h in (range(4) if args.history else [3]):
            paths = [str(SENSORS / frames[h]['cams'][c]['data_path']) for c in CAMERAS]
            tiles.append({'scene_index': i, 'scene_id': r['scene_id'], 'history': h,
                          'parent_session': r['parent_session'], 'paths': paths})
    width, height, label = (640, 360, 24) if args.history else (480, 270, 24)
    per_page = 4 if args.history else 6
    for start in range(0, len(tiles), per_page):
        group = tiles[start:start + per_page]
        sheet = Image.new('RGB', (4 * width, len(group) * (height + label)), 'white')
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(group):
            top = j * (height + label)
            for k, (cam, path) in enumerate(zip(CAMERAS, row['paths'])):
                draw.text((k * width + 4, top + 4), f"{row['scene_index']:02d} {row['scene_id'].rsplit('-', 1)[1]} h{row['history']} {cam}", fill='black')
                with Image.open(path) as im:
                    im = im.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
                    sheet.paste(im, (k * width, top + label))
        sheet.save(args.output / f'page_{start // per_page:03d}.jpg', quality=95)
    (args.output / 'index.json').write_text(json.dumps({'rows': rows, 'tiles': tiles,
        'scope': 'Visual triage only; no automatic acceptance; reduced images cannot rule out small lights',
        'test_data_used': False, 'learner_outputs_used': False}, indent=2))
    print(json.dumps({'scenes': len(rows), 'tiles': len(tiles), 'pages': (len(tiles)+per_page-1)//per_page,
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
