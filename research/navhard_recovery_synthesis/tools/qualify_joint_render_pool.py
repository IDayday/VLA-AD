"""CPU inputs/full-teacher/visibility evidence for an exited render batch.

This deliberately never writes a passing visual review or training admission.
"""
import argparse
import concurrent.futures
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]


def previews(state_root, render):
    from PIL import Image, ImageDraw
    current = max((x for x in render['records'] if x['condition'] == render['takeover_condition']),
                  key=lambda x: x['step'])
    world = json.loads(Path(render['world_source']).read_text())
    row = world['source_row']
    with Path(row['source_log_path']).open('rb') as stream:
        source = pickle.load(stream)[row['source_current_index'] + current['step']//5]
    source_paths = {cam: str(Path('/mnt/navsim/trainval_sensor_blobs/trainval') / source['cams'][cam]['data_path'])
                    for cam in current['image_paths']}
    missing = []
    for name, paths in [('current_four_cameras', current['image_paths']), ('source_four_cameras', source_paths)]:
        sheet = Image.new('RGB', (1920, 1120), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, (cam, path) in enumerate(paths.items()):
            x, y = i%2*960, i//2*560
            draw.text((x+8, y+4), cam, fill='black')
            if Path(path).is_file():
                with Image.open(path) as image:
                    sheet.paste(image.convert('RGB').resize((960,540)), (x,y+20))
            else:
                missing.append(path)
                draw.text((x+50,y+180), 'Source photo unavailable', fill='black')
        sheet.save(state_root / (name + '.jpg'), quality=95)
    return missing


def one(state_root):
    state_root = Path(state_root)
    result = {'state_root': str(state_root), 'training_accepted': False}
    try:
        render = json.loads((state_root/'renders/summary.json').read_text())
        worlds = Path(render['world_source'])
        obs = state_root/'observation'
        calls = [
            ['build_joint_diagnostic_observation.py', '--render-summary', str(state_root/'renders/summary.json'), '--output', str(obs)],
            ['check_joint_observation_inputs.py', '--observation-summary', str(obs/'summary.json'), '--output', str(obs/'CAUSAL_INPUT_CHECK.json')],
            ['project_joint_visibility.py', '--render-summary', str(state_root/'renders/summary.json'), '--output', str(state_root/'visibility')],
            ['qualify_joint_snapshot_teacher.py', '--worlds', str(worlds), '--checkpoint', str(worlds.parent/'takeover_world.pkl'),
             '--observation', str(obs/'summary.json'), '--output', str(state_root/'teacher')]]
        for call in calls:
            with (state_root/(call[0]+'.log')).open('x') as log:
                subprocess.run([sys.executable, str(ROOT/'tools'/call[0]), *call[1:]], cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
        result['missing_optional_source_photos'] = previews(state_root, render)
        teacher = json.loads((state_root/'teacher/summary.json').read_text())
        result.update(status='completed_input_teacher_visibility_evidence',
                      observation=str(obs/'summary.json'), causal_check=str(obs/'CAUSAL_INPUT_CHECK.json'),
                      teacher_summary=str(state_root/'teacher/summary.json'),
                      teacher_qualified=teacher['teacher_qualified'],
                      feasible_full_teacher_count=teacher['feasible_teacher_count'])
    except Exception:
        import traceback
        result.update(status='failed', traceback=traceback.format_exc())
    (state_root/'CPU_QUALIFICATION.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--render-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4, choices=[1,2,3,4])
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest['test_data_used'] is False
    spec = json.loads((args.render_root/'dispatch.json').read_text())
    for i in range(len(spec['gpus'])):
        status = json.loads((args.render_root/f'status/pool_{i}.json').read_text())
        assert status['state'] == 'done' and status['returncode'] == 0
    states = []
    for shard in range(len(spec['gpus'])):
        summary = json.loads((args.render_root/f'shard_{shard}/summary.json').read_text())
        assert summary['status'] == 'passed_native_pool_render_only'
        states.extend(Path(row['source_render_summary']).parent.parent for row in summary['records'])
    assert len(states) == len(manifest['rows'])
    summary = {'status':'running', 'test_data_used':False, 'GPU_hours':0, 'training_accepted':False, 'records':[]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(one, states):
            summary['records'].append(result)
            (args.render_root/'CPU_POOL_QUALIFICATION.json').write_text(json.dumps(summary,indent=2)+'\n')
            print(json.dumps(result), flush=True)
    summary['status'] = 'completed_CPU_evidence' if all(x['status']!='failed' for x in summary['records']) else 'completed_with_failures'
    (args.render_root/'CPU_POOL_QUALIFICATION.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    main()
