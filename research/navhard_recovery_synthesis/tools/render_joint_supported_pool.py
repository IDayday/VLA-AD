"""Sequential bounded native render subprocesses per independently assigned GPU."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--num-shards', type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest['test_data_used'] is False and manifest['accepted_for_training'] is False
    assert 0 <= args.shard < args.num_shards
    assert 1 <= len(manifest['rows']) <= 20
    rows = manifest['rows'][args.shard::args.num_shards]
    assert len(rows) <= 5
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'test_data_used': False, 'accepted_for_training': False,
              'optimizer_updates': 0, 'records': [], 'scope': 'Native RGB+ED rendering only; not visual or teacher admission.'}
    start = time.monotonic()
    try:
        for row in rows:
            assert row['feasible_coarse_count'] > 0 and row['status'] == 'completed_coarse_physics_screen'
            assert not row['unsupported_current'] and row['prefix_ego_collision_count'] == 0
            assert row['max_NPC_initial_yaw_snap_rad'] < .1
            world_path = Path(row['world_path'])
            world = json.loads(world_path.read_text())
            assert world['test_data_used'] is False and world['accepted_for_training'] is False
            assert abs(world['prefix_perturbation']['desired_lateral_target_m']) <= 2
            out = args.output / world['state_id']
            command = [sys.executable, str(ROOT / 'tools/render_joint_world_probe.py'),
                       '--worlds', str(world_path), '--output', str(out / 'renders'),
                       '--allocator-cap-gib', '8', '--history-only', '--render-depth']
            out.mkdir()
            with (out / 'render.log').open('x') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=90, check=True)
            result = json.loads((out / 'renders/summary.json').read_text())
            assert result['status'] == 'rendered_pending_visual_teacher_model_qualification'
            report['records'].append({'state_id': world['state_id'], 'source_render_summary': str(out / 'renders/summary.json'),
                                      'peak_allocated_bytes': result['peak_allocated_bytes'], 'image_count': result['image_count']})
            (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report['records'][-1]), flush=True)
        report['status'] = 'passed_native_pool_render_only'
    finally:
        report['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
