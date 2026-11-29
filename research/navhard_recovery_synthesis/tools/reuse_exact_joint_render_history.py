"""Reuse own synthetic RGB only when the full saved world frame is identical.

No GPU rendering is performed and no source/logged RGB enters this adapter.
Every reused image retains its actual rendering provenance.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=Path, required=True)
    parser.add_argument('--render-summary', type=Path, required=True, action='append')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    world = json.loads(args.worlds.read_text())
    assert world['test_data_used'] is False and world['accepted_for_training'] is False
    assert world['source_row']['research_split'] == 'train' and world['source_row']['official_navtrain_membership']
    check = world['takeover_prefix_checks']
    assert check.get('metric_protocol_valid',check['signal_assumption_passed'])
    assert not world['takeover_prefix_checks']['ego_collision_instances']
    step = world['takeover_step']
    assert step >= 15 and step % 5 == 0
    sequence = world['branches']['route_follow']['world']
    sources = []
    for path in args.render_summary:
        report = json.loads(path.read_text())
        assert report['status'] == 'rendered_pending_visual_teacher_model_qualification'
        assert report['test_data_used'] is False and report['accepted_for_training'] is False
        parent = json.loads(Path(report['world_source']).read_text())
        for key in ['scene_id','path','asset_root','source_log_path','source_current_index','source_train_token']:
            assert parent['source_row'][key] == world['source_row'][key]
        sources.append((path,report,parent))
    condition = f'takeover_t{step / 10:g}'
    records = []
    for history,k in enumerate(range(step - 15,step + 1,5)):
        found = None
        for path,report,parent in sources:
            for record in report['records']:
                if record['step'] != k:
                    continue
                if record['condition'].startswith('takeover_t'):
                    branch = 'route_follow'
                else:
                    branch = record['condition'].rsplit('_t',1)[0]
                expected = parent['branches'][branch]['world'][k]
                if expected != sequence[k]:
                    continue
                assert record['timestamp_us'] == sequence[k]['timestamp_us']
                assert record['world_actors'] == sequence[k]['actors']
                item = copy.deepcopy(record)
                hashes = {}
                for name,image in item['image_paths'].items():
                    image = Path(image)
                    assert image.is_file()
                    hashes[name] = hashlib.sha256(image.read_bytes()).hexdigest()
                assert set(hashes) == {'CAM_F0','CAM_B0','CAM_L0','CAM_R0'}
                item.update(condition=condition,history_index=history,
                    exact_render_cache_provenance={'actual_render_summary':str(path.resolve()),
                        'actual_render_summary_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'original_condition':record['condition'], 'original_history_index':record['history_index'],
                        'full_ego_and_actor_frame_exactly_equal':True,'image_sha256':hashes})
                found = item
                break
            if found is not None:
                break
        assert found is not None, f'No identical actual synthetic frame for step{k}'
        records.append(found)
    args.output.mkdir(parents=True,exist_ok=False)
    report = {'status':'rendered_pending_visual_teacher_model_qualification',
              'world_source':str(args.worlds.resolve()),'test_data_used':False,'accepted_for_training':False,
              'takeover_step':step,'history_only':True,'takeover_condition':condition,'records':records,
              'metric_protocol':world.get('traffic_control_protocol','empty_controls_signal_free_only'),
              'image_count':16,'new_images_rendered_this_operation':0,'exact_own_synthetic_images_reused':16,
              'GPU_hours':0,'complete_actor_visual_consistency_qualified':False,
              'scope':'Exact cache reuse of own actually rendered matching ego/actor states. No GPU render performed here; no logged source RGB, teacher, image-quality or training acceptance.'}
    (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='records'}))


if __name__ == '__main__':
    main()
