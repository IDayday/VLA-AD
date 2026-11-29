"""Rank existing TRAIN windows by assets needed at the consumed decision.

This does not accept images or labels. Future replay actors are retained even
when they need no separate asset for the current observation.
"""
import argparse
import collections
import functools
import json
import os
import pickle
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch


@functools.lru_cache(maxsize=3)
def load_log(path):
    return pickle.load(open(path,'rb'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    report = json.loads(args.preflight.read_text())
    assert report['test_data_used'] is False
    torch.set_num_threads(1)
    started = time.monotonic()
    rows = []
    for record in report['records']:
        row = record['source_row']
        assert row['research_split']=='train' and row['official_navtrain_membership']
        frames = load_log(row['source_log_path'])
        ci = row['source_current_index']
        assert frames[ci]['token']==row['source_train_token']
        if ci+16>=len(frames):
            continue
        reasons = []
        for problem in record.get('problems',[]):
            if problem['kind']=='raw_timestamp_gap':
                reasons.append(problem['kind'])
            if problem['kind']=='missing_or_invalid_reconstruction_frame':
                if set(problem['indices']) & {8,9,10,11}:
                    reasons.append('invalid_t4_consumed_history_reconstruction')
        asset = torch.load(record['asset_path'],map_location='cpu',weights_only=False)
        ids = {k.split('_')[-1] for k in asset if k not in ['background','skybox']}
        asset_types = {k:str(v['config']['type']) for k,v in asset.items()}
        del asset
        current = frames[ci+8]
        anns = current['anns']
        unsupported, supported = [], []
        for i,token in enumerate(anns['track_tokens']):
            kind = str(anns['gt_names'][i])
            if kind not in ['vehicle','pedestrian','bicycle']:
                continue
            item = {'token':str(token),'kind':kind,
                    'speed_mps':float(np.linalg.norm(anns['gt_velocity_3d'][i,:2])),
                    'source_ego_distance_m':float(np.linalg.norm(anns['gt_boxes'][i,:2])),
                    'source_relative_xy':np.asarray(anns['gt_boxes'][i,:2]).tolist()}
            (supported if str(token) in ids else unsupported).append(item)
        missing_near_vehicle = [a for a in unsupported if a['kind']=='vehicle'
                                and a['speed_mps']>.5 and a['source_ego_distance_m']<=60]
        if missing_near_vehicle:
            reasons.append('moving_near_vehicle_without_asset_at_decision')
        # The full original presence check still matters where we render.
        for problem in record.get('problems',[]):
            if problem['kind']=='dynamic_asset_source_presence_disagreement':
                if any(problem['asset_valid'][j]!=problem['source_valid'][j] for j in [8,9,10,11]):
                    reasons.append('asset_presence_disagreement_in_rendered_history')
            if problem['kind']=='dynamic_asset_temporal_gap':
                reasons.append(problem['kind'])
        supported_cars = [a for a in supported if a['kind']=='vehicle']
        moving_assets = [a for a in supported_cars if a['speed_mps']>.5]
        raw = {'scene_id':row['scene_id'],'source_row':dict(row,editable_vehicle_asset_ids=sorted(ids)),
               'status':'candidate_requires_simulation_and_visual_review' if not reasons else 'rejected_for_current_input',
               'reasons':reasons,'decision_global_step':40,
               'supported_current_actors':supported,'unsupported_current_actors':unsupported,
               'unsupported_human_count':sum(a['kind'] in ['pedestrian','bicycle'] for a in unsupported),
               'supported_current_vehicle_count':len(supported_cars),
               'moving_current_vehicle_asset_count':len(moving_assets),
               'asset_types':asset_types,'old_whole_horizon_preflight_status':record['status'],
               'accepted_for_training':False,'test_data_used':False}
        rows.append(raw)
    rows.sort(key=lambda x:(bool(x['reasons']),not bool(x['moving_current_vehicle_asset_count']),
                            x['unsupported_human_count'],len(x['unsupported_current_actors']),x['scene_id']))
    result={'status':'complete_current_input_asset_screen','source_preflight':str(args.preflight.resolve()),
            'test_data_used':False,'GPU_hours':0,'accepted_for_training':False,
            'rows':rows,'parent_session_counts':dict(collections.Counter(x['source_row']['parent_session'] for x in rows)),
            'seconds':time.monotonic()-started,
            'scope':'Current-input asset availability ranking only. No actor visibility, pixels, traffic response, teacher or sample acceptance.'}
    assert not torch.cuda.is_initialized()
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'sources':len(rows),'top':[
        {'scene_id':x['scene_id'],'moving_assets':x['moving_current_vehicle_asset_count'],
         'unsupported_humans':x['unsupported_human_count'],'reasons':x['reasons']} for x in rows[:10]]}))


if __name__=='__main__':
    main()
