"""Describe matched TRAIN zero/nonzero world, image and target differences.

Descriptive evidence only: no visual realism, causal actor response, model
performance, or statistical significance is inferred from pixel differences.
"""
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

ROOT=Path(__file__).resolve().parents[1]


def load(item):
    entry=item['entry'];obs=json.loads(Path(entry['observation']).read_text());visual=json.loads(Path(entry['visual_qualification']).read_text());teacher=json.loads(Path(entry['teacher_summary']).read_text());world=json.loads(Path(obs['world_source']).read_text());step=obs['takeover_step'];state=world['branches']['route_follow']['world'][step]
    with Path(obs['metadata_path']).open('rb') as f: frames=pickle.load(f)
    assert len(frames)==4 and frames[-1]['timestamp']==state['timestamp_us']
    image=Path(visual['image_paths']['CAM_F0']); assert image.is_file()
    target=np.load(teacher['teacher_path'])['teacher'];assert target.shape==(8,3)
    yaw=Quaternion(*frames[-1]['ego2global_rotation']).yaw_pitch_roll[0];origin=np.asarray(frames[-1]['ego2global_translation'][:2]);c,s=np.cos(yaw),np.sin(yaw);global_end=target[-1,:2]@np.array([[c,s],[-s,c]])+origin
    return dict(obs=obs,state=state,image=image,target=global_end)


def main():
    source=ROOT/'operations/g_first_pilot_round1_prepared_20261125/COHORT_AND_SELECTION.json';j=json.loads(source.read_text());zero={}
    for item in j['all_qualified_states']:
        if item['requested_offset_m']==0:
            key=(item['parent_session'],item['source_train_token']);assert key not in zero;zero[key]=item
    results=[];excluded=[]
    for item in j['qualified_recovery_pool']:
        key=(item['parent_session'],item['source_train_token'])
        if key not in zero:excluded.append(dict(key=item['entry']['key'],reason='no qualified paired zero state'));continue
        a=load(zero[key]);b=load(item);assert a['state']['timestamp_us']==b['state']['timestamp_us']
        assert a['obs']['source_train_token']==b['obs']['source_train_token']
        img_a=np.asarray(Image.open(a['image']).convert('RGB')).astype(np.int16);img_b=np.asarray(Image.open(b['image']).convert('RGB')).astype(np.int16);assert img_a.shape==img_b.shape
        diff=np.abs(img_a-img_b);aa={x['track_token']:x for x in a['state']['actors']};bb={x['track_token']:x for x in b['state']['actors']};common=sorted(set(aa)&set(bb));actor_dist=[float(np.linalg.norm(np.asarray(aa[k]['center_xy_heading'][:2])-np.asarray(bb[k]['center_xy_heading'][:2]))) for k in common]
        changed=[dict(track_token=k,kind=aa[k]['kind'],source_zero=aa[k].get('source'),source_shift=bb[k].get('source'),position_difference_m=d) for k,d in zip(common,actor_dist) if d>.1]
        ego_a=np.asarray(a['state']['ego_rear_axle_state']);ego_b=np.asarray(b['state']['ego_rear_axle_state']);dy=ego_b[:2]-ego_a[:2];h=ego_a[2];lat=float(-np.sin(h)*dy[0]+np.cos(h)*dy[1]);assert abs(lat-item['incremental_lateral_m'])<1e-7
        results.append(dict(key=item['entry']['key'],source_train_token=item['source_train_token'],parent_session=item['parent_session'],requested_offset_m=item['requested_offset_m'],actual_current_lateral_displacement_m=lat,actual_current_xy_displacement_m=float(np.linalg.norm(dy)),current_front_mean_abs_rgb_delta=float(np.mean(diff)),current_front_fraction_pixels_delta_gt3=float(np.mean(np.max(diff,axis=-1)>3)),current_image_zero=str(a['image']),current_image_shift=str(b['image']),target_global_endpoint_difference_m=float(np.linalg.norm(a['target']-b['target'])),common_actor_count=len(common),actors_changed_over_0_1m=changed,zero_only_actor_ids=sorted(set(aa)-set(bb)),shift_only_actor_ids=sorted(set(bb)-set(aa))))
    output=dict(status='completed_descriptive_audit',source=str(source),scope='same-source optimization TRAIN zero and recovery states only; image differences are not visual realism or response causality; endpoints may differ through teacher choice and current state',test_data_used=False,optimizer_updates=0,matched_pairs=len(results),excluded=excluded,records=results)
    path=ROOT/'operations/navhard_baseline_selection_20261125/WORLDENGINE_PAIRED_STATE_AUDIT.json';assert not path.exists();path.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps({'matched_pairs':len(results),'excluded':len(excluded),'pairs_with_actor_changes':sum(bool(x['actors_changed_over_0_1m']) for x in results),'mean_abs_rgb_range':[min(x['current_front_mean_abs_rgb_delta'] for x in results),max(x['current_front_mean_abs_rgb_delta'] for x in results)]}))


if __name__=='__main__':main()
