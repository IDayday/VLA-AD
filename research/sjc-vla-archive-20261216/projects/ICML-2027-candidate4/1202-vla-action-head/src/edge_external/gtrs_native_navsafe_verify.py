"""Audit the team PPU receipts and verify the native non-VLA GTRS engineering episode."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from gtrs_teacher_source import ASSETS, OUT as TEACHER, TASK, VOCAB, WEIGHT, digest, read, utc, verify, write

HERE=Path(__file__).resolve().parent
HOME=TASK/'runtime/edge-external/navsafe/official-gtrs-teacher'
REFERENCE=HOME.parent/'bc-final-b'
SENIOR=Path('/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation')
FORMAL=SENIOR/'dlc_deployment'
NATIVE=TASK/'runtime/navsafe_senior_ppu'
GTRS_NAME='candidate4_native_gtrs_vov'
CAMERAS={'CAM_L0':0,'CAM_F0':1,'CAM_R0':2}
START=(0,5,8)
SCENE='0027991369e05ab2'


def audit():
    HOME.mkdir(exist_ok=True,parents=True)
    historic=read(FORMAL/'final_summary.json')
    known=read(NATIVE/'source-provenance.json')
    assign=read(FORMAL/'manifest.json')
    with (FORMAL/'final_paired_scenes.csv').open(newline='') as f:
        table=list(csv.DictReader(f))
    with (SENIOR/'full_sweep_results.csv').open(newline='') as f:
        early=Counter(r['policy'] for r in csv.DictReader(f))
    released=tuple(sorted(historic['policies']))
    token_field=next(k for k in ('token','scene','scene_id') if k in table[0])
    matching=[c for c in FORMAL.joinpath('results').glob('*.json') if re.search('gtrs|simscale',c.name,re.I)]
    code=NATIVE/'engine/NavSafe-infty/navsafe/policy/sensor/gtrs_dense.py'
    write(HOME/'prior-audit.json',{'checked_utc':utc(),'matching_GTRS_confirmed_native_result':False,
          'senior_formal_coverage':historic['total'],'senior_named_models':released,'senior_specified_order':assign['policy_order'],
          'senior_final_rows':len(table),'senior_final_scene_ids':len({r[token_field] for r in table}),
          'senior_early_sweep_rows':dict(early),'named_GTRS_result_candidates':[str(x) for x in matching],
          'workspace_bound_models':sorted(known['historical_status']),
          'checkpoint_expected_sha256':ASSETS[WEIGHT][1],'vocabulary_expected_sha256':ASSETS[VOCAB][1],
          'evidence_sha256':{str(p):digest(p) for p in (
              FORMAL/'final_summary.json',FORMAL/'manifest.json',FORMAL/'final_paired_scenes.csv',
              SENIOR/'full_sweep_results.csv',NATIVE/'source-provenance.json',code)},
          'scope_of_absence':'Inspected the authorized senior project queue manifests, formal summaries, per-test scene CSV and named results, plus the frozen native workspace lineage. Upstream adapter code is present.'})


def rgb_digest(image, temporal_axis=False):
    rgb=np.ascontiguousarray(image.transpose(2,0,1))
    shape=(1,*rgb.shape) if temporal_axis else rgb.shape
    d=hashlib.sha256(f'{shape}:torch.uint8'.encode())
    d.update(rgb)
    return d.hexdigest()


def compare(folder, token=SCENE, device='0', engineering=True):
    if not (HOME/'prior-audit.json').is_file():
        audit()
    for name,(_,sha) in ASSETS.items():
        verify(TEACHER/'weights'/name,sha)
    event_path=REFERENCE/'paired-gate-v1/episodes'/token/'bc-mean-joint-a33/accepted.json'
    event=read(event_path)
    previous=Path(event['run'])
    checks=read(previous/'plan_records.json')
    plans=read(folder/'plan_records.json')
    meta=read(folder/'run_meta.json')
    args=meta['args']
    if (meta['cuda_visible_devices']!=str(device) or args['model_type']!=GTRS_NAME or args['render_backend']!='ppu_experimental'
            or args['controller']!='lqr' or args['execution_mode']!='controller' or args['eval_seed']!=0
            or args['replan_rate']!=5 or args['sim_dt']!=.1 or args['ego_replay_frames']!=8
            or args['checkpoint']!=str(TEACHER/'weights'/WEIGHT)):
        raise ValueError('Real native teacher and declared PPU control contract disagree')
    if ((engineering and len(plans['executed'])!=30) or plans['handoff_frame']!=8 or not any(x['frame']>8 for x in plans['executed'])
            or plans['executed'][:8]!=checks['executed'][:8]):
        raise ValueError('Raw ego replay or genuine post-handoff control did not match')
    with (folder/'policy.jsonl').open() as f:
        decisions=[json.loads(x) for x in f]
    past={row['frame']:row for row in checks['predictions']}
    initial={proof['frame']:proof for proof in event['observed']['first']}
    vocabulary=np.load(TEACHER/'weights'/VOCAB,allow_pickle=False)
    matched={}
    for row,assigned in zip(decisions,plans['predictions'],strict=True):
        frame=row['frame']
        raw=np.asarray(row['trajectory_xy_yaw'],dtype=np.float32)
        if (frame!=assigned['frame'] or row['model_dt_s']!=.1 or len(assigned['selected_ego'])!=40
                or not np.array_equal(raw,vocabulary[row['selected']])
                or not np.allclose(raw[:,[1,0]],assigned['selected_ego'],atol=5.1e-5,rtol=0)):
            raise ValueError(f'Original author selected plan or executed native time/coordinate handoff changed at {frame}')
        if frame not in START:
            continue
        ref=past[frame]
        if (ref['ego_position']!=assigned['ego_position'] or ref['ego_heading']!=assigned['ego_heading']
                or ref['is_warmup']!=assigned['is_warmup']):
            raise ValueError(f'Authenticated common ego prefix changed at f{frame}')
        rgb=folder/f'author-f{frame}.npz'
        with np.load(rgb,allow_pickle=False) as saved:
            hashes={k:rgb_digest(saved[k]) for k in CAMERAS}
            previous_shape_hashes={k:rgb_digest(saved[k],temporal_axis=True) for k in CAMERAS}
            if hashes!=row['camera_rgb_CHW_sha256'] or not np.array_equal(saved['status8'],np.asarray(row['status8'],np.float32)):
                raise ValueError('Actual author camera or state trace mutated')
            if saved['stitched_rgb'].shape!=(512,2048,3):
                raise ValueError('Actual author model RGB stitch changed dimensions')
        prior=initial[frame]
        native={name:[dig for i,(dig,slot,off) in enumerate(zip(prior['capture_sha256'],prior['camera_slots'],
                 prior['capture_offsets_us'],strict=True)) if slot==camera_id and off==0][-1] for name,camera_id in CAMERAS.items()}
        if native!=previous_shape_hashes:
            raise ValueError(f'Calibrated camera bytes differ from established matched B at f{frame}')
        matched[str(frame)]={'current_author_rgb':hashes,'first_rgb_and_state_archive':digest(rgb),
                  'direct_teacher_status8':row['status8'],'released_slot':row['selected'],
                  'stitched_rgb_measurement':row['author_stitched_tensor_sha256'],
                  'native_matched_ego':[ref['ego_position'],ref['ego_heading']]}
    if set(matched)!={str(x) for x in START} or digest(folder/'ppu_first_frame.png')!=digest(previous/'ppu_first_frame.png'):
        raise ValueError('Missing matched original native first image and f0/f5/f8 history')
    scores=folder/'navsafe_metrics.json'
    evidence={'verified_utc':utc(),'scene':token,
          'scope':'30 native frames including 8 replay and 22 controlled, physical engineering only' if engineering else 'full fixed-panel original native episode',
          'vla_used':False,'native_model':GTRS_NAME,'checked_weight_and_vocabulary':{n:ASSETS[n][1] for n in ASSETS},
          'matched_velocity_position_and_transformed_command':matched,'genuine_replans':len(decisions),
          'native_before_replan_controls':plans['executed'][:8],'native_control_calls_after_handoff':sum(x['frame']>=8 for x in plans['executed']),
          'step_s':.1,'first_waypoint_after_observation_s':.1,'last_waypoint_after_observation_s':4.,
          'native_record_sha256':digest(scores) if scores.exists() else None,
          'paired_pose_plan_sha256':digest(folder/'plan_records.json'),'native_3camera_trace_sha256':digest(folder/'policy.jsonl'),
          'same_first_render_sha256':digest(folder/'ppu_first_frame.png'),
          'reference_delivery_B_episode':digest(event_path),
          'readonly_source_audit':digest(HOME/'prior-audit.json')}
    if engineering:
        evidence['native_score_used_for_any_claim']=False
        write(folder/'engineering-accepted.json',evidence)
    print('Verified native GTRS physical replay',token,len(decisions),len(plans['executed']),flush=True)
    return evidence


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('audit','verify'))
    parser.add_argument('--folder',type=Path,default=HOME/'dsw-same-native-v1')
    args=parser.parse_args()
    if args.action=='audit':
        audit()
    else:
        compare(args.folder)
