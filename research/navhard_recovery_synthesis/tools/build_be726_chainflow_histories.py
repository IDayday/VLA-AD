"""Bind four rendered histories to physical BEV states, no policy forward."""
import argparse,copy,json,pickle
from pathlib import Path
from build_joint_diagnostic_observation import build_frame

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    render=ROOT/'operations/be726_idm_recovery_render_20261126/renders/summary.json'
    report=json.loads(render.read_text());assert report['status']=='rendered_diagnostic_not_training_qualified' and not report['test_data_used']
    base=ROOT/'operations/be726_zero_pdm_20261126/results/zero/worlds.json'
    other=ROOT/'operations/train_navhard_recovery_bev_20261126/results/be72645dc38f5056/worlds.json'
    a.out.mkdir(parents=True,exist_ok=False)
    index={(r['branch'],r['step']):r for r in report['records']}
    for branch,source in [('zero',base),('minus_0p5',other)]:
        world_report=json.loads(source.read_text());row=world_report['source_row']
        assert row['research_split']=='train' and row['official_navtrain_membership']
        scene=pickle.load(open(row['path'],'rb'));original=pickle.load(open(row['source_log_path'],'rb'));current=row['source_current_index']
        assert original[current]['token']==row['source_train_token']
        sequence=world_report['branches']['route_follow']['world'];frames=[];checks=[]
        key=row['scene_id']+'__'+branch+'__history'
        for step in (25,30,35,40):
            rec=index[(branch,step)];w=sequence[step];assert rec['timestamp_us']==w['timestamp_us']
            assert set(rec['image_paths'])=={'CAM_F0','CAM_B0','CAM_L0','CAM_R0'}
            assert all(Path(path).is_file() for path in rec['image_paths'].values())
            template=copy.deepcopy(original[current+step//5]);assert abs(template['timestamp']-w['timestamp_us'])<=50000
            r={'actual_poses':{'ego':{'pose':rec['rendered_ego2global']}},'image_paths':rec['image_paths']}
            frame,check=build_frame(template,w,r,scene['cameras'],key);frames.append(frame);checks.append(check)
        assert [frames[i+1]['timestamp']-frames[i]['timestamp'] for i in range(3)]==[500000]*3
        out=a.out/branch;out.mkdir();metadata=out/'history_frames.pkl';metadata.write_bytes(pickle.dumps(frames))
        summary={'status':'diagnostic_observation_built_pending_causal_feature_check','key':key,'source_train_token':row['source_train_token'],
          'noise_token':row['source_train_token'],'parent_session':row['parent_session'],'research_split':'train',
          'official_navtrain_membership':True,'source_render_summary':str(render),'world_source':str(source),
          'metadata_path':str(metadata),'sensor_root':'/unused','history_count':4,'future_count':0,'takeover_step':40,
          'ego_dynamics_contract_version':2,'teacher_created':False,'accepted_for_training':False,'test_data_used':False,
          'checks':checks,'complete_actor_visual_consistency_qualified':False,
          'scope':'four timestamps and rendered sensor metadata for model-input checks, no inference or train qualification'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
