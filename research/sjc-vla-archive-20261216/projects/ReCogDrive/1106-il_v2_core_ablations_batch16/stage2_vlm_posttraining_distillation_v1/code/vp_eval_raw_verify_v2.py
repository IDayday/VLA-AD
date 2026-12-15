"""Explicitly verify fresh raw-image replay, not Reader's cache shortcut."""
from vp_common_v2 import *
import fcntl

def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('eval_smoke_explicit_raw_v2')
        import torch,numpy as np
        from vp_model_v3 import Model,Reader
        from vlm_core import raw_features
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        source=ROOT/'runs/S226/real16_v1/segment00/COMPLETE.json';saved=torch.load(read(source)['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
        model=Model(saved['config']);model.restore_actor(saved['actor']);model.eval().requires_grad_(False)
        reader=Reader();meta=read(NV/'resources/DATA.json');records=[]
        folder=ROOT/'engineering/evaluation/dsw_eval_v1/S226/segment00/TRAIN'
        for i in meta['indices']['TRAIN'][:2]:
            row=dict(meta['rows'][i],domain='REAL',identity='REAL|'+meta['rows'][i]['token'])
            p=read(folder/'generation/cases'/row['token']/'COMPLETE.json');actual=np.load(p['array']['path']);item=reader.one(row)
            features=raw_features(row);assert '_language_prefix' not in features
            with torch.no_grad():
                h,_=model.hidden(features)
                replay=np.array([model.trajectory(h,item['aux'][None].cuda(),row['token'],n).float().cpu().numpy() for n in range(5)])
            error=float(np.max(np.abs(actual-replay)));assert error==0.,error
            records.append(dict(index=i,token=row['token'],max_raw_image_vs_cached_input_error=error,raw_feature_keys=sorted(features),five_noises=True))
        first=read(ROOT/'acceptance/UPDATED_VLM_EVALUATION_DSW_V1.json')
        assert read(first['raw_scoring']['path'])['status']=='PASS_UPDATED_VLM_REAL_TRAJECTORY_OFFICIAL_V2_RAW_SCORING'
        save(ROOT/'acceptance/UPDATED_VLM_EVALUATION_DSW_V2.json',dict(status='PASS_UPDATED_VLM_EVALUATION_DSW',
            records=records,model=ref(source),raw_scoring=first['raw_scoring'],engineering_only=True,
            supersedes='V1 Reader allowed frozen-input cache despite raw wording; V2 explicitly loads raw_features',
            full_population_actual_joint_EC_still_required=True,time=stamp()))
        print('UPDATED_VLM_EXPLICIT_RAW_IMAGE_EVAL_PASS',flush=True)
if __name__=='__main__':main()
