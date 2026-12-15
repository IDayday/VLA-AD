"""Read every original log once; freeze current camera/state inputs and identity."""
from native_nav2_common_v1 import *
import pickle,concurrent.futures,numpy as np,argparse

def one(job):
    raw,cases=job;frames=pickle.loads(Path(raw).read_bytes());out=[]
    for c in cases:
        f=frames[c['frame_index']];assert f['token']==c['token'];paths=[]
        for camera in CAMERAS:
            p=Path(f['cams'][camera]['data_path']);p=p if p.is_absolute() else Path(c['sensor_root'])/p;assert p.is_file(),p;paths.append(str(p))
        state=np.asarray(f['ego_dynamic_state'],np.float32);cmd=np.asarray(f['driving_command'],np.float32);assert state.shape==cmd.shape==(4,)
        out.append(dict(index=c['global_index'],token=c['token'],population=c['population'],session=c['session'],images=paths,ego11=np.r_[np.zeros(3,np.float32),state,cmd].tolist(),raw_path=raw,frame_index=c['frame_index']))
    return out
def main(a):
    setup('input_manifest');contract=read(W/'1106-il_v2_expert_commonality_batch17/stage2_k32/provenance/INPUT_CONTRACT_V1.json');cases=read(contract['cases']['path'])['cases'];by={}
    for c in cases:by.setdefault(c['raw_path'],[]).append(c)
    allrows=[]
    with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
        for n,rows in enumerate(pool.map(one,sorted(by.items()),chunksize=1),1):
            allrows.extend(rows)
            if n%32==0:progress(n,len(by),'official_Nav2_camera_and_state_manifest')
    allrows.sort(key=lambda r:r['index']);assert [r['index']for r in allrows]==list(range(115434));meta=read(contract['data_manifest']['path']);assert [r['token']for r in allrows]==meta['tokens']
    atomic(D/'INPUTS.json',dict(status='FROZEN_OFFICIAL_NAV2_CURRENT_INPUTS',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=allrows,indices=meta['indices'],cameras_in_official_feature_order=CAMERAS,source_contract=ref(W/'1106-il_v2_expert_commonality_batch17/stage2_k32/provenance/INPUT_CONTRACT_V1.json'),source_cases=contract['cases'],no_future_or_GT_as_scorer_input=True),True)
    print('OFFICIAL_NAV2_INPUTS_READY',len(allrows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);main(p.parse_args())
