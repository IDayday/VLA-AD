"""Actual 16 GPUs, two raw-input workers each; reference parity and single ownership."""
from b21_common_v1 import *
import subprocess

def main():
    import numpy as np
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b21_prefix_pool_v1.py'),'pool','--scope','real16','--processes','2'],check=True)
    data=read(NV/'resources/DATA.json');cfg=read(REPRO/'METHOD_SPEC.json')['config'];proof=read(cfg['driver_conditions']);mapping=np.load(proof['mapping'],mmap_mode='r')
    scene=np.load(W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1/scene.npy',mmap_mode='r');ego=np.load(W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1/ego.npy',mmap_mode='r')
    rows=[]
    for rank in range(32):
        folder=ROOT/f'engineering/prefix_real16_v1/shard000/rank{rank:03d}';row=read(folder/'COMPLETE.json');assert len(row['indices'])==1
        i=row['indices'][0];shard,off=map(int,mapping[i]);errors={}
        for key in ['z','mask','aux']:
            a=np.load(folder/(key+'.npy'),mmap_mode='r')[0];b=np.load(Path(proof['shards'][shard])/(key+'.npy'),mmap_mode='r')[off]
            errors[key]=float(abs(a.astype(np.float64)-b).max());assert errors[key]==0.,(i,key,errors[key])
        se=float(abs(np.load(folder/'scene.npy')[0]-scene[i,:16]).max());ee=float(abs(np.load(folder/'ego.npy')[0]-ego[i]).max())
        assert se<2e-4 and ee<2e-4
        pop='TRAIN' if i in data['indices']['TRAIN'] else 'TUNE';case=data['rows'][i]
        p=read(NV/'il_baseline/predictions'/pop/case['token']/'COMPLETE.json');plans=np.load(folder/'trajectories.npy')[0]
        pe=float(abs(plans-np.load(p['artifact']['path'])['trajectories']).max());assert pe<2e-4
        rows.append(dict(index=i,rank=rank,errors=errors,scene_error=se,ego_error=ee,trajectory_error=pe))
    assert len({r['index'] for r in rows})==32
    save(ROOT/'engineering/PREFIX_REAL16_V1.json',dict(status='PASS_B21_TRUE16_RAW_PREFIX_TWO_PROCESS_AND_FIVE_NOISE_PARITY',time=stamp(),rows=rows,
        devices=16,processes=32,raw_front_only=True,updated_original_parameters=0))
    print('B21_RAW_PREFIX_TRUE16_PASS',32,flush=True)

if __name__=='__main__':main()
