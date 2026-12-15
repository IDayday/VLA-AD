"""S0-only original-image prefix: actual DSW/16-device numerical identity gate."""
from b21_common_v1 import *
import argparse,subprocess


def audit(scope):
    import numpy as np
    source=W/'1113-minimal_repair_workflow_cost_batch21/shared_prefix/raw_v2/COMPLETE.json'
    old=read(source);mapping=np.load(old['mapping'],mmap_mode='r');opened={}
    root=ROOT/('engineering/minimal_prefix_'+scope+'_v1')/'shard000'
    rows=[];indices=[];counts=dict(images=0,Base_G5_calls=0);train=set(read(NV/'resources/DATA.json')['indices']['TRAIN'])
    for path in sorted(root.glob('rank*/COMPLETE.json')):
        d=read(path);files={k:np.load(p,mmap_mode='r') for k,p in d['files'].items()}
        assert files['trajectories'].shape==(len(d['indices']),1,8,3)
        for j,i in enumerate(d['indices']):
            slot,offset=map(int,mapping[i])
            if slot not in opened:
                p=Path(old['shards'][slot]);opened[slot]={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in files}
            err={k:float(abs(files[k][j].astype(np.float64)-opened[slot][k][offset].astype(np.float64)).max()) for k in ['z','aux','scene','ego']}
            assert all(e<2e-4 for e in err.values()) and err['aux']<1e-6,(i,err)
            assert np.array_equal(files['mask'][j],opened[slot]['mask'][offset])
            is_train=i in train
            if is_train:
                e=float(abs(files['trajectories'][j,0]-opened[slot]['trajectories'][offset,0]).max())
                assert e<2e-4,(i,e)
            else:
                e=None;assert np.isnan(files['trajectories'][j]).all()
            rows.append(dict(index=i,errors=err,S0_trajectory_error=e,TRAIN=is_train));indices.append(i)
        for k in counts:counts[k]+=d['counts_current_attempt'][k]
    assert len(set(indices))==len(indices)==(8 if scope=='DSW' else 64)
    assert counts['images']==len(indices) and counts['Base_G5_calls']==len(indices)//2
    out=ROOT/'engineering'/('PREFIX_'+scope.upper()+'_V1.json')
    save(out,dict(status='PASS_B22_S0_RAW_PREFIX_DSW' if scope=='DSW' else 'PASS_B22_S0_RAW_PREFIX_ACTUAL16',
        time=stamp(),actual_devices=1 if scope=='DSW' else 16,scenes=len(indices),rows=rows,
        TRAIN_Base_only_S0=True,TUNE_no_Base_calls=True,counts=counts,
        identity_reference=ref(source),only_original_IL_and_Nav1_loaded=True,
        no_A_F_weights_or_TEST_inputs=True))
    print('B22_S0_ORIGINAL_PREFIX_GATE_PASS',scope,len(indices),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scope',choices=['DSW','real16']);a=p.parse_args()
    if a.scope=='real16':
        assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==16
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_s0_prefix_v1.py'),'pool','--scope','real16','--processes','2'],check=True)
    audit(a.scope)
