"""No GT, learned subspace, main D0, or repair-score access in this constructor."""
from pathlib import Path
import collections,datetime,hashlib,json,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;W=B16.parent

def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False)

def main():
    physical=read(B16/'resources/PHYSICAL_INPUTS.json')
    cache=read(physical['driver_conditions']['path']);manifest=read(physical['cases']['path'])
    cases=manifest['cases'];train=[(i,c) for i,c in enumerate(cases) if c['population']=='TRAIN']
    assert len(train)==85813
    selected=sorted(train,key=lambda r:hashlib.sha256(('b16-s213-natural-TRAIN|'+r[1]['token']).encode()).digest())[:1024]
    mapping=np.load(cache['mapping'],mmap_mode='r');opened=collections.OrderedDict();squares=0.;coordinates=0;rows=[]
    for index,case in selected:
        shard,offset=map(int,mapping[index])
        if shard not in opened:
            path=Path(cache['shards'][shard]);opened[shard]={k:np.load(path/(k+'.npy'),mmap_mode='r') for k in ['z','mask']}
            if len(opened)>24:opened.popitem(last=False)
        z=opened[shard]['z'][offset];mask=opened[shard]['mask'][offset].astype(bool)
        assert z.shape[-1]==384 and mask.shape==z.shape[:-1] and mask.any()
        values=z[mask].astype(np.float64);assert np.isfinite(values).all()
        ss=float(np.square(values).sum());squares+=ss;coordinates+=values.size
        rows.append(dict(index=index,token=case['token'],valid_tokens=int(mask.sum()),coordinates=values.size,squared_sum=ss))
    scale=float(np.sqrt(squares/coordinates));assert np.isfinite(scale) and scale>0
    scale_path=ROOT/'resources/S213_BASE_SCALE_V1.json'
    save(scale_path,dict(status='FROZEN_S213_NATURAL_BASE_INTERFACE_GLOBAL_RMS',
        scenes=1024,scale=scale,squared_sum=squares,coordinates=coordinates,rows=rows,
        driver_conditions=physical['driver_conditions'],cases=physical['cases'],
        hash_rule='sha256(b16-s213-natural-TRAIN|token), first1024',
        includes_all_valid_tokens_and_384_coordinates=True,no_failure_or_GT_or_reward_filter=True))
    libraries=[]
    for seed in [2026110881,2026110882,2026110883]:
        rng=np.random.default_rng(seed);u=rng.normal(size=(32,384));u/=np.linalg.norm(u,axis=1,keepdims=True)
        logs=rng.uniform(-4.,0.,32);rho=10.**logs
        values=np.vstack([np.zeros(384),rho[:,None]*scale*np.sqrt(384.)*u]).astype(np.float32)
        assert values.shape==(33,384) and not values[0].any() and np.isfinite(values).all()
        variant=f'S213_INDEPENDENT_RANDOM384_RANDOM_SCALE_C{seed}'
        folder=B16/'libraries/NEW'/variant;folder.mkdir(parents=True,exist_ok=False)
        arrays=folder/'LIBRARY.npz';np.savez(arrays,delta=values,unit_directions=u,rho=rho,log10rho=logs)
        metadata=dict(status='FROZEN_B16_FIXED_CENTRE_LIBRARY',branch='NEW',variant=variant,
            kind='S213_FULL_RANDOM384_RANDOM_MAGNITUDE',K=32,dimension=384,construction_seed=seed,
            training_seed=20261027,dose=1.,D0=None,native_alpha=None,native_cap_D0=None,
            physical_RMS=np.sqrt(np.square(values[1:].astype(float)).mean(1)).tolist(),
            artifact=ref(arrays),source_scale=ref(scale_path),operator_family='independent fixed random384 bias, independent random magnitude',
            legacy_library_status_is_IO_schema_only=True,no_GT_direction_or_GT_magnitude=True,
            no_D48_projection=True,no_main_alpha_lambda_or_cap=True,no_score_used_in_construction=True,
            rho_distribution='log10 uniform[-4,0]',all_construction_seeds_retained=True)
        path=folder/'COMPLETE.json';save(path,metadata);libraries.append(str(path.resolve()))
    save(ROOT/'resources/S213_LIBRARIES_V1.json',dict(status='FROZEN_THREE_S213_FULL_RANDOM_LIBRARIES',
        libraries=libraries,source_scale=ref(scale_path),constructor=ref(Path(__file__)),
        time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print('S213_ALL_THREE_RANDOM_LIBRARIES_FROZEN',scale,flush=True)

if __name__=='__main__':main()
