"""Actual16 short native/optimized update + same-state restart; all assets private."""
from b22_optsft_common_v1 import *
import subprocess

def main():
    import torch,numpy as np
    gate=read(ROOT/'engineering/actual16_compare_v1/COMPLETE.json')
    assert gate['status'].startswith('PASS_ACTUAL16')
    assert read(ROOT/'engineering/DSW_SHORT_UPDATES_AND_RESUME_V1.json')['status'].startswith('PASS_')
    caps=read(ROOT/'engineering/NUMERICAL_CAPS_BEFORE_QUALITY_V1.json')['caps'];rows=[]
    for sampling in ['NAT','BAL']:
        group='B22-OPT-SFT-'+sampling;cfg=ROOT/'configs'/group/'REAL16_SHORT_V2.json'
        if not cfg.exists():save(cfg,dict(read(ROOT/'configs'/group/'FORMAL_V1.json'),trial='REAL16_SHORT_V2'))
        chosen=gate['chosen'][sampling];backend='native' if chosen==0 else 'optimized';mb=chosen or 1
        checkpoints=[]
        for scope,implementation,micro,targets in [('real16_native','native',1,[8]),('real16_optimized',backend,mb,[8]),('real16_split',backend,mb,[4,8])]:
            for target in targets:
                prior=ROOT/'runs'/group/'REAL16_SHORT_V2'/scope/'LATEST.json'
                if prior.exists() and read(prior)['completed_updates']>=target:
                    record=read(prior);assert sha(record['weights']['path'])==record['weights']['sha256']
                    saved=torch.load(record['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
                    assert saved['config']==read(cfg) and saved['world']==16
                    assert saved['execution']==dict(backend=implementation,microbatch=micro)
                    del saved;continue
                subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_optsft_train_v3.py'),'pool','--group',group,
                    '--trial','REAL16_SHORT_V2','--scope',scope,'--backend',implementation,'--microbatch',str(micro),'--target',str(target),'--attempt-tag','to'+str(target)],check=True)
            checkpoints.append(read(ROOT/'runs'/group/'REAL16_SHORT_V2'/scope/'LATEST.json'))
        models=[torch.load(v['weights']['path'],map_location='cpu',weights_only=False,mmap=True) for v in checkpoints]
        for name,i in [('native_vs_optimized',1),('optimized_uninterrupted_vs_resumed',2)]:
            x=models[0 if i==1 else 1];y=models[i]
            assert x['completed_updates']==y['completed_updates']==8 and x['world']==y['world']==16
            assert x['sampling']==y['sampling'] and x['scheduler']==y['scheduler'] and x['scaler']==y['scaler']
            for rank in range(16):
                for key in ['torch','cuda']:assert torch.equal(x['rank_rng'][rank][key],y['rank_rng'][rank][key])
                assert x['rank_rng'][rank]['python']==y['rank_rng'][rank]['python']
                assert all(np.array_equal(a,b) if isinstance(a,np.ndarray) else a==b for a,b in zip(x['rank_rng'][rank]['numpy'],y['rank_rng'][rank]['numpy']))
            error=max(float((x['actor'][key]-y['actor'][key]).abs().max()) for key in x['actor'])
            assert error<=caps['updated_parameter_max_abs'],(sampling,name,error)
            assert x['optimizer']['param_groups']==y['optimizer']['param_groups']
            moments={}
            for key,cap in [('exp_avg','Adam_first_moment_relative_L2'),('exp_avg_sq','Adam_second_moment_relative_L2')]:
                num=0.;den=0.
                for pid,v in x['optimizer']['state'].items():
                    assert torch.equal(v['step'],y['optimizer']['state'][pid]['step'])
                    a=v[key].double();b=y['optimizer']['state'][pid][key].double();num+=float((a-b).square().sum());den+=float(a.square().sum())
                moments[key]=(num/max(den,1e-30))**.5;assert moments[key]<=caps[cap],(sampling,name,key,moments[key])
            rows.append(dict(sampling=sampling,comparison=name,max_parameter_abs=error,moment_relative_L2=moments,
                all16_RNG_and_scaler_equal=True,sampling_cursor_and_LR_equal=True,public_original_start=True))
    save(ROOT/'acceptance/REAL16_SHORT_UPDATES_AND_RESUME_V3.json',dict(status='PASS_ACTUAL16_NATIVE_OPTIMIZED_SHORT_UPDATES_AND_RESUME',
        time=stamp(),rows=rows,engineering_throughput_gate=ref(ROOT/'engineering/actual16_compare_v1/COMPLETE.json'),
        actual_devices=16,DSW_not_substituted_for_actual16=True,no_engineering_weights_for_formal=True))
    print('B22_OPTSFT_ACTUAL16_RESUME_PASS',rows,flush=True)

if __name__=='__main__':main()
