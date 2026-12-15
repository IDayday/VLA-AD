"""Independent actual update/exposure/freeze-scope checks of one completed segment."""
from vp_common_v2 import *
import argparse
def main(exp,segment):
    import numpy as np
    p=ROOT/'runs'/exp/'formal'/f'segment{segment:02d}/COMPLETE.json';d=read(p);cfg=d['config']
    assert d['status']=='COMPLETE_VLM_TRAINING_SEGMENT' and d['world']==16 and not d['engineering_only']
    assert d['steps']==cfg['segment_steps'] and d['completed_updates']==(segment+1)*cfg['segment_steps']
    data=read(ROOT/'manifests/DATA.json');allowed={r['global_index'] for r in data['real']};hard={data['real'][i]['global_index'] for i in data['hard_offsets']}
    arrays=[]
    for rank in range(16):
        stat=d['rank_statistics'][rank];a=np.load(stat['exposure_file']['path'])
        expected=cfg['segment_steps']*cfg['global_batch']//16
        assert stat['rank']==rank and stat['actual_updates']==cfg['segment_steps'] and a.shape==(expected,2) and stat['exposure']['total']==expected
        assert set(a[:,0])<=allowed and set(a[a[:,1]==1,0])<=hard and set(a[:,1])<={0,1}
        arrays.append(a)
    a=np.concatenate(arrays);total=cfg['segment_steps']*cfg['global_batch'];assert len(a)==total
    expected_hard=total//2 if cfg['sampling']=='H50' else 0;assert int(a[:,1].sum())==expected_hard
    assert len({x['actor_digest'] for x in d['rank_statistics']})==1
    init=read(p.parent/'INITIALIZATION.json');assert init['world']==16 and init['config']==cfg
    if segment==0:
        for rank in range(16):
            e=read(p.parent/f'rank{rank:02d}_E0.json');assert e['hidden_error']<1e-4 and e['trajectory_error']<2e-4
    destination=ROOT/'acceptance/segments'/f'{exp}_s{segment:02d}_V1.json'
    save(destination,dict(status='PASS_VLM_COMPLETED_SEGMENT_UPDATE_EXPOSURE_AND_SCOPE',experiment=exp,segment=segment,source=ref(p),
         actual_updates=cfg['segment_steps'],exposures=len(a),source_NAT=total-expected_hard,source_HARD=expected_hard,
         actual_hard_exposures=int(np.isin(a[:,0],list(hard)).sum()),unique_scenes=len(set(a[:,0])),all_rank_actor_digests_equal=True,
         maximum_peak_GiB=max(x['peak_GiB'] for x in d['rank_statistics']),no_TUNE_or_TEST_used=True,time=stamp()))
    print('VLM_SEGMENT_INDEPENDENT_AUDIT_PASS',exp,segment,len(a),'HARDsource',expected_hard,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--segment',type=int,default=0);a=p.parse_args();main(a.experiment,a.segment)
