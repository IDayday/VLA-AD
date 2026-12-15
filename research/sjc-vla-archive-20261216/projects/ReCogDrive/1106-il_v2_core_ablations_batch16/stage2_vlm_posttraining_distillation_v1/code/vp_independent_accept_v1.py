"""Incremental independent scientific acceptance; no scheduling or model changes."""
from vp_common_v2 import *
import argparse

def scan():
    import numpy as np,pandas as pd
    from vp_segment_audit_v1 import main as segment_audit
    events=[]
    for p in sorted((ROOT/'runs').glob('S*/formal/segment*/COMPLETE.json')):
        exp=p.parents[2].name;s=int(p.parent.name[-2:])
        target=ROOT/'acceptance/segments'/f'{exp}_s{s:02d}_V1.json'
        if not target.exists():
            segment_audit(exp,s);events.append(dict(kind='SEGMENT_ACCEPTED',experiment=exp,segment=s))
    meta=None
    for p in sorted((ROOT/'evaluation').glob('S*/segment*/*/COMPLETE.json')):
        exp=p.parents[2].name;pop=p.parent.name;s=int(p.parents[1].name[-2:])
        target=ROOT/'acceptance/independent_populations'/f'{exp}_s{s:02d}_{pop}_V1.json'
        if target.exists():continue
        d=read(p);count={'TRAIN':85813,'TUNE':17475,'TEST':12146}[pop]
        assert d['status']=='PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION'
        assert d['scenes']==count and d['exact_actual_policy_joint_EC'] and d['test_not_for_training_selection']
        if meta is None:meta=read(NV/'resources/DATA.json')
        ids=np.array(sorted(meta['indices'][pop]));values=np.load(d['result']['path'])
        assert values.shape==(count,5) and np.isfinite(values).all() and sha(d['result']['path'])==d['result']['sha256']
        assert abs(float(values.mean())-d['ePDMS'])<1e-10
        assert np.max(abs(values.mean(0)-np.asarray(d['per_noise'])))<1e-10
        assert sha(d['source_model']['path'])==d['source_model']['sha256']
        for noise,csv in enumerate(d['CSVs']):
            assert sha(csv['path'])==csv['sha256']
            frame=pd.read_csv(csv['path'],float_precision='round_trip').sort_values('index')
            assert len(frame)==count and frame['index'].is_unique and np.array_equal(frame['index'],ids)
            assert np.max(abs(frame['score'].to_numpy()*100-values[:,noise]))<1e-10
            assert np.isfinite(frame['score']).all() and frame['score'].between(0,1).all()
        save(target,dict(status='PASS_INDEPENDENT_FULL_POPULATION_ARRAY_CSV_IDENTITY',experiment=exp,population=pop,segment=s,
             scenes=count,noises=5,ePDMS=d['ePDMS'],source=ref(p),actual_policy_joint_EC=True,TUNE_only_for_selection=True,time=stamp()))
        events.append(dict(kind='FULL_POPULATION_ACCEPTED',experiment=exp,segment=s,population=pop,ePDMS=d['ePDMS']))
    return events

def main(a):
    while True:
        events=scan()
        save(ROOT/'resources/independent_observer_v1/LIVE.json',dict(status='ACTIVE_INDEPENDENT_SEGMENT_AND_POPULATION_ACCEPTANCE',time=stamp(),pid=os.getpid(),events=events),replace=True)
        for event in events:print(json.dumps(event,ensure_ascii=False),flush=True)
        if a.once or (ROOT/'acceptance/ALL_18_AND_REPORT_COMPLETE.json').exists():return
        time.sleep(60)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');main(p.parse_args())
