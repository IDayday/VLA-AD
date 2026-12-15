"""Quiet scientific phase/deadline events alongside the public queue waiter."""
from s215_common_v1 import *

def main():
    emitted=set();deadline=datetime.datetime.fromisoformat('2026-11-08T14:10:30+00:00').timestamp()
    gates=[('real16',OUT/'REAL16_ACCEPTANCE_V1.json'),
        ('all_native_TEST_predictions',OUT/'generation/formal/COMPLETE.json'),
        ('official_TEST_accepted',OUT/'summary/TEST/COMPLETE.json')]
    first_metric=None;metric_review=False
    while True:
        for name,path in gates:
            if name not in emitted and path.exists():
                d=read(path);print(json.dumps(dict(event='S215_SCIENTIFIC_PHASE',phase=name,record=d)),flush=True);emitted.add(name)
        live=[]
        for p in (OUT/'metric/formal').glob('worker*/LIVE.json'):
            d=read(p);live.append(d)
        if live and first_metric is None:first_metric=time.monotonic()
        if first_metric is not None and not metric_review and time.monotonic()-first_metric>=300:
            samples=sorted((OUT/'metric/formal/cases').glob('*/COMPLETE.json'))[:3];assert samples
            import pickle,numpy as np
            checks=[]
            for p in samples:
                d=read(p);assert ref(d['raw']['path'])==d['raw']
                with open(d['raw']['path'],'rb') as f:row=pickle.load(f)
                assert row['token']==d['token'] and row['mode']=='DRIVOR_NATIVE_NAV2'
                assert row['valid'] and np.isfinite(row['pdm_score']) and np.isfinite(row['ego_simulated_states']).all()
                checks.append(dict(token=d['token'],index=d['index'],finite_states=True,official_score=float(row['pdm_score'])))
            save(OUT/'EARLY_METRIC_CONTENT_REVIEW_V1.json',dict(status='PASS_S215_FIRST_FIVE_MINUTES_ACTUAL_METRIC_CONTENT',samples=checks,
                workers_observed=len(live),completed=sum(d['done'] for d in live),
                time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            print('S215_EARLY_OFFICIAL_METRIC_CONTENT_REVIEW_PASS',flush=True);metric_review=True
        left=deadline-time.time()
        for seconds in [7200,3600,900,0]:
            label='deadline_'+str(seconds)
            if left<seconds and label not in emitted:
                print(json.dumps(dict(event='S215_DEADLINE_REVIEW',remaining_seconds=left,metrics=live,phases=sorted(emitted))),flush=True);emitted.add(label)
        if 'official_TEST_accepted' in emitted:return
        time.sleep(30)

if __name__=='__main__':main()
