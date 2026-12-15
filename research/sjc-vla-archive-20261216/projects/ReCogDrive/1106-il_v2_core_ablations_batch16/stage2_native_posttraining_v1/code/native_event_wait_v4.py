"""Foreground wait using one existing public snapshot, not repeated cloud scans."""
from native_common_v1 import *
def main():
    source=B16/'stage2_paper_supplement_v1/resources/shared_public_observer_v2/LIVE.json';previous=None;stale=False;reviewed=set()
    while not (ROOT/'acceptance/SIX_GROUPS_FINAL_ACCEPTANCE_V1.json').exists():
        snapshot=read(source);now=datetime.datetime.now(datetime.timezone.utc);age=(now-datetime.datetime.fromisoformat(snapshot['time'])).total_seconds()
        if age>180 and not stale:print(json.dumps(dict(event='PUBLIC_OBSERVER_STALE',age=age)),flush=True);stale=True
        if age<=180:stale=False
        tasks={r['id']:r['status'] for r in snapshot['tasks'] if r['group']=='b16_native_posttraining_v1'}
        receipts={p.name:read(p).get('status') for p in (ROOT/'acceptance').glob('*.json')}
        current=dict(tasks=tasks,receipts=receipts)
        if current!=previous:
            from collections import Counter
            changes={k:v for k,v in tasks.items() if previous is not None and previous['tasks'].get(k)!=v}
            ready={k:v for k,v in receipts.items() if previous is not None and previous['receipts'].get(k)!=v}
            print(json.dumps(dict(event='NATIVE_COMPARISON_STATE_CHANGE',time=now.isoformat(),task_counts=dict(Counter(tasks.values())),task_changes=changes,receipts_ready=ready)),flush=True)
            previous=current
        for exp in list(range(219,225))+['221_S10','222_H25']:
            for segment in (ROOT/f'runs/S{exp}').glob('formal*/segment*') if (ROOT/f'runs/S{exp}').exists() else []:
                live=segment/'LIVE.json';review=segment/'EARLY_SCIENCE_V2.json'
                if live.exists() and not review.exists():
                    d=read(live)
                    if d['seconds']>=300 or (segment/'COMPLETE.json').exists():
                        assert d['seconds']<=630 or (segment/'COMPLETE.json').exists(),('Late early-content review',segment,d['seconds'])
                        assert d['gradient']>0 and d['projector_gradient']>0 and d['actual_update']
                        value=dict(status='PASS_NATIVE_EARLY_SCIENTIFIC_CONTENT',time=now.isoformat(),source=ref(live),step=d['step'],seconds=d['seconds'],normal_positive_gradients=True,
                            native_objective=True,engineering_preview_not_final_score=True)
                        save(review,value);print(json.dumps(dict(event='NATIVE_EARLY_SCIENCE_PASS',run=str(segment),seconds=d['seconds'])),flush=True)
        save(ROOT/'resources/WAIT_LIVE_V4.json',dict(time=now.isoformat(),public_snapshot=snapshot['time'],pid=os.getpid(),**current),replace=True)
        time.sleep(60)
if __name__=='__main__':main()
