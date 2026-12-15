"""Wait on the single public snapshot; inspect own real outputs, no API polls."""
from half_common_v1 import *
import math,subprocess,fcntl

GROUP='b16_s225_half_strength_v1'
PUBLIC=S/'resources/shared_public_observer_v2/LIVE.json'

def early_feedback(task,elapsed):
    import numpy as np
    ident=task['id'];target=ROOT/'acceptance/early'/(ident+'.json')
    if target.exists():return
    spec=read(Path('/mnt/workspace/compute-pool/pools/main/tasks')/(ident+'.json'))
    argv=spec['argv'];shard=int(argv[argv.index('--pool')+1]);i=shard*64
    lib=read(ROOT/'library/LIBRARY.json');meta=read(read(B16/'resources/PHYSICAL_INPUTS.json')['cases']['path']);row=meta['cases'][i]
    folder=B16/'feedback/S2'/lib['variant']/'K32/formal/cases'/row['token'];case=read(folder/'COMPLETE.json');z=np.load(case['arrays']['path'])
    unit=np.load(lib['artifact']['path'])['delta'];assert case['index']==i and case['K']==32 and case['doses']==[.5]
    assert case['library']==ref(ROOT/'library/LIBRARY.json') and np.array_equal(z['delta'][0],unit)
    assert z['trajectories'].shape==(1,33,5,8,3) and np.isfinite(z['trajectories']).all()
    assert z['components'].shape==(1,33,5,6) and np.isfinite(z['components']).all()
    assert z['states'].dtype==np.float64 and np.isfinite(z['states']).all()
    assert np.max(abs(np.sqrt(np.mean(z['delta'][0,1:].astype(np.float64)**2,axis=1))-lib['D0']))<1e-7
    save(target,dict(status='PASS_S225_FORMAL_FEEDBACK_EARLY_CONTENT',task=ident,elapsed_seconds=elapsed,
        actual_case=ref(folder/'COMPLETE.json'),library=ref(ROOT/'library/LIBRARY.json'),
        actual_original_G_33_candidates_five_noises=True,exact_half_physical_RMS=True,float64_policy_states=True))
    print(json.dumps(dict(event='S225_EARLY_ACTUAL_FEEDBACK_PASS',task=ident,index=i)),flush=True)

def early_training(task,elapsed):
    ident=task['id'];target=ROOT/'acceptance/early'/(ident+'.json')
    if target.exists():return
    cfg=read(ROOT/'config/S225_K32_L05.json');kind='runs' if 'A3_train' in ident else 'scorers';folder=Path(cfg['workflow_root'])/kind/cfg['name']/'formal';sources=[]
    for epoch in range(1,5):
        p=folder/f'epoch{epoch}/COMPLETE.json'
        if p.exists():sources.extend(read(p).get('trace',[]))
        p=folder/f'epoch{epoch}/LIVE.json'
        if p.exists():sources.append(read(p))
    p=folder/'LIVE.json'
    if p.exists():sources.append(read(p))
    traces=[x for x in sources if 'gradient' in x and 'loss' in x]
    if not traces:return
    assert all(math.isfinite(x['loss']) and math.isfinite(x['gradient']) for x in traces)
    assert any(x['gradient']>0 for x in traces)
    save(target,dict(status='PASS_S225_MATCHED_TRAINING_EARLY_CONTENT',task=ident,elapsed_seconds=elapsed,
        config=ref(ROOT/'config/S225_K32_L05.json'),finite_actual_losses_and_nonzero_gradients=True,trace=traces[-3:]))
    print(json.dumps(dict(event='S225_EARLY_TRAINING_PASS',task=ident)),flush=True)

def main():
    lock=(ROOT/'resources/MONITOR.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prior={};known_alerts=set();count=0
    print('S225_HALF_STRENGTH_MONITOR_ACTIVE',os.getpid(),flush=True)
    while True:
        now=datetime.datetime.now(datetime.timezone.utc);public=read(PUBLIC)
        age=(now-datetime.datetime.fromisoformat(public['time'])).total_seconds()
        alerts=list(public.get('alerts',[]))
        if age>180:alerts.append(dict(code='PUBLIC_OBSERVER_CACHE_STALE',subject='shared_observer',age_seconds=age))
        keys=set()
        for alert in alerts:
            key=(alert.get('code'),alert.get('subject'));keys.add(key)
            if key not in known_alerts:print(json.dumps(dict(event='S225_PUBLIC_FACILITY_ALERT',time=now.isoformat(),public_snapshot=public['time'],alert=alert)),flush=True)
        known_alerts=keys
        tasks=[x for x in public['tasks'] if x['group']==GROUP];states={x['id']:x['status'] for x in tasks};counts={}
        for task in tasks:
            ident,status=task['id'],task['status'];counts[status]=counts.get(status,0)+1
            if status in ['RUNNING','COMPLETE']:
                start=Path('/mnt/workspace/compute-pool/pools/main/claims')/ident/'STARTED.json'
                if start.exists():
                    elapsed=(now-datetime.datetime.fromisoformat(read(start)['time'])).total_seconds()
                    if elapsed>=300 or status=='COMPLETE':
                        if '_feedback_p' in ident:early_feedback(task,elapsed)
                        elif 'A3_train' in ident or 'F_train_evaluate' in ident:early_training(task,elapsed)
        changes={k:v for k,v in states.items() if prior.get(k)!=v and v in ['RUNNING','COMPLETE','FAILED','INVALID']}
        if changes:print(json.dumps(dict(event='S225_TASK_STATE_CHANGE',time=public['time'],counts=counts,changes=changes)),flush=True)
        live=dict(status='ACTIVE_S225_HALF_STRENGTH_FOREGROUND_WAIT',time=now.isoformat(),pid=os.getpid(),public_snapshot=public['time'],task_counts=counts,states=states,
                  original_six_only=True,no_additional_public_or_cloud_scans=True)
        temp=ROOT/'resources/HALF_WAIT_LIVE_V1.tmp';temp.write_text(json.dumps(live,ensure_ascii=False)+'\n');os.replace(temp,ROOT/'resources/HALF_WAIT_LIVE_V1.json')
        accepted=ROOT/'accepted/B16_S225_K32_L05_S20261027.json'
        if accepted.exists():
            assert read(accepted)['status']=='PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
            print('S225_FULL_HALF_STRENGTH_WORKFLOW_SCIENTIFICALLY_ACCEPTED_REPORT_PENDING',flush=True);break
        prior=states;time.sleep(60)

if __name__=='__main__':main()
