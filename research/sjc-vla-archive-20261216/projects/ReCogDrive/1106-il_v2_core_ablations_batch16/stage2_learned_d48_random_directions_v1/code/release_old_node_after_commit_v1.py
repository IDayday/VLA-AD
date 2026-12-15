"""One explicitly authorized node release after its frozen feedback shard commits."""
from pathlib import Path
import concurrent.futures, datetime, importlib.util, json, os, subprocess, sys, time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resources/resource_expansion_20261115_v1/release_old'
TARGET='dlc3t5n2jigvd2dv';NODE=TARGET+'-master-0'
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool,atomic,stamp
from poollib.worker import own_unfinished
POOL=Pool(Path('/mnt/workspace/compute-pool/pools/main'))
sys.path.insert(0,'/mnt/workspace/dlc-job-monitor')
from wait_for_jobs import get_job,observation


def read(p):
    for n in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if n==7:raise
            time.sleep(min(3,.2*2**n))


def cloud():
    raw=get_job(os.environ.get('REGION','cn-wulanchabu'),TARGET,10)
    safe=observation(TARGET,raw,os.environ.get('PAI_WORKSPACE_ID'))
    safe.update({k:raw[k] for k in ['GmtRunningTime','GmtFinishTime','JobMaxRunningTimeMinutes'] if k in raw})
    return safe


def verify(task):
    result=read(POOL.path/'results'/(task+'.json'));assert result['status']=='COMPLETE'
    start=read(POOL.path/'claims'/task/'STARTED.json');assert start['owner']['instance_id']==TARGET
    cmd=start['command'];library=read(cmd[cmd.index('--library')+1]);shard=int(cmd[cmd.index('--pool')+1]);world=int(cmd[cmd.index('--world')+1])
    assert task.startswith('b16_s255_') and world==1024 and library['K']==32
    folder=ROOT.parent/'feedback'/library['branch']/library['variant']/'K32/formal'
    workers=[read(folder/f'workers/rank{r:03d}/COMPLETE.json') for r in range(shard*64,(shard+1)*64)]
    assert len({r['physical_device'] for r in workers})==16
    indices=[i for r in range(shard*64,(shard+1)*64) for i in range(r,115434,world)]
    assert sum(r['scenes'] for r in workers)==len(indices)
    cases=read(read(ROOT.parent/'resources/PHYSICAL_INPUTS.json')['cases']['path'])['cases']
    def exists(i):
        p=folder/'cases'/cases[i]['token']
        return (p/'COMPLETE.json').is_file() and (p/'OUTPUTS.npz').is_file()
    with concurrent.futures.ThreadPoolExecutor(16) as ex:assert all(ex.map(exists,indices))
    expected=np.load(library['artifact']['path'])['delta'];sample=[]
    for i in indices[:4]:
        p=folder/'cases'/cases[i]['token']/'COMPLETE.json';d=read(p);z=np.load(d['arrays']['path'])
        assert d['index']==i and z['trajectories'].shape==(1,33,5,8,3)
        assert np.array_equal(z['delta'][0],expected) and np.isfinite(z['terms']).all() and np.isfinite(z['components']).all()
        sample.append(str(p))
    launch=read(folder/'launches'/task/'COMPLETE.json');assert launch['devices']==16 and launch['workers']==64
    return dict(task=task,scenes=len(indices),all_expected_receipts_and_arrays_exist=True,all_64_workers_complete=True,physical_devices=16,content_samples=sample,
        result=result,start=start,launch=launch)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    auth=read(OUT/'AUTHORIZATION.json');assert auth['release_only']==TARGET and auth['enabled']
    initial=read(POOL.path/'nodes'/NODE/'LIVE.json');assert initial['instance_id']==TARGET and initial['status'] in ['DRAINING','DRAINED']
    tasks=[t['id'] for t in initial['tasks']];atomic(OUT/'DRAIN_INITIAL.json',initial)
    while True:
        live=read(POOL.path/'nodes'/NODE/'LIVE.json')
        atomic(OUT/'LIVE.json',dict(status='WAITING_INFLIGHT_COMMIT',time=stamp(),pid=os.getpid(),tasks=[t['id'] for t in live['tasks']]))
        if live['status']=='DRAINED' and not live['tasks'] and not live.get('unresolved') and live.get('idle_fill',{}).get('pid') is None:break
        time.sleep(15)
    assert not own_unfinished(POOL,NODE)
    verification=[verify(task) for task in tasks]
    atomic(OUT/'SCIENTIFIC_COMMIT_ACCEPTANCE.json',dict(status='PASS_INFLIGHT_SHARD_COMPLETE_AND_PERSISTED',time=stamp(),target=TARGET,verified=verification))
    before=cloud();assert before['status']=='Running';atomic(OUT/'CLOUD_BEFORE.json',before)
    metric=read(POOL.path/'nodes'/NODE/'LIFETIME_UTILIZATION.json')
    atomic(OUT/'LIFETIME_BEFORE_RELEASE.json',metric)
    binding=read(POOL.path/'bindings'/(NODE+'.json'));assert binding['instance_id']==TARGET and binding['status']=='BOUND'
    atomic(OUT/'STOP_INTENT.json',dict(status='USER_EXPLICIT_RELEASE_AFTER_COMMIT',time=stamp(),release_only=TARGET,
        new_replacement_authorized=True,old_no_release_instruction_superseded=True,other_nodes_untouched=True,
        no_artificial_fill_delay_for_current_explicit_replacement=True,metric=metric))
    if (OUT/'STOP_RESPONSE.json').exists() or (OUT/'STOP_RESPONSE_UNKNOWN.json').exists():raise RuntimeError('Do not repeat a previous StopJob request')
    spec=importlib.util.spec_from_file_location('explicit_cloud_transport',str(ROOT.parent.parent/'1016-rl_representation_analysis/code/cloud_api.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    try:
        reply=mod.request('pai-dlc','2020-12-03','StopJob','POST','/api/v1/jobs/'+TARGET+'/stop')
        atomic(OUT/'STOP_RESPONSE.json',dict(time=stamp(),response={k:reply[k] for k in ['JobId','RequestId','Code'] if k in reply}))
    except Exception as e:atomic(OUT/'STOP_RESPONSE_UNKNOWN.json',dict(time=stamp(),error_type=type(e).__name__,no_blind_retry=True))
    deadline=time.monotonic()+600
    while time.monotonic()<deadline:
        value=cloud();atomic(OUT/'CLOUD_LATEST.json',value)
        if value['status'] in ['Stopped','Succeeded','Failed'] and value.get('GmtFinishTime'):break
        time.sleep(10)
    else:raise RuntimeError('Cloud stop not confirmed; no second StopJob issued')
    reply=subprocess.run(['/mnt/workspace/compute-pool/bin/pool','node','retire',NODE,'--confirm-stopped'],text=True,capture_output=True,check=True)
    atomic(OUT/'RETIRED.json',dict(time=stamp(),reply=json.loads(reply.stdout)))
    atomic(OUT/'COMPLETE.json',dict(status='PASS_USER_AUTHORIZED_OLD_NODE_COMMITTED_AND_RELEASED',time=stamp(),released=TARGET,
        scientific_commit=str(OUT/'SCIENTIFIC_COMMIT_ACCEPTANCE.json'),cloud_terminal=value,old_average_utilization=metric['average_lower_bound_percent'],
        other_nodes_not_released=True,remaining_jobs_continue_in_shared_queue=True))
    print(json.dumps(dict(event='OLD_NODE_RELEASE_COMPLETE',time=stamp(),released=TARGET,scenes=sum(v['scenes'] for v in verification))),flush=True)


if __name__=='__main__':main()
