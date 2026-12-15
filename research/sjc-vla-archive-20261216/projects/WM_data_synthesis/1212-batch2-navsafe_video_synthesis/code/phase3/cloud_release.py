"""Release only the three job IDs expressly authorized for this bounded window."""
import argparse,datetime,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,'/mnt/workspace/compute-pool')
sys.path.insert(0,'/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/code')
from poollib.common import read,atomic,age
from cloud_api import request
ALLOWED={'dlcm5crnvab9d4pd','dlc1lm9slngzahc4','dlc1tdyfbfyzmun6'}
POOL=Path('/mnt/workspace/compute-pool/pools/main')
def release(job,output):
    if job not in ALLOWED:raise ValueError('Job has no release authorization')
    node=job+'-master-0';output=Path(output);output.mkdir(parents=True,exist_ok=True)
    binding=read(POOL/'bindings'/(node+'.json'))
    if binding['instance_id']!=job:raise ValueError('Binding differs')
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','node','drain',node],check=True,stdout=subprocess.DEVNULL)
    live=read(POOL/'nodes'/node/'LIVE.json')
    if live.get('tasks') or live.get('unresolved') or age(live['time'])>180:
        raise ValueError('Node is not confirmed empty and fresh')
    current=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
    if current['JobId']!=job:raise ValueError('Cloud job differs')
    if current['Status'] not in ['Stopped','Succeeded','Failed','Stopping']:
        atomic(output/'stop-request.json',dict(job=job,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),before=current['Status']))
        result=request('pai-dlc','2020-12-03','StopJob','POST','/api/v1/jobs/'+job+'/stop')
        atomic(output/'stop-response.json',{k:result[k] for k in ['JobId','RequestId'] if k in result})
    end=time.monotonic()+300
    while True:
        current=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
        status=current['Status']
        atomic(output/'cloud-state.json',{k:current.get(k) for k in ['JobId','DisplayName','Status','WorkspaceId','ResourceId','GmtEndTime','ReasonCode','ReasonMessage']})
        if status in ['Stopped','Succeeded','Failed']:break
        if time.monotonic()>end:raise TimeoutError('Cloud stop still pending '+job+' '+status)
        time.sleep(10)
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','node','retire',node,'--confirm-stopped'],check=True,stdout=subprocess.DEVNULL)
    receipt=dict(job=job,node=node,status=status,released=True,time=datetime.datetime.now(datetime.timezone.utc).isoformat())
    atomic(output/'released.json',receipt);print('RELEASED',job,status,flush=True)
    return receipt
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job');p.add_argument('output',type=Path);a=p.parse_args();release(a.job,a.output)
