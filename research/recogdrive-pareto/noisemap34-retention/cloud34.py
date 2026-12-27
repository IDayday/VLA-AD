"""Submit only new R34 allocations using the existing instance API client.

The private template supplies existing image, mounts, quota and network. It is
never copied to public results. No artifact validation or checksums are used.
"""
import argparse
import copy
import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import sys
import urllib.error
import urllib.request
from unittest.mock import patch

from engine34 import root,put


def api(action,method='GET',path='/api/v1/jobs',query=None,payload=None):
    sys.path.insert(0,os.environ['CLOUD34_API_DIR'])
    import cloud_api
    cfg=json.loads(Path(os.environ['CLOUD34_CONFIG']).read_text())
    def fetch(req,timeout=15):
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),cloud_api.NoRedirect())
        try:
            with opener.open(req,timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            data=json.load(error)
            detail={k:data.get(k) for k in ('Code','Message','RequestId')}
            put(root()/'private'/'cloud-error.json',detail)
            raise RuntimeError('cloud request rejected: '+str(detail.get('Message'))) from None
    with patch.object(cloud_api,'fetch_json',fetch):
        return cloud_api.request(cfg['region_id'],'pai-dlc','2020-12-03',action,method,path,query,payload)


def records():
    path=root()/'private'/'allocations.json'
    return json.loads(path.read_text()) if path.exists() else {}


def remember(entries):
    with (root()/'private/allocations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=records()
        for key,value in entries.items():
            state.setdefault(key,{}).update(value)
        put(root()/'private/allocations.json',state)
    return state


def submit(slot):
    state=records()
    if slot in state:
        return state[slot]
    intent=root()/'private'/('allocation-'+slot+'.json')
    template=json.loads(Path(os.environ['CLOUD34_TEMPLATE']).read_text())
    if intent.exists():
        job=json.loads(intent.read_text())
        data=api('ListJobs',query={'WorkspaceId':template['WorkspaceId'],
                  'PageSize':100,'PageNumber':1,'DisplayName':job['DisplayName']})
        found=[x for x in data['Jobs'] if x['DisplayName']==job['DisplayName']]
        if not found:
            raise RuntimeError('allocation submission unresolved; intent retained, no blind resubmission')
        result=found[0]
    else:
        job=copy.deepcopy(template)
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        job['DisplayName']='WM_zhangtian_R34_16ppu_'+stamp+'_'+slot
        launcher=Path(__file__).resolve().parent/'allocation34.sh'
        job['UserCommand']='bash '+shlex.quote(str(launcher))+' '+shlex.quote(str(root()/'environment.sh'))+' '+shlex.quote('r34-'+slot)
        job['JobMaxRunningTimeMinutes']=4320
        job['Settings']['JobReservedMinutes']=0
        job['Priority']=1
        job['JobSpecs'][0]['PodCount']=1
        job['JobSpecs'][0]['ResourceConfig'].update(CPU='176',GPU='16',Memory='1758Gi',SharedMemory='64Gi')
        put(intent,job)
        result=api('CreateJob','POST',payload=job)
    state=records()
    state[slot]=dict(job_id=result['JobId'],name=job['DisplayName'],status=result.get('Status','submitted'),
                     devices=16,cpus=176,train_slots=[4,4],inference_devices=8)
    remember({slot:state[slot]})
    return state[slot]


def poll():
    state=records()
    for slot,entry in state.items():
        actual=api('GetJob',path='/api/v1/jobs/'+entry['job_id'])
        entry['status']=actual['Status']
    return remember(state)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['submit','poll'])
    p.add_argument('--slots',nargs='+',default=['a'])
    a=p.parse_args()
    if a.action=='submit':
        for slot in a.slots:
            print(json.dumps(submit(slot)),flush=True)
    else:
        print(json.dumps(poll()),flush=True)
