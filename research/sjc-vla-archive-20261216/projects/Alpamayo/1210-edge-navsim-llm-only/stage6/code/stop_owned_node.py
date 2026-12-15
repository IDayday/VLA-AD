"""Stop a user-authorized drained DLC, retaining the scientific checkpoint."""
import datetime as dt
import hashlib,hmac,json,os,sys,time,urllib.request,uuid
from pathlib import Path
from source_data import ROOT,read,write
sys.path.insert(0,'/mnt/workspace/dlc-job-monitor')
from wait_for_jobs import get_job,json_get,utc_now

def stop(job,explicit_authorization=None):
    if explicit_authorization:
        authorization=read(Path(explicit_authorization))
        assert authorization['status']=='AUTHORIZED' and authorization['job_id']==job
        assert authorization['purpose']=='release temporary epoch3 NAVTEST node after accepted results'
        acceptance=read(Path(authorization['acceptance']))
        assert acceptance['status']=='PASS' and acceptance['coverage']==12146 and acceptance['epoch']==3
        policy={'pool_by_job':{job:authorization['pool']}}
    else:
        policy=read(ROOT/'records/node-rotation/policy.json')
        assert policy['status']=='ACTIVE','Node rotation was disabled by the user; no automatic cloud stop is authorized'
        assert job in policy['release_authorized_jobs']
    pod=job+'-master-0'
    pool=Path(policy.get('pool_by_job',{}).get(job,'/mnt/workspace/compute-pool/pools/main'))
    live=read(pool/'nodes'/pod/'LIVE.json')
    assert live['instance_id']==job and live['status']=='DRAINED' and not live['tasks'] and not live['unresolved']
    assert (dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(live['time'])).total_seconds()<60
    before=get_job(os.environ['REGION'],job,15)
    assert before['JobId']==job and str(before['WorkspaceId'])==os.environ['PAI_WORKSPACE_ID']
    receipt=ROOT/'records/node-rotation/releases'/(job+'.json')
    row=dict(job_id=job,checked_at=utc_now(),before_status=before['Status'],drained=live['time'])
    if before['Status']=='Running':
        cred=json_get(urllib.request.Request(os.environ['ALIBABA_CLOUD_CREDENTIALS_URI']),15,credentials=True)
        cred=cred.get('Credentials',cred)
        host='pai-dlc.'+os.environ['REGION']+'.aliyuncs.com'
        path='/api/v1/jobs/'+job+'/stop'
        empty=hashlib.sha256(b'').hexdigest()
        headers={'host':host,'x-acs-action':'StopJob','x-acs-version':'2020-12-03','x-acs-date':dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),'x-acs-signature-nonce':uuid.uuid4().hex,'x-acs-content-sha256':empty,'x-acs-security-token':cred['SecurityToken']}
        names=';'.join(sorted(headers))
        canonical='\n'.join(['POST',path,'',''.join(k+':'+headers[k]+'\n' for k in sorted(headers)),names,empty])
        signing='ACS3-HMAC-SHA256\n'+hashlib.sha256(canonical.encode()).hexdigest()
        signature=hmac.new(cred['AccessKeySecret'].encode(),signing.encode(),hashlib.sha256).hexdigest()
        headers['Authorization']='ACS3-HMAC-SHA256 Credential=%s,SignedHeaders=%s,Signature=%s'%(cred['AccessKeyId'],names,signature)
        write(receipt,dict(row,status='STOP_REQUEST_PENDING'))
        reply=json_get(urllib.request.Request('https://'+host+path,headers=headers,method='POST',data=b''),20)
        assert reply['JobId']==job
        row['request_id']=reply.get('RequestId')
        write(receipt,dict(row,status='STOP_REQUESTED'))
    for _ in range(30):
        after=get_job(os.environ['REGION'],job,10)
        if after['Status'] in ('Stopped','Succeeded','Failed'):
            row.update(status='PASS',after_status=after['Status'],verified_at=utc_now())
            write(receipt,row)
            print(json.dumps(row),flush=True)
            return
        time.sleep(2)
    raise RuntimeError('Stop requested; terminal status not observed yet. Read back before retrying mutation.')
if __name__=='__main__':stop(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
