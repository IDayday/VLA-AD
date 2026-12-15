"""Heartbeat projection of asynchronous, platform-derived lifetime statistics."""
import datetime
import gzip
import json
import math
import os
import signal
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import uuid
from .common import ROOT, atomic, process_identity, read, stamp


class InvalidMetricScope(ValueError):
    """Do not carry a job-wide mean into an invalid node identity."""


def node_lifetime(pool, hello):
    path=pool.path/'nodes'/hello['node']/'LIFETIME_UTILIZATION.json'
    if not path.exists():
        return dict(status='WAITING_FOR_COLLECTOR',average_percent=None,coverage_percent=0.,
                    instance_id=hello['instance_id'],source='platform_JOB_GPU_ACCELERATOR_DUTTY_UTIL')
    value=read(path)
    if value.get('instance_id')!=hello['instance_id'] or value.get('shared_id')!=pool.shared_id:
        return dict(status='IDENTITY_MISMATCH',average_percent=None,coverage_percent=0.)
    result=dict(value)
    last=result.get('last_success_epoch')
    result['collector_age_seconds']=time.time()-last if last else None
    if last and time.time()-last>300 and result.get('status')!='FINAL':
        result['status']='STALE'
    return result


def backend():
    # Import only in the management-side collector, never in a node heartbeat.
    path=ROOT.parent/'dlc-gpu-report'
    if str(path) not in sys.path:sys.path.insert(0,str(path))
    from gpu_report import model
    from gpu_report.client import Client
    from gpu_report.collect import sanitize_job, fetch_metric
    return model,Client,sanitize_job,fetch_metric


def enabled(pool):
    path=pool.path/'SERVICES.json'
    value=read(path).get('lifetime_utilization',{}).get('enabled',True) if path.exists() else True
    if type(value) is not bool:raise ValueError('lifetime_utilization.enabled must be boolean')
    return value


def summarize(job, points, as_of, now=None):
    model,_,_,_=backend();now=time.time() if now is None else now
    start=model.timestamp(job.get('GmtCreateTime'))
    if start is None:raise ValueError('Missing cloud allocation history origin')
    segments,warnings=model.timeline(job,start,as_of)
    count,extra=model.gpu_count(job)
    if count<=0:raise ValueError('Cloud GPU count is zero or unknown')
    if not segments:
        return dict(status='WAITING_FOR_ALLOCATION_HISTORY',average_percent=None,coverage_percent=0.,
                    instance_id=job['JobId'],as_of_epoch=as_of,last_success_epoch=now,warnings=warnings+extra)
    totals,missing=model.integrate(segments,count,points);u=model.utilization(totals)
    finish=model.timestamp(job.get('GmtFinishTime'))
    terminal=job.get('Status') in model.RELEASED-{'Creating','Queuing','Bidding'}
    final=bool(terminal and finish and as_of>=finish)
    return dict(status=('FINAL' if u['coverage']>=99.99 else 'FINAL_INCOMPLETE') if final else ('OK' if u['coverage']>=99 else 'INCOMPLETE'),
        instance_id=job['JobId'],GPU_count=count,occupied_start=min(s['start'] for s in segments),
        occupied_seconds=totals['occupied_seconds'],GPU_hours=totals['gpu_seconds']/3600.,
        average_percent=u['util_low'] if u['has_monitor_data'] else None,
        average_lower_bound_percent=u['util_low'],average_upper_bound_percent=u['util_high'],
        coverage_percent=u['coverage'],missing_GPU_seconds=totals['missing_gpu_seconds'],
        as_of_epoch=as_of,as_of=datetime.datetime.fromtimestamp(as_of,datetime.timezone.utc).isoformat(),
        last_success_epoch=now,source='platform_JOB_GPU_ACCELERATOR_DUTTY_UTIL',
        algorithm='occupied_gpu_seconds_right_edge_minutes_v1',missing_by_state=missing,
        warnings=warnings+extra,totals=totals,segments=segments,
        queued_time_excluded=True,worker_restart_resets_average=False,
        no_fill_or_release_policy=True)


def service_folder(pool):
    p=pool.path/'services/lifetime';p.mkdir(parents=True,exist_ok=True);return p


def _claim_owner(pool):
    folder=service_folder(pool);owner=folder/'owner';token=uuid.uuid4().hex
    try:owner.mkdir()
    except FileExistsError:
        record=owner/'OWNER.json'
        if not record.exists():raise RuntimeError('Collector owner is being initialized; retry later')
        old=read(record)
        if old.get('host')!=socket.gethostname():raise RuntimeError('Collector belongs to another host; explicit recovery required')
        identity=old.get('identity')
        if identity and process_identity(identity['pid'])==identity:raise RuntimeError('Lifetime collector is already running')
        archived=folder/('stale-owner-'+uuid.uuid4().hex);os.rename(owner,archived)
        owner.mkdir()
    atomic(owner/'OWNER.json',dict(token=token,host=socket.gethostname(),identity=process_identity(os.getpid()),time=stamp()))
    return token


def collect_once(pool, client=None, now=None):
    model,Client,sanitize,fetch=backend();now=time.time() if now is None else now
    client=client or Client(os.getenv('REGION','cn-wulanchabu'),timeout=15,retries=1)
    folder=service_folder(pool);rows=[];by_job={}
    for p in (pool.path/'bindings').glob('*.json'):
        binding=read(p);job=binding['instance_id'];state=folder/'jobs'/job/'STATE.json'
        if binding.get('status')!='BOUND' and not state.exists():continue
        if binding.get('status')!='BOUND' and state.exists() and read(state).get('status')=='FINAL':continue
        by_job.setdefault(job,[]).append(binding)
    for ident,bindings in by_job.items():
        if not ident.startswith('dlc'):continue
        jobfolder=folder/'jobs'/ident;jobfolder.mkdir(parents=True,exist_ok=True)
        statefile=jobfolder/'STATE.json';previous=read(statefile) if statefile.exists() else {}
        try:
            if len(bindings)!=1:raise InvalidMetricScope('Multi-node jobs require per-pod telemetry')
            job=sanitize(client.request('pai-dlc','GetJob',job_id=ident));assert job['JobId']==ident
            atomic(jobfolder/'JOB.json',job)
            as_of=math.floor((now-180)/60)*60
            finish=model.timestamp(job.get('GmtFinishTime'))
            if finish:as_of=min(as_of,finish)
            start=model.timestamp(job.get('GmtCreateTime'))
            full_segments,_=model.timeline(job,start,as_of)
            if not full_segments:
                value=summarize(job,{},as_of,now)
            else:
                cache=jobfolder/'points.json.gz';points={}
                if cache.exists():
                    with gzip.open(cache,'rt') as stream:points={int(k):v for k,v in json.load(stream)['points']}
                first=min(s['start'] for s in full_segments)
                full=not points or now-previous.get('last_full_backfill_epoch',0)>3600
                lo=first if full else max(first,previous.get('as_of_epoch',first)-900)
                item=dict(job=job,segments=[dict(start=lo,end=as_of,status='Running',forced_zero=False)])
                query=jobfolder/'last_fetch';(query/'metrics').mkdir(parents=True,exist_ok=True)
                points.update(fetch(client,item,query,os.getenv('REGION','cn-wulanchabu')))
                temporary=cache.with_name(cache.name+'.'+uuid.uuid4().hex+'.tmp')
                with gzip.open(temporary,'wt') as stream:json.dump(dict(points=sorted(points.items())),stream)
                os.replace(temporary,cache)
                value=summarize(job,points,as_of,now)
                value['last_full_backfill_epoch']=now if full else previous.get('last_full_backfill_epoch',0)
            binding=bindings[0];hello=read(pool.path/'nodes'/binding['node']/'HELLO.json')
            if value.get('GPU_count') and value['GPU_count']!=len(hello['devices']):
                raise InvalidMetricScope('Cloud GPU count differs from node capacity')
            value.update(shared_id=pool.shared_id,node=binding['node'],last_attempt=stamp())
            atomic(statefile,value);atomic(pool.path/'nodes'/binding['node']/'LIFETIME_UTILIZATION.json',value)
            rows.append(dict(job=ident,status=value['status'],average_percent=value.get('average_percent')))
        except Exception as error:
            # Do not leak request bodies, temporary credentials, URLs or headers.
            code=getattr(error,'code',type(error).__name__)
            value=dict(previous,status='ERROR',instance_id=ident,shared_id=pool.shared_id,
                       last_attempt=stamp(),error_code=str(code)[:160])
            if isinstance(error,InvalidMetricScope):
                value.update(status='UNSUPPORTED_NODE_SCOPE',average_percent=None,
                             average_lower_bound_percent=None,average_upper_bound_percent=None,
                             coverage_percent=0.,last_success_epoch=None)
            atomic(statefile,value)
            for binding in bindings:atomic(pool.path/'nodes'/binding['node']/'LIFETIME_UTILIZATION.json',value)
            rows.append(dict(job=ident,status='ERROR',error_code=str(code)[:160]))
    return rows


def serve(pool, interval=60.):
    if not math.isfinite(interval) or interval<1:raise ValueError('Collector interval must be at least one second')
    token=_claim_owner(pool);folder=service_folder(pool)
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    old={s:signal.signal(s,stop) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        while enabled(pool) and not stopping:
            atomic(folder/'LIVE.json',dict(status='RUNNING',time=stamp(),pid=os.getpid(),identity=process_identity(os.getpid()),host=socket.gethostname(),interval_seconds=interval,token=token))
            rows=collect_once(pool)
            atomic(folder/'LIVE.json',dict(status='RUNNING',time=stamp(),pid=os.getpid(),identity=process_identity(os.getpid()),host=socket.gethostname(),interval_seconds=interval,token=token,last_collection=rows))
            end=time.monotonic()+interval
            while time.monotonic()<end and enabled(pool) and not stopping:time.sleep(min(2.,max(0.,end-time.monotonic())))
    finally:
        owner=folder/'owner/OWNER.json'
        if owner.exists() and read(owner).get('token')==token:
            shutil.rmtree(owner.parent)
        atomic(folder/'LIVE.json',dict(status='STOPPED',time=stamp(),pid=os.getpid()))
        for s,handler in old.items():signal.signal(s,handler)


def ensure(pool):
    if pool.config['test_mode'] or not enabled(pool):return dict(status='DISABLED_OR_TEST')
    if not os.getenv('ALIBABA_CLOUD_CREDENTIALS_URI'):return dict(status='WAITING_FOR_MANAGEMENT_CREDENTIALS')
    folder=service_folder(pool);live=folder/'LIVE.json'
    if live.exists():
        d=read(live);identity=d.get('identity')
        if d.get('status')=='RUNNING' and d.get('host')==socket.gethostname() and identity and process_identity(identity['pid'])==identity:
            return dict(status='RUNNING',pid=identity['pid'])
        if d.get('status')=='RUNNING' and d.get('host')!=socket.gethostname():
            return dict(status='MANAGED_ELSEWHERE',host=d.get('host'))
    logfile=folder/'collector.log'
    if logfile.exists() and logfile.stat().st_size>1048576:os.replace(logfile,logfile.with_suffix('.previous.log'))
    with logfile.open('ab') as stream:
        child=subprocess.Popen([sys.executable,'-u','-B',str(ROOT/'pool.py'),'--pool',str(pool.path),
            'utilization','serve'],stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    return dict(status='STARTING',pid=child.pid)
