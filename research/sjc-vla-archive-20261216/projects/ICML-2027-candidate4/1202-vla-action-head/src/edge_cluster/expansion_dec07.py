"""Idempotent intake and explicit submission for the candidate4 production sub-pool."""

import argparse
from datetime import datetime, timedelta, timezone
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import sleep
import uuid

import expansion_dec07_node as remote


REFERENCE = 'dlch36bkb1sl1c3u'
ENTRY = Path(remote.__file__).resolve()
MANAGER = Path(__file__).resolve()
PUBLISHED = remote.ROOT/'cloud-contract.json'
POOL_BIN = remote.FACILITY/'bin/pool'
DEFAULT_PREFIX = 'c4-dec07-'
DEADLINE = '2026-12-07T08:00:00+08:00'
MONITOR = remote.WORKSPACE/'dlc-job-monitor'
sys.path.insert(0,str(MONITOR))
from wait_for_jobs import QueryError, get_job, observation
sys.path.insert(0,str(remote.FACILITY))
from poollib.common import digest as queue_digest


def sha_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def cloud(job):
    region = os.environ.get('REGION') or os.environ.get('ALIBABA_CLOUD_REGION')
    workspace = os.environ.get('PAI_WORKSPACE_ID')
    if not region or not workspace:
        raise ValueError('The existing DSW region and workspace identities are required')
    raw = get_job(region,job,10)
    safety = observation(job,raw,workspace)
    specs = [{k:p[k] for k in ('Image','PodCount','ResourceConfig','Type')} for p in raw['JobSpecs']]
    data = sorted(({k:x.get(k) for k in ('MountPath','DataSourceType','MountAccess','Uri')}
                   for x in raw['DataSources']),key=lambda p:p['MountPath'])
    config = {'image_resource_replica_sha256':sha_json(specs),
              'shared_mount_config_sha256':sha_json(data),
              'worker_command_sha256':sha_json(raw['UserCommand']),
              'types':raw['JobType'],'nodes':raw['NodeCount'],'device_count':raw['RequestGPU'],
              'cpus':raw['RequestCPU'],'memory':raw['RequestMemory'],'maximum_running_minutes':raw['JobMaxRunningTimeMinutes']}
    if raw['Status']=='Running':
        live_pods = [p for p in raw.get('Pods',[]) if p.get('PodId')==job+'-master-0' or p.get('PodName')==job+'-master-0']
        if raw.get('Pods') and not live_pods:
            raise ValueError('GetJob does not contain the expected unique running master pod')
    return {**safety,'configuration':config,'running_since':raw.get('GmtRunningTime')}


def pool(command, directory=remote.POOL):
    cmd = [str(POOL_BIN),'--pool',str(directory),'--workspace',str(remote.WORKSPACE),*command]
    reply = subprocess.run(cmd, cwd=remote.TASK, check=True, capture_output=True, text=True, timeout=35)
    return json.loads(reply.stdout)


def prepare():
    remote.ROOT.mkdir(parents=True,exist_ok=True)
    reference = cloud(REFERENCE)
    members = {j:cloud(j) for j in remote.JOBS}
    if any(row['configuration']!=reference['configuration'] for row in members.values()):
        raise ValueError('Replacement job image, mount, worker command or allocated shape differs')
    if reference['configuration']['device_count']!=16 or reference['configuration']['maximum_running_minutes']!=4320:
        raise ValueError('The intended cloud contract is one 16-card, 4320 minute job')
    precedent = remote.TASK/'records/edge-cluster'/f'c4-edge-1204-probe-{REFERENCE}.probe.json'
    accepted = remote.read(precedent)
    mount = {p:{'filesystem':row['filesystem'],
                'source_sha256':hashlib.sha256(row['source'].encode()).hexdigest()} for p,row in accepted['mounts'].items()}
    if accepted['hostname']!=REFERENCE+'-master-0' or len(accepted['devices'])!=16:
        raise ValueError('Missing authentic 16-card original container acceptance')
    if not (remote.POOL/'POOL.json').is_file():
        pool(['init'])
        pool(['fill','off'])
    if remote.read(remote.POOL/'POOL.json')['test_mode']:
        raise ValueError('The isolated new pool must accept real DLC bindings')
    actual = {'scope':remote.GROUP,'pool':str(remote.POOL),'job_ids':list(remote.JOBS),
              'cloud_template':reference['configuration'],'old_verified_pod':{'path':str(precedent),'sha256':remote.sha(precedent)},
              'roots':mount,'cutoff_default':DEADLINE,'suggested_running_minus_one_at_cutoff':{0:0,1:0,2:1,3:2}}
    if PUBLISHED.exists() and remote.read(PUBLISHED)!=json.loads(json.dumps(actual)):
        raise ValueError('The original immutable replacement contract changed')
    if not PUBLISHED.exists():
        remote.write(PUBLISHED,actual)
    for job,row in members.items():
        home = remote.ROOT/job
        initial = home/'shared-plan.json'
        if not initial.exists():
            remote.write(initial,{'job':job,'nonce':uuid.uuid4().hex,'expected_pod_mounts':mount,
                                   'signed_entry_sha256':remote.sha(ENTRY)})
        remote.write(home/'cloud-latest.json',row)
    print(json.dumps({'status':'PREPARED','pool':str(remote.POOL),'jobs':{j:r['status'] for j,r in members.items()}}),flush=True)


def node_fresh(path, job):
    # CPFS can briefly retire the old inode during a worker's heartbeat rename.
    for attempt in range(3):
        try:
            body = remote.read(path)
            break
        except FileNotFoundError:
            return None
        except OSError as error:
            if error.errno != errno.ESTALE:
                raise
            if attempt == 2:
                return None
            sleep(.08)
    stamp = datetime.fromisoformat(body['time'].replace('Z','+00:00'))
    if abs((datetime.now(timezone.utc)-stamp).total_seconds())>90:
        return None
    if body['node']!=job+'-master-0' or body['instance_id']!=job:
        raise ValueError('Unexpected worker identity in the shared facility')
    return body


def call_pod(job,op,home):
    cmd = ['pai-dsw','connect','exec',job,'-o','json','--pod',job+'-master-0',
           '--exec-limits','relaxed','--timeout','45s','--','python3','-B',str(ENTRY),op,job]
    private = os.environ.get('C4_DEC07_DSW_CONNECT_STATE')
    if private:
        cmd[6:6] = ['--state-dir', private]
    path = home/f'{op}-cli-status.json'
    try:
        r = subprocess.run(cmd,cwd=remote.TASK,capture_output=True,text=True,timeout=110)
        reply = json.loads(r.stdout)
    except (subprocess.TimeoutExpired,json.JSONDecodeError):
        remote.write(path,{'Code':'NO_STRUCTURED_DECISION','ExecutionState':'unknown'})
        return 'REMOTE_BOOT_STATE_UNKNOWN'
    safe = {k:reply.get(k) for k in ('Code','Stage','ExitCode','ExecutionState','RemoteExitCode','RequestId')}
    remote.write(path,safe)
    prior = unattended_block(safe)
    if prior is not None:
        return prior
    code = reply.get('Code','')
    if code!='Success':
        return code or 'REMOTE_PRECONDITION_UNAVAILABLE'
    if reply.get('ExecutionState')!='completed' or reply.get('RemoteExitCode')!=0:
        return 'REMOTE_NOT_CONFIRMED'
    payload = json.loads(reply.get('Stdout','').strip())
    if payload.get('job')!=job:
        raise ValueError('Authenticated execution returned another pod identifier')
    return 'SUCCESS'


def unattended_block(reply):
    code = reply.get('Code')
    if code in ('NEEDS_ACKNOWLEDGMENT','VPC_MISMATCH'):
        return code
    if reply.get('ExecutionState') not in ('completed','not_started'):
        return 'REMOTE_BOOT_STATE_UNKNOWN'
    if reply.get('ExecutionState')=='completed' and (code!='Success' or reply.get('RemoteExitCode')!=0):
        return 'REMOTE_BOOT_STATE_UNKNOWN'
    return None


def verify_probe_claim(job, task, owner, result, receipt):
    canonical = queue_digest(task)
    if (result['status']!='COMPLETE' or receipt['status']!='REAL_16_DEVICE_MATMUL_PASSED'
            or len(receipt['cards'])!=16 or owner['instance_id']!=job
            or result['allocation']['devices']!=list(range(16))
            or result['task_digest']!=canonical or owner['task_digest']!=canonical
            or receipt['job']!=job or receipt['task']!=task['id']):
        raise ValueError('No authenticated multi-device scoped queue claim and execution')


def binding_and_probe(job, hello, date):
    node = job+'-master-0'
    home = remote.ROOT/job
    if (hello['shared_id']!=remote.read(remote.POOL/'POOL.json')['shared_id']
            or hello['labels'].get('project')!='icml-candidate4-dec07' or hello['test_mode']
            or hello['devices']!=list(range(16)) or hello['gpu_names']!=['PPU-ZW810E']*16):
        raise ValueError('Scoped public-worker identity or accepted real GPU list differs')
    pod = remote.read(home/'pod-verified.json')
    if (hello['identity']['boot']!=pod['boot'] or hello['identity']['pid_namespace']!=pod['pid_namespace']
            or pod['shared_nonce']!=remote.read(home/'shared-plan.json')['nonce']):
        raise ValueError('The public worker and authorized remote pod are not the same peer')
    admission = DEFAULT_PREFIX+'real16-'+job
    task = remote.POOL/'tasks'/f'{admission}.json'
    if not task.is_file():
        spec = pool(['submit','--id',admission,'--group',remote.GROUP,'--cwd',str(remote.TASK),
             '--gpus','16','--cpus','24','--mem-gb','100','--priority','-1000','--timeout-seconds','900',
             '--label','mode=production','--label','project=icml-candidate4-dec07',
             '--require-path',str(remote.MARKER/job),'--code',str(ENTRY),'--','{python}','-B',str(ENTRY),'probe',job])
        remote.write(home/'probe-task-spec.json',spec)
    existing = remote.POOL/'bindings'/f'{node}.json'
    if not existing.exists():
        expires = datetime.fromisoformat(date.replace('Z','+00:00'))+timedelta(hours=72)
        pool(['bind','--job-id',job,'--node',node,'--reserve-cpus','1','--reserve-mem-gb','1','--expires-at',expires.isoformat()])
        return 'WAITING_REAL_16'
    bind = remote.read(existing)
    if bind['fingerprint']!=hello['fingerprint'] or bind['status']!='BOUND' or bind['instance_id']!=job:
        raise ValueError('Binding does not authorize this exact current worker')
    result = remote.POOL/'results'/f'{admission}.json'
    real = home/'real16-probe.json'
    if not result.exists():
        return 'WAITING_REAL_16'
    accepted = remote.read(result)
    if accepted['status']!='COMPLETE' or not real.is_file():
        return 'REAL16_FAILED'
    receipt = remote.read(real)
    claim = remote.POOL/'claims'/admission/'OWNER.json'
    owner = remote.read(claim)
    verify_probe_claim(job,remote.read(task),owner,accepted,receipt)
    ready = home/'admission-ready.json'
    data = {'status':'ADMITTED_REAL_16','job':job,'pool':str(remote.POOL),
            'proof':str(real),'probe_sha256':remote.sha(real),'public_worker_fingerprint':hello['fingerprint'],
            'binding_sha256':remote.sha(existing),'cloud_running_since':date,'expires_at':bind['expires_at']}
    if not ready.is_file():
        remote.write(ready,data)
    elif remote.read(ready)!=data:
        raise ValueError('The accepted scoped worker identity changed after science admission')
    return 'ADMITTED_REAL_16'


def advance(job, home):
    current = cloud(job)
    if current['configuration']!=remote.read(PUBLISHED)['cloud_template']:
        raise ValueError('The current cloud contract changed since preparation')
    remote.write(home/'cloud-latest.json',current)
    if current['status']!='Running':
        return 'WAITING_CLOUD_RUNNING' if current['status'] in (
            'Creating','Queuing','Bidding','EnvPreparing','SanityChecking') else 'CLOUD_NOT_RUNNING'
    node = job+'-master-0'
    ordinary = remote.MAIN/'nodes'/node
    if (remote.MAIN/'bindings'/f'{node}.json').is_file():
        raise ValueError('Refuse to admit a replacement already bound to another queue')
    main = node_fresh(ordinary/'LIVE.json',job)
    if main is None or not (ordinary/'HELLO.json').is_file():
        return 'WAITING_ORIGINAL_PUBLIC_WORKER'
    if main['status']!='UNBOUND' or main['tasks']:
        raise ValueError('Original worker is no longer safely unbound and idle')
    main_fill = home/'main-duplicate-fill-disabled.json'
    if not main_fill.is_file():
        receipt = pool(['fill','off','--node',node],remote.MAIN)
        remote.write(main_fill,{'job':job,'scope':'only the newly authorized original unbound worker','public_service':receipt})
    idle = main.get('idle_fill',{})
    if idle.get('pid') is not None:
        return 'WAITING_ORIGINAL_FILL_DRAIN'
    folder = remote.POOL/'nodes'/node
    alive = node_fresh(folder/'LIVE.json',job)
    if alive is not None:
        return binding_and_probe(job,remote.read(folder/'HELLO.json'),current['running_since'])
    if (home/'worker-launched.json').is_file():
        return 'WAITING_SCOPED_HELLO'
    flags = home/'boot-cli-status.json'
    if flags.is_file() and (blocked:=unattended_block(remote.read(flags))) is not None:
        return blocked
    verified = home/'pod-verified.json'
    if not verified.is_file():
        flag = home/'inspect-cli-status.json'
        if flag.is_file() and (blocked:=unattended_block(remote.read(flag))) is not None:
            return blocked
        code = call_pod(job,'inspect',home)
        if code!='SUCCESS':
            return code
    code = call_pod(job,'boot',home)
    return 'WAITING_SCOPED_HELLO' if code=='SUCCESS' else code


def tick(job):
    if not PUBLISHED.is_file() or not (remote.ROOT/job/'shared-plan.json').is_file():
        raise ValueError('Run prepare before accepting cloud events')
    home = remote.ROOT/job
    with (home/'tick.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return {'job':job,'status':'TICK_ALREADY_RUNNING','time':remote.timestamp()}
        try:
            state = advance(job,home)
        except QueryError as exc:
            state = str(exc)
        outcome = {'job':job,'status':state,'time':remote.timestamp(),'pool':str(remote.POOL),
                   'accepted':str(home/'admission-ready.json') if state=='ADMITTED_REAL_16' else None}
        remote.write(home/'intake-state.json',outcome)
        return outcome


def resume_ack(job):
    home = remote.ROOT/job
    with (home/'tick.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name in ('inspect','boot'):
            prior = home/f'{name}-cli-status.json'
            if prior.is_file() and remote.read(prior)['Code']=='NEEDS_ACKNOWLEDGMENT':
                suffix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                prior.rename(home/f'{name}-needs-acknowledgment-{suffix}.json')
    return tick(job)


def submit(a, arguments):
    state = tick(a.job)
    if state['status']!='ADMITTED_REAL_16':
        raise ValueError(f'The named job has not passed the currently scoped real admission: {state["status"]}')
    if not re.fullmatch(r'c4-dec07-[a-z0-9-]+',a.id) or a.id.startswith('c4-dec07-real16-'):
        raise ValueError('Use a new c4-dec07- task ID')
    entry = (remote.TASK/a.program).resolve()
    files = [entry,*[(remote.TASK/f).resolve() for f in a.code]]
    if any(not f.is_relative_to(remote.TASK) or not f.is_file() for f in files) or entry.suffix not in ('.py','.sh'):
        raise ValueError('Use signed project-local program and dependency files')
    prepared = remote.POOL/'tasks'/f'{a.id}.json'
    if prepared.exists():
        raise ValueError('Preserve the existing immutable task and its claim; use a new ID for another experiment')
    proof = remote.ROOT/a.job/'admission-ready.json'
    cmd = ['submit','--id',a.id,'--group',remote.GROUP,'--cwd',str(remote.TASK),'--gpus',str(a.gpus),
           '--cpus',str(a.cpus),'--mem-gb',str(a.memory),'--priority',str(a.priority),
           '--label','mode=production','--label','project=icml-candidate4-dec07',
           '--require-path',str(remote.MARKER/a.job),'--require-path',str(proof)]
    for dep in a.after:
        previous = remote.POOL/'tasks'/f'{dep}.json'
        if not previous.is_file() or remote.read(previous)['group']!=remote.GROUP:
            raise ValueError('Cross-pool and cross-project dependencies require a checked scientific input receipt instead')
        cmd.extend(('--after',dep))
    for need in a.require_input:
        path = (remote.TASK/need).resolve()
        if not path.is_relative_to(remote.TASK):
            raise ValueError('Future source/result authority must be carried by a project receipt')
        cmd.extend(('--require-path',str(path)))
    for p in (ENTRY,MANAGER,proof,*files):
        cmd.extend(('--code',str(p)))
    cmd.extend(('--','{python}','-B',str(ENTRY),'run',a.job,str(entry.relative_to(remote.TASK)),*arguments))
    doc = pool(cmd)
    remote.write(remote.ROOT/'tasks'/f'{a.id}.json',doc)
    return {'job':a.job,'id':a.id,'status':'SUBMITTED','spec':str(prepared),'scope':remote.GROUP}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    ops = cli.add_subparsers(dest='operation',required=True)
    ops.add_parser('prepare')
    poll = ops.add_parser('tick')
    poll.add_argument('--job',choices=remote.JOBS,required=True)
    resumed = ops.add_parser('resume-ack')
    resumed.add_argument('--job',choices=remote.JOBS,required=True)
    add = ops.add_parser('submit')
    add.add_argument('--job',choices=remote.JOBS,required=True)
    add.add_argument('--id',required=True)
    add.add_argument('--program',required=True)
    add.add_argument('--gpus',type=int,choices=(0,16),required=True)
    add.add_argument('--cpus',type=int,required=True)
    add.add_argument('--memory',type=float,required=True)
    add.add_argument('--priority',type=int,default=-10)
    add.add_argument('--after',action='append',default=[])
    add.add_argument('--require-input',action='append',default=[])
    add.add_argument('--code',action='append',default=[])
    params = sys.argv[1:]
    if '--' in params:
        delimiter = params.index('--')
        outside, arguments = params[:delimiter],params[delimiter+1:]
    else:
        outside,arguments = params,[]
    a = cli.parse_args(outside)
    if a.operation=='prepare':
        prepare()
    elif a.operation=='tick':
        print(json.dumps(tick(a.job),ensure_ascii=False),flush=True)
    elif a.operation=='resume-ack':
        print(json.dumps(resume_ack(a.job),ensure_ascii=False),flush=True)
    else:
        print(json.dumps(submit(a,arguments),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
