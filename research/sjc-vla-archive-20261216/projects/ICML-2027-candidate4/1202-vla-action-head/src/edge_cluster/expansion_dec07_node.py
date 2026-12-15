"""Prepare and verify only the three authorized replacement DLC pods."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import socket
import subprocess
import sys

import node as original


JOBS = ('dlcxixhcbhkobgqd', 'dlc11yqzgrwk2fdt', 'dlcjguzuzzb9f98u')
TASK = original.TASK
WORKSPACE = TASK.parents[1]
FACILITY = WORKSPACE/'compute-pool'
MAIN = FACILITY/'pools/main'
ROOT = TASK/'records/dlc-rotation-dec07/admission'
POOL = TASK/'runtime/edge-external/dlc-dec07-production'
MARKER = Path('/dev/shm/icml-candidate4-1202-dec07')
GROUP = 'c4-vla1202-dec07'


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    original.publish(path,json.dumps(value,indent=2,sort_keys=True)+'\n')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def gpu_report(text):
    devices = []
    for line in text.splitlines():
        match = re.fullmatch(r'PPU (\d+): (PPU-ZW810E) \(UUID: ([\w-]+)\)',line.strip())
        if match is not None:
            index,name,uuid = match.groups()
            devices.append({'index':int(index),'name':name,'uuid':uuid})
    if sorted(d['index'] for d in devices)!=list(range(16)) or len({d['uuid'] for d in devices})!=16:
        raise ValueError('Expected all 16 separately identified physical PPUs')
    return devices


def require_pod(job):
    if job not in JOBS or socket.gethostname()!=job+'-master-0':
        raise ValueError('The actual pod does not match the named replacement job')
    for key in ('DLC_JOB_ID','PAI_JOB_ID'):
        if os.getenv(key) not in (None,'',job):
            raise ValueError(f'{key} disagrees with the authorized pod identity')
    home = ROOT/job
    scope = read(home/'shared-plan.json')
    if scope['job']!=job or scope['signed_entry_sha256']!=sha(Path(__file__).resolve()):
        raise ValueError('The exact intended remote intake entry changed')
    return home


def process_start(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (FileNotFoundError,IndexError,ProcessLookupError):
        return None


def inspect(job):
    home = require_pod(job)
    present = original.mounts()
    if set(present)!=set(original.MOUNTS):
        raise ValueError('Required original project mount roots are not all visible')
    mounts = {path:{'filesystem':meta['filesystem'],
              'source_sha256':hashlib.sha256(meta['source'].encode()).hexdigest()} for path,meta in present.items()}
    same_task = read(home/'shared-plan.json')
    if mounts!=same_task['expected_pod_mounts']:
        raise ValueError('Pod mount roots differ from the verified predecessor')
    smi = subprocess.check_output(['ppu-smi','-L'],text=True,timeout=15)
    view = {'job':job,'hostname':socket.gethostname(),'time':timestamp(),'shared_nonce':same_task['nonce'],
            'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'pid_namespace':os.readlink('/proc/self/ns/pid'),'mounts':mounts,'python':sys.executable,
            'devices':gpu_report(smi),'cpu_affinity':len(os.sched_getaffinity(0)),
            'shared_memory_bytes':os.statvfs('/dev/shm').f_bsize*os.statvfs('/dev/shm').f_blocks,
            'exec_process_limits':{'address_space':resource.getrlimit(resource.RLIMIT_AS),'cpu_seconds':resource.getrlimit(resource.RLIMIT_CPU)}}
    write(home/'pod-verified.json',view)
    print(json.dumps({'job':job,'shared_nonce_confirmed':True,'actual_ppu_count':16},ensure_ascii=False),flush=True)


def boot(job):
    home = require_pod(job)
    checked = read(home/'pod-verified.json')
    if checked['boot']!=Path('/proc/sys/kernel/random/boot_id').read_text().strip() or checked['pid_namespace']!=os.readlink('/proc/self/ns/pid'):
        raise ValueError('The verified pod has been replaced; repeat input verification')
    if (MAIN/'bindings'/f'{socket.gethostname()}.json').is_file():
        raise ValueError('The replacement must remain unbound in shared main')
    state = read(MAIN/'nodes'/socket.gethostname()/'LIVE.json')
    fill = state.get('idle_fill',{})
    if state['status']!='UNBOUND' or state['tasks'] or fill.get('pid') is not None:
        raise ValueError('Do not run two GPU services in this pod')
    MARKER.mkdir(exist_ok=True,mode=0o700)
    if MARKER.is_symlink() or MARKER.stat().st_uid!=os.getuid():
        raise ValueError('Unexpected project-local /dev/shm ownership')
    original.publish(MARKER/job,job+'\n')
    with (home/'boot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        started = home/'worker-launched.json'
        if started.is_file():
            old = read(started)
            actual_start = process_start(old['pid'])
            if actual_start is not None and old['process_start_ticks']==actual_start and old['boot']==checked['boot']:
                print(json.dumps({'job':job,'already_running':True}),flush=True)
                return
            raise ValueError('The previous scoped worker is not alive; diagnose the retained worker log before recovery')
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE']='1'
        command = [str(FACILITY/'bin/launch-worker'),'--pool',str(POOL),'--workspace',str(WORKSPACE),
                   'worker','--python',sys.executable,'--label','project=icml-candidate4-dec07']
        with (home/'scoped-worker.log').open('ab',buffering=0) as log:
            process = subprocess.Popen(command,cwd=TASK,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                                       start_new_session=True,close_fds=True)
        start = process_start(process.pid)
        if start is None:
            raise ValueError('The scoped keeper exited before publishing its process identity')
        write(started, {'job':job,'pid':process.pid,'boot':checked['boot'],'process_start_ticks':start,
                        'started_utc':timestamp(),'intended_pool':str(POOL)})
        print(json.dumps({'job':job,'scoped_keeper_started':True}),flush=True)


def one_gpu(number):
    import torch

    if torch.cuda.device_count()!=1:
        raise ValueError('Each independent lane must see exactly its one assigned physical card')
    device = torch.device('cuda',0)
    a = torch.eye(32,device=device)*number
    exact = int(torch.mm(a,a).sum().item())
    if exact!=32*number*number:
        raise ValueError('Actual device matrix multiplication mismatch')
    properties = torch.cuda.get_device_properties(device)
    if properties.name!='PPU-ZW810E':
        raise ValueError('Unexpected device identity')
    print(json.dumps({'value':exact,'expected':32*number*number,'name':properties.name,
                      'memory_bytes':properties.total_memory,'uuid':str(properties.uuid)}),flush=True)


def probe(job):
    home = require_pod(job)
    if ((MARKER/job).read_text().strip()!=job or os.environ.get('COMPUTE_POOL_NODE')!=socket.gethostname()
            or os.environ.get('COMPUTE_POOL_TASK')!='c4-dec07-real16-'+job):
        raise ValueError('Only the specifically bound scoped pool may launch this admission experiment')
    real = read(home/'pod-verified.json')
    by_index = {str(d['index']):d['uuid'] for d in real['devices']}
    assigned = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(assigned)!=16 or len(set(assigned))!=16:
        raise ValueError('The scoped task must be allocated all 16 different cards')
    processes = []
    for i,card in enumerate(assigned,1):
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=card,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        task = subprocess.Popen([sys.executable,'-B',__file__,'device',str(i)],env=env,
                                stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        processes.append((task,card))
    devices = []
    for task,card in processes:
        out,err = task.communicate()
        if task.returncode:
            raise RuntimeError(f'The physical device {card} failed its scoped compute check')
        accepted = json.loads(out.strip())
        reported = accepted['uuid'].lower().removeprefix('gpu-')
        expected = by_index.get(card,card).lower().removeprefix('gpu-')
        if reported!=expected:
            raise ValueError(f'Visible device {card} did not map to its physical UUID')
        devices.append({'slot':card,**accepted})
    write(home/'real16-probe.json', {'status':'REAL_16_DEVICE_MATMUL_PASSED','job':job,
          'task':os.environ['COMPUTE_POOL_TASK'],'time':timestamp(),'visible':assigned,'cards':devices,
          'shared_state':sha(home/'pod-verified.json'),'scoped_pool':str(POOL)})
    print(json.dumps({'job':job,'physical_devices_verified':16}),flush=True)


def run(job, program, arguments):
    home = require_pod(job)
    admitted = read(home/'admission-ready.json')
    if (admitted['status']!='ADMITTED_REAL_16' or (MARKER/job).read_text().strip()!=job
            or admitted['probe_sha256']!=sha(home/'real16-probe.json')
            or os.environ.get('COMPUTE_POOL_NODE')!=socket.gethostname()
            or not os.environ.get('COMPUTE_POOL_TASK','').startswith('c4-dec07-')):
        raise ValueError('A candidate4 task must use this actually admitted isolated pod')
    path = (TASK/program).resolve()
    if not path.is_relative_to(TASK) or not path.is_file():
        raise ValueError('Only a project-local signed task entry may execute')
    entry = ['/bin/bash',str(path)] if path.suffix=='.sh' else [sys.executable,'-B','-u',str(path)]
    os.execvp(entry[0],[*entry,*arguments])


if __name__=='__main__':
    op = sys.argv[1]
    if op=='device':
        one_gpu(int(sys.argv[2]))
    elif op=='run':
        run(sys.argv[2],sys.argv[3],sys.argv[4:])
    else:
        {'inspect':inspect,'boot':boot,'probe':probe}[op](sys.argv[2])
