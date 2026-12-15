"""Carry out the dated, two-old/three-new DLC rotation from the project DSW."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TASK = Path(__file__).resolve().parents[2]
WORK = TASK.parents[1]
RECORDS = TASK / 'records/dlc-rotation-dec07'
RUNTIME = TASK / 'runtime/dlc-rotation-dec07'
FACILITY = WORK / 'compute-pool'
MAIN = FACILITY / 'pools/main'
sys.path[:0] = [str(WORK / 'dlc-job-monitor'), str(FACILITY)]
import wait_for_jobs as public
from poollib.common import atomic, read, sha

OLD = ('dlch36bkb1sl1c3u', 'dlc1y655hnd6ohva')
NEW = ('dlcxixhcbhkobgqd', 'dlc11yqzgrwk2fdt', 'dlcjguzuzzb9f98u')
REGION = 'cn-wulanchabu'
WORKSPACE = '245760'
UTC = dt.timezone.utc
OPEN = dt.datetime(2026, 12, 7, 0, 0, tzinfo=UTC)
TERMINAL = {'Stopped', 'Failed', 'Succeeded'}
CLI = '/etc/dsw/runtime/export_bin/aliyun'
POOL = str(FACILITY / 'bin/pool')
STATE = RECORDS / 'state.json'
HANDOFF = RECORDS / 'handoffs'
EVENTS = RECORDS / 'events.jsonl'


def now():
    return dt.datetime.now(UTC)


def parsed(value):
    result = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.utcoffset() is None:
        raise ValueError('timestamp without timezone')
    return result.astimezone(UTC)


def events(kind, **fields):
    with EVENTS.open('a') as stream:
        stream.write(json.dumps({'utc': now().isoformat(), 'event': kind, **fields}, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def snapshots():
    """Run the public monitor; retain only fields used to establish identity and dates."""
    rows = {}
    def fetch(region, job, timeout):
        data = public.get_job(region, job, timeout)
        row = public.observation(job, data, WORKSPACE)
        if int(data.get('RequestGPU', 0)) != 16:
            raise public.QueryError('wrong_resource_count', True)
        row.update(start=data.get('GmtRunningTime'), finish=data.get('GmtFinishTime'),
                   limit_minutes=data.get('JobMaxRunningTimeMinutes'))
        rows[job] = row
        return data
    _, public_event = public.wait_for_jobs(list(NEW + OLD), REGION, WORKSPACE, request_timeout=5,
                                           fetch=fetch, check=True)
    atomic(RUNTIME / 'public-monitor.json', public_event)
    return rows


def remember_starts(state, views):
    starts = state['arrivals']
    for job in NEW:
        r = views.get(job, {})
        value = r.get('start')
        # A real cloud start survives a subsequent finish or restart. A queue/preparation
        # snapshot without a Running observation cannot establish an arrival.
        if r.get('status') not in TERMINAL | {'Running', 'Stopping', 'Restarting',
                                                'FailedRetaining', 'SucceededRetaining'}:
            continue
        if not value and r.get('status') == 'Running':
            value = r['checked_at_utc']
        if value and parsed(value) <= parsed(r['checked_at_utc']):
            if job not in starts or parsed(value) < parsed(starts[job]):
                starts[job] = parsed(value).isoformat()


def expiry(row):
    return parsed(row['start']) + dt.timedelta(minutes=int(row['limit_minutes']))


def decision(at, arrivals, old_rows):
    """Set cumulative exit target, with arrivals after 08:00 counted through old expiry."""
    if any(j not in old_rows or not old_rows[j].get('start') or not old_rows[j].get('limit_minutes') for j in OLD):
        return None
    end = max(expiry(old_rows[j]) for j in OLD)
    eligible = [j for j in NEW if j in arrivals and parsed(arrivals[j]) <= at
                and parsed(arrivals[j]) < end]
    target = max(0, len(eligible) - 1) if at >= OPEN else 0
    done = [j for j in OLD if old_rows[j]['status'] in TERMINAL]
    exiting = [j for j in OLD if old_rows[j]['status'] == 'Stopping']
    choices = sorted((j for j in OLD if old_rows[j]['status'] == 'Running'), key=lambda j: expiry(old_rows[j]))
    # An unknown/restarting old node can already be leaving. Reconcile before acting.
    known = all(old_rows[j]['status'] in TERMINAL | {'Running','Stopping'} for j in OLD)
    gap = max(0, target - len(done) - len(exiting))
    return {'eligible_new': eligible, 'running_before_0800': [j for j in eligible if parsed(arrivals[j]) < OPEN],
            'target_old_exits': target, 'old_cloud_terminal': done, 'old_cloud_stopping': exiting,
            'next_old': choices[0] if gap and known and choices else None}


def pool_state(job):
    if job not in OLD:
        raise ValueError('unexpected old ID')
    node = job + '-master-0'
    nd = MAIN / 'nodes' / node
    binding = read(MAIN / 'bindings' / (node + '.json'))
    hello = read(nd / 'HELLO.json')
    live = read(nd / 'LIVE.json')
    if (any(x.get('instance_id') != job or x.get('node') != node for x in (binding, hello, live))
        or any(binding[k] != hello[k] for k in ('shared_id','fingerprint'))
        or binding['shared_id'] != read(MAIN / 'POOL.json')['shared_id']
        or live['session'] != hello['session'] or hello.get('test_mode') or len(hello['devices']) != 16):
        raise ValueError('old node identity mismatch')
    ctrl = nd / 'CONTROL.json'
    return binding, live, read(ctrl) if ctrl.exists() else {}


def confirmed_transfer(folder):
    """A retained cross-pool lock can resemble an unpublished worker claim."""
    choices={'gate':'gate-v1','p00':'pooled-00-01-v1','p02':'pooled-02-03-v1','summary':'matched-full-v1'}
    part=next((k for k,v in choices.items() if folder.name=='c4-e4-navsafe-human-hard-b-'+v),None)
    marker=folder/'CANDIDATE4_TRANSFER_HOLD.json'
    root=RECORDS/'admission/hard-b-navsafe'
    proof_file=root/((part or 'unknown')+'-handoff.json')
    archived=root/'original-tasks'/(folder.name+'.json')
    if not part or not all(p.is_file() for p in (marker,proof_file,archived)):
        return False
    if (MAIN/'tasks'/(folder.name+'.json')).exists() or (folder/'OWNER.json').exists():
        return False
    lock=read(marker)
    proof=read(proof_file)
    return (lock.get('pool_transfer_reservation') is True and lock.get('old_task')==folder.name
            and lock.get('new_job') in NEW and proof.get('new_job')==lock['new_job']
            and proof.get('old_never_claimed_by_worker') is True
            and proof.get('archived_original_task')==str(archived)
            and proof.get('original_task_sha256')==lock.get('original_raw_sha256')==sha(archived))


def confirmed_local_archive(folder):
    """Recognize prior local archive locks without weakening live claim checks."""
    name=folder.name
    if (MAIN/'tasks'/(name+'.json')).exists() or (folder/'OWNER.json').exists():
        return False
    if name=='c4-e4-human-a-narrow-score':
        marker=folder/'CANDIDATE4_TRANSFER_HOLD.json'
        stored=TASK/'records/edge-cluster/tasks'/(name+'.json')
        replacement=name+'-slack15'
        proof=MAIN/'results'/(replacement+'.json')
        if not all(p.is_file() for p in (marker,stored,proof)):
            return False
        hold,result=read(marker),read(proof)
        return (hold.get('old_task')==name and hold.get('reserved_reduced_CPU')==replacement
                and hold.get('original_hash')==sha(stored) and result.get('task')==replacement
                and result.get('status')=='COMPLETE')
    if name not in {'c4-e4-human-v1-endpoint-closure-hug436','c4-e4-human-v1-endpoint-closure-paired'}:
        return False
    marker=folder/'CANDIDATE4_WITHDRAWN_AFTER_CLOSE.json'
    root=RECORDS/'stop-order-race'
    archive=root/(name+'.json')
    proof=root/'receipt.json'
    if not all(p.is_file() for p in (marker,archive,proof)):
        return False
    hold=read(marker)
    saved=read(proof).get('race',{}).get(name,{})
    return (hold.get('task')==name and saved.get('status')=='WITHDRAWN_BEFORE_WORKER_CLAIM'
            and saved.get('archived')==str(archive.relative_to(TASK))
            and saved.get('sha256')==hold.get('source_sha256')==sha(archive))


def unresolved(job):
    finished = {p.stem for p in (MAIN / 'results').iterdir() if p.suffix == '.json'}
    found = []
    for p in (MAIN / 'claims').iterdir():
        if p.name in finished:
            continue
        owner = p / 'OWNER.json'
        if not owner.is_file():
            # Also block in the brief mkdir-to-OWNER window.
            if not confirmed_transfer(p) and not confirmed_local_archive(p):
                found.append('unpublished-owner:' + p.name)
        elif read(owner)['node'] == job + '-master-0':
            found.append(p.name)
    return sorted(found)


def stopping_safe(live, control, pending, at):
    fill = live.get('idle_fill', {})
    return (control.get('drain') is True and live['status'] == 'DRAINED'
            and 0 <= (at - parsed(live['time'])).total_seconds() <= 120
            and parsed(live['time']) >= parsed(control['time']) and not live['tasks']
            and not live.get('unresolved') and not pending
            and fill.get('status') in {'STOPPED','DISABLED'} and fill.get('pid') is None)


def node_command(operation, job):
    if job not in OLD or operation not in {'drain','retire'}:
        raise ValueError('invalid node operation')
    cmd = [POOL,'--pool',str(MAIN),'node',operation,job+'-master-0']
    if operation == 'retire':
        cmd.append('--confirm-stopped')
    p = subprocess.run(cmd, capture_output=True, timeout=180)
    if p.returncode:
        raise RuntimeError('pool_'+operation+'_rc_'+str(p.returncode))
    return json.loads(p.stdout)


def stamped(path):
    return {'file': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def pending_specs(job):
    finished = {p.stem for p in (MAIN/'results').iterdir() if p.suffix == '.json'}
    claims = {p.name for p in (MAIN/'claims').iterdir()}
    rows = []
    for f in (MAIN/'tasks').glob('c4-*.json'):
        if f.stem in claims or f.stem in finished:
            continue
        x = read(f)
        if job in x['argv'] or any(str(p).endswith('/'+job) for p in x['required_paths']):
            rows.append({'id':x['id'], 'spec':stamped(f), 'after':x.get('after',[]),
                         'requires_status':x.get('requires_status',[]), 'required_paths':x['required_paths']})
    return sorted(rows,key=lambda r:r['id'])


def scientific_files():
    """Completed per-scene and aggregate outputs on shared CPFS for the active campaign."""
    runtime = TASK/'runtime'
    hug = runtime/'edge-evening/hugsim/corrected_heading_v1'
    paths = set()
    for actor in hug.glob('human-*'):
        full = actor/'full'
        for name in ('complete.json','protocol.json'):
            if (full/name).is_file():
                paths.add(full/name)
        if full.is_dir():
            paths.update(full.glob('episodes/*/*/*/accepted.json'))
    navsafe = runtime/'edge-external/navsafe'
    for folder in navsafe.glob('human-*'):
        for pat in ('*/accepted.json','*/complete.json','*/episodes/*/*/accepted.json','*release.json','actor.json'):
            paths.update(folder.glob(pat))
    for base in (runtime/'edge-target-explore', runtime/'edge-external/offset-native-IDM'):
        for pat in ('human-*/accepted.json','human-*/source-accepted.json','human-*/HUG*complete.json',
                    'human-*/confirmed.json','human-*/WOD*accepted.json'):
            paths.update(base.glob(pat))
    ranked = TASK.parent / '1207-simscale-ranked-pair'
    for pattern in ('inputs/policies/*.json', 'inputs/synthetic-expanded-assets.json',
                    'weights/full/*/complete.json', 'weights/full/*/weights.pt',
                    'records/*json', 'results/**/complete.json',
                    'results/**/accepted.json', 'results/**/exports.json',
                    'results/simscale-capture/*/shard-*/rank-*.json',
                    'results/alpasim/*/shard-*/rank-*/*/receipts/*.json',
                    'runtime/edge-external/navsafe/**/accepted.json'):
        paths.update(ranked.glob(pattern))
    return sorted(p for p in paths if p.is_file() and p.resolve().is_relative_to(TASK.parent))


def persist(job, state, phase):
    """Make restart inputs and actually readable scientific results auditable before release."""
    folder = HANDOFF/job
    tasks = []
    for ident in sorted(state['seen_tasks'].get(job, [])):
        claim = MAIN/'claims'/ident
        spec = MAIN/'tasks'/(ident+'.json')
        result = MAIN/'results'/(ident+'.json')
        refs = [stamped(p) for p in (spec, claim/'OWNER.json', claim/'STARTED.json', claim/'PROGRESS.json',
                                        claim/'output.log', result) if p.is_file()]
        tasks.append({'id':ident,'result_status':read(result)['status'] if result.is_file() else None, 'files':refs})
    rows = [stamped(p) for p in scientific_files()]
    if not rows:
        raise RuntimeError('scientific_CPFS_outputs_missing')
    report = {'utc':now().isoformat(),'old_job':job,'phase':phase,'tasks_observed':tasks,
              'unclaimed_pinned_tasks':pending_specs(job),'unresolved_claims':unresolved(job),
              'scientific_files_on_shared_cpfs':rows}
    path = folder/(phase+'.json')
    atomic(path, report)
    return stamped(path)


def cli_job(job, operation, *, authorize=None, call=subprocess.run):
    if job not in OLD or operation not in {'GetJob','StopJob'}:
        raise ValueError('cloud operation outside exact old pair')
    if operation == 'StopJob' and (authorize is None or not authorize(job)):
        raise ValueError('no live release authorization')
    result = call([CLI,'pai-dlc',operation,'--JobId',job,'--region',REGION], capture_output=True, timeout=25)
    if result.returncode:
        # Avoid copying either a credential-bearing CLI diagnostic or the raw GetJob reply.
        raise RuntimeError('cloud_'+operation+'_exit_'+str(result.returncode))
    data = json.loads(result.stdout)
    if operation == 'GetJob':
        checked = public.observation(job, data, WORKSPACE)
        if int(data.get('RequestGPU',0)) != 16:
            raise ValueError('wrong_cli_job_shape')
        return checked
    if data.get('JobId') != job or not isinstance(data.get('RequestId'),str) or not data['RequestId']:
        raise RuntimeError('ambiguous_StopJob_reply')
    return {k:data[k] for k in ('JobId','RequestId')}


def save(state):
    atomic(STATE, state)


def release(job, state):
    # Final fresh checks after the (potentially slow) output hashing. One cloud request
    # at a time. An ambiguous response is retried on this ID only after a new cloud read.
    old_intent = state['stop_intents'].get(job, {})
    if old_intent and (now()-parsed(old_intent['utc'])).total_seconds() < 120:
        return
    bound, live, control = pool_state(job)
    claims = unresolved(job)
    if bound['status'] != 'BOUND' or not stopping_safe(live, control, claims, now()):
        return
    receipt = state['handoff'].get(job,{}).get('drained')
    if not receipt or sha(Path(receipt['file'])) != receipt['sha256']:
        return
    def authorized(old):
        fresh = snapshots()
        remember_starts(state, fresh)
        d = decision(now(),state['arrivals'],fresh)
        return (old == job and now() >= OPEN and d is not None and d['next_old'] == job
                and cli_job(job,'GetJob')['status'] == 'Running')
    if not authorized(job):
        return
    intent = {'utc':now().isoformat(),'old':job,'attempt':old_intent.get('attempt',0)+1,'handoff':receipt}
    state['stop_intents'][job] = intent
    save(state)
    events('StopJob_intent', **{'old':job,'attempt':intent['attempt']})
    result = cli_job(job,'StopJob',authorize=authorized)
    state['stop_intents'][job]['accepted'] = result
    save(state)
    events('StopJob_received', old=job, **result)


def reconcile_terminal_claims(job, state, terminal_receipt):
    """Close only this project's orphaned process receipts after a real cloud terminal."""
    pending=unresolved(job)
    if not pending:
        return
    if cli_job(job,'GetJob')['status'] not in TERMINAL:
        return
    for ident in pending:
        if not ident.startswith('c4-'):
            continue
        task_file=MAIN/'tasks'/(ident+'.json')
        owner_file=MAIN/'claims'/ident/'OWNER.json'
        if not owner_file.is_file() or not task_file.is_file():
            continue
        owner,spec=read(owner_file),read(task_file)
        working=Path(spec['cwd'].replace('{workspace}',str(WORK))).resolve()
        if (owner.get('node')!=job+'-master-0' or owner.get('instance_id')!=job
                or not working.is_relative_to(TASK) or spec.get('id')!=ident):
            continue
        record=HANDOFF/job/'interrupted-science'/(ident+'.json')
        if not record.is_file():
            atomic(record,{'task':ident,'old_job':job,'verified_cloud_terminal':state['cloud'][job],
                  'scientific_recovery_required':True,'original_spec':stamped(task_file),'owner':stamped(owner_file),
                  'shared_scientific_outputs':terminal_receipt,'claim_dir':str(owner_file.parent),
                  'status':'old process has ended; inspect sealed scene receipts before any remaining-scene retry'})
        if (MAIN/'results'/(ident+'.json')).exists():
            continue
        result=subprocess.run([POOL,'--pool',str(MAIN),'resolve',ident,'--confirm-stopped','--reason',
                   'Verified terminal DLC '+job+'; CPFS recovery manifest '+str(record)],capture_output=True,timeout=90)
        events('interrupted_science_receipt',old=job,task=ident,returncode=result.returncode,manifest=str(record))


def record_node(job, view, state, target):
    at = now()
    bound, live, control = pool_state(job)
    tasks = set(state['seen_tasks'].setdefault(job,[]))
    tasks.update(t['id'] for t in live['tasks'])
    state['seen_tasks'][job] = sorted(tasks)
    history = state['handoff'].setdefault(job,{})
    if 'initial_shared_outputs' not in history and view['status'] == 'Running':
        history['initial_shared_outputs'] = persist(job,state,'initial_shared_outputs')
        save(state)
    if bound['status'] == 'RETIRED':
        if view['status'] in TERMINAL:
            state['retired'][job] = bound.get('retired_at')
        return
    if view['status'] in TERMINAL:
        if not history.get('terminal'):
            history['terminal'] = persist(job,state,'terminal')
            save(state)
        reconcile_terminal_claims(job,state,history['terminal'])
        if not unresolved(job):
            retired = node_command('retire',job)
            state['retired'][job] = retired['retired_at']
            events('cloud_terminal_pool_retired', old=job, cloud=view['status'])
        return
    if view['status'] != 'Running' or not view.get('start') or not view.get('limit_minutes'):
        return
    limit = expiry(view)
    # Allow 90 minutes for the currently measured 16-card batch lengths.
    prep = min(limit, OPEN) - dt.timedelta(minutes=90)
    if at < prep:
        return
    if not control.get('drain'):
        node_command('drain',job)
        events('node_drain',old=job,expected_limit=limit.isoformat())
    if 'before_exit' not in history:
        history['before_exit'] = persist(job,state,'before_exit')
        save(state)
    if stopping_safe(live,control,[],now()):
        claims = unresolved(job)
        if not claims and 'drained' not in history:
            history['drained'] = persist(job,state,'drained')
            save(state)
            events('drained_and_saved',old=job,receipt=history['drained'])
    if target and target['next_old'] == job and history.get('drained'):
        release(job,state)


def tick(state):
    views = snapshots()
    old_arrivals = dict(state['arrivals'])
    remember_starts(state,views)
    for job, row in views.items():
        if state['cloud'].get(job,{}).get('status') != row['status']:
            events('cloud_status',job=job,status=row['status'])
    state['cloud'].update(views)
    for job in NEW:
        if job in state['arrivals'] and job not in old_arrivals:
            events('new_running',job=job,cloud_time=state['arrivals'][job])
    target = decision(now(),state['arrivals'],views)
    if target != state.get('decision') and target:
        events('rotation_decision', **target)
    state.update(decision=target, sampled_utc=now().isoformat(),pid=os.getpid(),
                 fresh_cloud_jobs=sorted(views))
    save(state)
    for job in OLD:
        if job in views:
            try:
                record_node(job,views[job],state,target)
            except Exception as exc:
                events('old_node_retry',old=job,category=type(exc).__name__,detail=str(exc)[:220])
    save(state)
    if set(state['retired']) == set(OLD):
        final = {k:state[k] for k in ('sampled_utc','arrivals','cloud','retired','handoff','stop_intents','decision')}
        atomic(RECORDS/'rotation-final.json',final)
        return True
    return False


def run():
    RECORDS.mkdir(exist_ok=True,parents=True)
    RUNTIME.mkdir(exist_ok=True,parents=True)
    with (RUNTIME/'guardian.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state = read(STATE) if STATE.is_file() else {k:{} for k in ('arrivals','cloud','retired','handoff','seen_tasks','stop_intents')}
        events('guardian_start',pid=os.getpid(),open_utc=OPEN.isoformat())
        while True:
            try:
                if tick(state):
                    return
            except Exception as exc:
                events('monitor_retry',category=type(exc).__name__,detail=str(exc)[:220])
            # Queue observation continues throughout the late-arrival window.
            delay = 15 if now() >= OPEN-dt.timedelta(minutes=2) else 45
            time.sleep(delay)


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        run()
    else:
        raise SystemExit('usage: rotation_dec07.py run')
