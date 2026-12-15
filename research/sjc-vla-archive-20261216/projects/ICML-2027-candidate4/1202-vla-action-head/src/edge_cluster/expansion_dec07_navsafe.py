"""Transfer unclaimed parts of the signed hard-B NavSafe run."""

import fcntl
import json
from pathlib import Path
import subprocess
import sys

import expansion_dec07 as intake
import expansion_dec07_node as nodes

sys.path.insert(0,str(nodes.TASK/'src/edge_external'))
import human_hard_b_navsafe_intake as native


HOME = native.HOME
ROOT = native.ARCHIVE
MAIN = nodes.MAIN
PROGRAM = Path(native.__file__).resolve()
GATE = HOME/'matched-gate/complete.json'
ACCEPTED = HOME/'matched-with-b/complete.json'
COMPARED_A = native.hard.RUNTIME/'navsafe/human-final-a/matched-full/complete.json'
PREFIX = 'c4-dec07-navsafe-hard-b-'


def old_name(part):
    return native.hard.PREFIX+native.PARTS[part]


def result(pool,name):
    p=pool/'results'/f'{name}.json'
    return nodes.read(p) if p.is_file() else None


def complete(part):
    receipts=(result(MAIN,old_name(part)),result(nodes.POOL,PREFIX+part))
    return any(item and item['status']=='COMPLETE' for item in receipts)


def reserve(part,job):
    """Use the same atomic mkdir exclusion as the old public queue worker."""
    signed=native.authority(part)
    if signed.is_file():
        return nodes.read(signed)
    name=old_name(part)
    spec=MAIN/'tasks'/f'{name}.json'
    claim=MAIN/'claims'/name
    marker=claim/'CANDIDATE4_TRANSFER_HOLD.json'
    archive=ROOT/'original-tasks'/f'{name}.json'
    if result(MAIN,name) or (MAIN/'invalid'/f'{name}.json').is_file():
        return None
    if not marker.is_file():
        if not spec.is_file():
            return None
        expected=nodes.read(HOME/'queue.json')['tasks'][name]
        if nodes.sha(spec)!=expected:
            raise ValueError('Original hard B task no longer matches its preregistration: '+name)
        try:
            claim.mkdir(exist_ok=False)
        except FileExistsError:
            return None
        nodes.write(marker,{'pool_transfer_reservation':True,'old_task':name,'original_raw_sha256':expected,
                            'new_job':job,'time':nodes.timestamp()})
    history=nodes.read(marker)
    if history['old_task']!=name or (claim/'OWNER.json').exists() or result(MAIN,name):
        raise ValueError('The old public allocator owns an attempted transfer')
    if spec.is_file():
        archive.parent.mkdir(parents=True,exist_ok=True)
        if archive.exists():
            raise ValueError('Incompatible double archive for '+name)
        spec.replace(archive)
    if not archive.is_file() or nodes.sha(archive)!=history['original_raw_sha256']:
        raise ValueError('Archived original task byte comparison failed')
    moved={'old_task':name,'scoped_task':PREFIX+part,'new_job':history['new_job'],
           'original_task_sha256':history['original_raw_sha256'],'archived_original_task':str(archive),
           'immutable_scientific_inputs':native.stage_hashes(),'reserve':str(marker),
           'old_never_claimed_by_worker':True,'unchanged_renderer_and_manifest':True}
    nodes.write(signed,moved)
    return moved


def scoped(name,job,part,shape,priority,required,code):
    spec=nodes.POOL/'tasks'/f'{name}.json'
    if spec.is_file():
        if nodes.read(spec)['argv'][-2:]!=[part,job]:
            raise ValueError('Existing scoped definition binds a different worker or case split')
        return 'EXISTING_SCOPED_DEFINITION'
    cmd=[sys.executable,'-B',str(intake.MANAGER),'submit','--job',job,'--id',name,'--program',str(PROGRAM),
         '--gpus',str(shape['gpus']),'--cpus',str(shape['cpus']),'--memory',str(shape['memory_gb']),'--priority',str(priority)]
    for path in required:
        cmd.extend(('--require-input',str(path)))
    for path in code:
        cmd.extend(('--code',str(path)))
    subprocess.run([*cmd,'--',part,job],cwd=nodes.TASK,check=True,capture_output=True,text=True,timeout=80)
    return 'SCOPED_SIGNED'


def stage(part,job):
    data=reserve(part,job)
    if data is None:
        return 'PRESERVE_EXISTING_MAIN_PHYSICAL_TASK'
    original=Path(data['archived_original_task'])
    spec=nodes.read(original)
    need=[native.authority(part),*native.FROZEN_FILES]
    if part=='gate':
        need.extend((native.hard.HUG/'complete.json',native.hard.HUG/'protocol.json'))
    elif part in ('p00','p02'):
        need.extend((GATE,native.hard.APPROVED))
    else:
        need.extend((GATE,native.hard.APPROVED,*(HOME/key/'accepted.json' for key in native.hard.CASES)))
    code=[PROGRAM,Path(__file__).resolve(),native.authority(part),original]
    code.extend(Path(name.replace('{workspace}',str(nodes.WORKSPACE))) for name in spec['code_files'])
    return scoped(PREFIX+part,data['new_job'],part,spec['resources'],spec['priority'],need,code)


def release():
    if not complete('gate') or not GATE.is_file():
        return False
    evidence=nodes.read(GATE)
    if (evidence['main']!=native.hard.NAME or evidence['scenes']!=16 or evidence['aggregate'][native.hard.NAME]['scored']!=16
            or not evidence['official_navsafe_scorer'] or not evidence['first_camera_history_and_state_verified_on_each_case']):
        raise ValueError('The native gate must cover the entire fixed 16')
    schedule=nodes.read(native.hard.QUEUE)
    frozen=nodes.read(HOME/'freeze.json')
    membership=set(frozen['gate_tokens'])
    for key in ('0','2'):
        pool=schedule['pairs'][key]
        current=[t for names in pool['groups'].values() for t in names]
        if len(current)!=132 or len(set(current))!=132 or set(current)!=set(pool['order']) or membership.intersection(current):
            raise ValueError('Hard B NavSafe must keep two disjoint previously frozen 132-scene groups')
        membership.update(current)
    if membership!={row['token'] for row in frozen['rows']} or len(membership)!=280:
        raise ValueError('Hard B NavSafe roster drift after the physical gate')
    doc={'status':'RELEASED_FIXED_HARD_B_264_AFTER_TRUE_16','actor':native.hard.NAME,'gate_scenes':16,'full_scenes':280,
         'native_gate':str(GATE),'native_gate_sha256':nodes.sha(GATE),'immutable_scientific_inputs':native.stage_hashes(),
         'scope':'Already dual-qualified fixed v2-only B; no NavSafe score threshold or parameter changes'}
    approved=native.hard.APPROVED
    if not approved.is_file():
        nodes.write(approved,doc)
    elif nodes.read(approved)!=doc:
        raise ValueError('An existing full-roster release differs from the original physical gate')
    return True


def available(jobs):
    busy={nodes.read(native.authority(part))['new_job'] for part in ('gate','p00','p02')
          if native.authority(part).is_file() and not complete(part)}
    available_jobs=[]
    for job in jobs:
        if job in busy:
            continue
        state=nodes.POOL/'nodes'/f'{job}-master-0'/'LIVE.json'
        if state.is_file() and any(task['allocation']['devices'] for task in nodes.read(state).get('tasks',[])):
            continue
        available_jobs.append(job)
    return available_jobs


def authenticated(jobs):
    admitted=[]
    for job in jobs:
        home=nodes.ROOT/job
        ready=home/'admission-ready.json'
        if not ready.is_file():
            continue
        accepted=nodes.read(ready)
        current=intake.node_fresh(nodes.POOL/'nodes'/f'{job}-master-0'/'LIVE.json',job)
        if (current is not None and accepted['status']=='ADMITTED_REAL_16' and accepted['job']==job
                and accepted['pool']==str(nodes.POOL) and nodes.sha(Path(accepted['proof']))==accepted['probe_sha256']):
            admitted.append(job)
    return admitted


def stage_a_pair(jobs):
    if not (COMPARED_A.is_file() and ACCEPTED.is_file()):
        return 'WAITING_FOR_BOTH_NATIVE_280_SCENE_ACCEPTANCES'
    scoped_name=PREFIX+'pair-a'
    old_name_=native.hard.PREFIX+'pair-a'
    if (nodes.POOL/'tasks'/f'{scoped_name}.json').is_file() or (MAIN/'tasks'/f'{old_name_}.json').is_file():
        return 'PAIRED_A_SUMMARY_QUEUED'
    if jobs:
        return scoped(scoped_name,jobs[0],'pair-a',{'gpus':0,'cpus':10,'memory_gb':40},-6,[ACCEPTED,COMPARED_A],[PROGRAM])
    job=native.hard.SECOND_DLC
    cmd=[sys.executable,'-B','src/edge_cluster/submit.py',old_name_,'--job',job,'--mem','40','--gpus','0',
         '--cpus','10','--priority','-6','--code',str(PROGRAM),'--require-input',str(ACCEPTED),'--require-input',str(COMPARED_A)]
    subprocess.run([*cmd,'--','{python}','-B',str(PROGRAM),'pair-a',job],cwd=nodes.TASK,check=True,capture_output=True,text=True,timeout=80)
    return 'PAIRED_A_SUMMARY_QUEUED'


def annotate_full():
    if not ACCEPTED.is_file():
        return
    native_run=nodes.read(ACCEPTED)
    if native_run['main']!=native.hard.NAME or native_run['scenes']!=280 or not native_run['official_navsafe_scorer']:
        raise ValueError('The linked native full acceptance must cover the exact 280 case hard B')
    path=HOME/'native-280-B-identity.json'
    if not path.is_file():
        nodes.write(path,{'main':native.hard.NAME,'B_eligibility':native.hard.native.local.reference(native.hard.READY),
            'original_native_summary':native.hard.native.local.reference(ACCEPTED),'scene_rows':native_run['csv'],
            'actual_DS':native_run['aggregate'][native.hard.NAME]['DS'],'first_observation_on_all_280':True,
            'physical_placements':{part:native.authorized_job(part) for part in ('gate','p00','p02')}})


def phase_status(part):
    signed=native.authority(part)
    pool,name=(nodes.POOL,PREFIX+part) if signed.is_file() else (MAIN,old_name(part))
    key=pool/'claims'/name
    final=result(pool,name)
    if final:
        return {'public_task':name,'state':final['status'],'node':final.get('node')}
    if (key/'OWNER.json').is_file():
        owner=nodes.read(key/'OWNER.json')
        progress=key/'PROGRESS.json'
        return {'public_task':name,'state':'CLAIMED','node':owner['node'],
                'progress':nodes.read(progress) if progress.is_file() else None}
    if signed.is_file() and not (pool/'tasks'/f'{name}.json').is_file():
        return {'public_task':name,'state':'AWAITING_SCOPED_SIGNING','authorized_job':nodes.read(signed)['new_job']}
    reserve_path=key/'CANDIDATE4_TRANSFER_HOLD.json'
    if key.is_dir() and not reserve_path.is_file():
        return {'public_task':name,'state':'ORIGINAL_CLAIM_OWNER_NOT_YET_OBSERVED'}
    return {'public_task':name,'state':'WAITING_PUBLIC_CLAIM','currently_uses_original_queue':not signed.is_file()}


def tick(jobs):
    jobs=authenticated(jobs)
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'handoff.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        actions={}
        for part in native.PARTS:
            selected=native.authority(part)
            if selected.is_file() and not (nodes.POOL/'tasks'/f'{PREFIX+part}.json').is_file():
                site=nodes.read(selected)['new_job']
                if site in jobs:
                    actions[part]=stage(part,site)
        if not complete('gate') and available(jobs):
            actions['gate']=stage('gate',available(jobs)[0])
        approved=release()
        if approved:
            for part in ('p00','p02'):
                slot=available(jobs)
                if not complete(part) and slot:
                    actions[part]=stage(part,slot[0])
            moved=any(native.authority(part).is_file() for part in ('gate','p00','p02'))
            if moved and jobs and all(complete(part) for part in ('gate','p00','p02')) and not ACCEPTED.is_file():
                actions['summary']=stage('summary',jobs[0])
        annotate_full()
        actions['A_pair']=stage_a_pair(jobs)
        out={'status':'HARD_B_NAVSAFE_INTAKE_ACTIVE','time':nodes.timestamp(),'admitted_jobs':list(jobs),
             'gate_accepted_released_264':approved,'completed_280':ACCEPTED.is_file(),'actions':actions,
             'formal_public_phases':{part:phase_status(part) for part in native.PARTS}}
        nodes.write(ROOT/'latest.json',out)
        return out


if __name__=='__main__':
    if any(job not in nodes.JOBS for job in sys.argv[1:]):
        raise ValueError('Use only currently admitted replacement node IDs')
    print(json.dumps(tick(sys.argv[1:]),ensure_ascii=False),flush=True)
