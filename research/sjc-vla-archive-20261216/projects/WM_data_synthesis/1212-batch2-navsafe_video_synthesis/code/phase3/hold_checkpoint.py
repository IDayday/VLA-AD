"""Seal all committed cameras across old runs and continuations, without enqueueing work."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import datetime
from common import *
from batch_edits import check_episode,freeze
from checkpoint_resume import no_generation
from render_episode import run_episode,verify_camera

def main():
    deploy=ROOT/'dlc-run';continuation=deploy/'resume-20261213'
    hold=continuation/'hold-20261213';hold.mkdir(exist_ok=True)
    schedule=read(deploy/'schedule.json');current=read(Path(schedule['formal_plan']))
    stopped=[]
    for node in current['nodes']:
        state=read(Path(node['run'])/'pause/state.json')
        if state['status']!='PAUSED_GROUP_EMPTY':raise ValueError('Task still active '+node['id'])
        stopped.append(dict(id=node['id'],node=state['node'],run=node['run'],stopped=state['finished']))
    source=read(Path(schedule['collection']))
    finished=[];pending=[];saved=[];rescue=[];origin={};new_verified=[]
    # Previously sealed full cases keep their existing verification. New work
    # is checked against the exact original camera manifests and frame receipts.
    previous=read(continuation/'checkpoint.json')
    sealed={k for n in previous['by_node'] for k in n['verified']}
    sealed.update(r['sample_id'] for r in lines(source['nodes'][0]['manifest']))
    to_verify=[]
    for node in source['nodes']:
        if digest(node['manifest'])!=node['sha256']:raise ValueError('Changed source manifest')
        for ep in lines(node['manifest']):
            key=ep['sample_id'];base=Path(ep.get('resume_run',node['run']))
            folder=base/'rendered';work=base/'episodes'/key
            available=[c for c in ep['cameras'] if (folder/(c['sample_id']+'.json')).is_file()]
            for camera in available:
                record=read(folder/(camera['sample_id']+'.json'))
                saved.append(dict(sample_id=key,camera=camera['sample_id'],run=str(base),
                    video_sha256=record['video_sha256'],manifest_sha256=record['manifest_sha256']))
            if len(available)==len(ep['cameras']):
                if not (work/'complete.json').is_file():
                    run_episode(ep,folder,1212,30,no_generation);rescue.append(key)
                finished.append(ep);origin[key]=str(base)
                if key not in sealed:to_verify.append((ep,base))
            else:
                row=deepcopy(ep)
                if available:
                    row['resume_run']=str(base)
                    for camera in available:
                        record=read(folder/(camera['sample_id']+'.json'))
                        group=next((f for f in work.glob('*.jsonl') if digest(f)==record['manifest_sha256']),None)
                        if group is None:raise ValueError('Missing camera input '+camera['sample_id'])
                        verify_camera(folder,camera['sample_id'],digest(group),1212,30)
                else:row.pop('resume_run',None)
                pending.append(row)
    def verify(item):
        ep,base=item;check_episode(ep,base,dict(seed=1212,steps=30));return ep['sample_id']
    with ThreadPoolExecutor(4) as pool:new_verified=list(pool.map(verify,to_verify))
    ids=[r['sample_id'] for r in finished+pending]
    if len(ids)!=4074 or len(set(ids))!=4074:raise ValueError('Lost case coverage')
    if len(saved)!=len({r['camera'] for r in saved}):raise ValueError('Repeated committed camera')
    if sum(len(r['cameras']) for r in finished+pending)!=5869:raise ValueError('Lost camera coverage')
    emit(hold/'pending.jsonl',pending);emit(hold/'completed.jsonl',finished)
    emit(hold/'saved-cameras.jsonl',saved)
    grouped=defaultdict(list)
    for ep in finished:grouped[origin[ep['sample_id']]].append(ep)
    nodes=[]
    for i,(folder,rows) in enumerate(grouped.items()):
        manifest=hold/f'completed-source-{i:02d}.jsonl';freeze(manifest,rows)
        nodes.append(dict(id=f'held-completed-{i:02d}',run=folder,manifest=str(manifest),sha256=digest(manifest),
            episodes=len(rows),cameras=sum(len(r['cameras']) for r in rows)))
    save_json(hold/'completed-plan.json',dict(source,nodes=nodes,episodes=len(finished),cameras=sum(n['cameras'] for n in nodes)))
    inflight=[]
    for node in current['nodes']:
        early=Path(node['run'])/'pause/early-release.json'
        if early.exists():inflight.extend(read(early)['ranks'])
    entry={r['sample_id']:r for r in pending}
    repeats=[]
    for row in inflight:
        key=row['camera'].split('--')[0];ep=entry[key]
        camera=next(c for c in ep['cameras'] if c['sample_id']==row['camera'])
        repeats.append(dict(sample_id=key,cameras=[camera],last_logged_step=row['last_logged_step']))
    emit(hold/'aborted-inflight.jsonl',repeats)
    receipt=dict(status='USER_HOLD',resume_authorized=False,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        complete=len(finished),remaining=len(pending),committed_cameras=len(saved),missing_cameras=5869-len(saved),
        partial_cases=sum('resume_run' in r for r in pending),
        partial_cameras=len(saved)-sum(len(ep['cameras']) for ep in finished),
        newly_verified=new_verified,rescued=rescue,stopped_tasks=stopped,
        aborted_inflight_samples=len(repeats),aborted_inflight_cameras=sum(len(r['cameras']) for r in repeats),
        future_retry_reservation_required=len(repeats),prior_checkpoint=str(continuation/'checkpoint.json'),
        pending=str(hold/'pending.jsonl'),saved_cameras=str(hold/'saved-cameras.jsonl'),
        note='No rendering, training or QA task will be requeued until user explicitly resumes.')
    save_json(hold/'checkpoint.json',receipt)
    schedule.update(status='USER_HOLD',resume_authorized=False,hold_checkpoint=str(hold/'checkpoint.json'),
        active=False,remaining=len(pending),committed_cameras=len(saved),missing_cameras=5869-len(saved))
    save_json(deploy/'schedule.json',schedule);save_json(hold/'schedule.json',schedule)
    print('HELD_CHECKPOINT',receipt['complete'],receipt['remaining'],receipt['committed_cameras'],receipt['missing_cameras'],
        'partial',receipt['partial_cases'],receipt['partial_cameras'],'aborted',len(repeats),flush=True)
if __name__=='__main__':main()
