"""Seal one stopped shard so its node can be released while other shards continue."""
import argparse,datetime
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from common import *
from batch_edits import check_episode
from render_episode import run_episode,verify_camera
from checkpoint_resume import no_generation
DEST=ROOT/'dlc-run/window-20261214'
def checkpoint(index):
    plan=read(DEST/'plan.json');node=plan['nodes'][index];run=Path(node['run'])
    if read(run/'pause/state.json')['status']!='PAUSED_GROUP_EMPTY':raise ValueError('Node task still active')
    root=DEST/'checkpoints'/f'node-{index:03d}';root.mkdir(parents=True,exist_ok=True)
    complete=[];pending=[];saved=[];origin={};rescued=[];checks=[]
    for episode in lines(node['manifest']):
        key=episode['sample_id'];base=Path(episode.get('resume_run',run));folder=base/'rendered';work=base/'episodes'/key
        available=[c for c in episode['cameras'] if (folder/(c['sample_id']+'.json')).is_file()]
        origin[key]=str(base)
        for cam in available:
            receipt=read(folder/(cam['sample_id']+'.json'))
            saved.append(dict(sample_id=key,camera=cam['sample_id'],run=str(base),video_sha256=receipt['video_sha256'],
                manifest_sha256=receipt['manifest_sha256']))
        if len(available)==len(episode['cameras']):
            if not (work/'complete.json').is_file():run_episode(episode,folder,1212,30,no_generation);rescued.append(key)
            complete.append(episode);checks.append((episode,base))
        else:
            row=deepcopy(episode)
            if available:
                row['resume_run']=str(base)
                for camera in available:
                    proof=read(folder/(camera['sample_id']+'.json'))
                    manifest=next((p for p in work.glob('*.jsonl') if digest(p)==proof['manifest_sha256']),None)
                    if manifest is None:raise ValueError('Missing original camera input')
                    verify_camera(folder,camera['sample_id'],digest(manifest),1212,30)
            else:row.pop('resume_run',None)
            pending.append(row)
    def verify(item):
        ep,base=item;check_episode(ep,base,dict(seed=1212,steps=30));return ep['sample_id']
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,checks))
    if len(complete)+len(pending)!=node['episodes']:raise ValueError('Case count changed')
    if len(saved)!=len({r['camera'] for r in saved}):raise ValueError('Duplicate camera')
    emit(root/'completed.jsonl',complete);emit(root/'pending.jsonl',pending);emit(root/'saved-cameras.jsonl',saved)
    save_json(root/'origins.json',origin)
    lookup={e['sample_id']:e for e in pending};aborted=[]
    for log in run.glob('rank-*.log'):
        text=log.read_text(errors='replace').splitlines();starts=[x.split(' ',1)[1] for x in text if x.startswith('START ')]
        if not starts:continue
        camera=starts[-1];key=camera.split('--')[0]
        if key not in lookup:continue
        ep=lookup[key];base=Path(ep.get('resume_run',run))
        if (base/'rendered'/(camera+'.json')).exists():continue
        row=next(c for c in ep['cameras'] if c['sample_id']==camera)
        steps=[int(x.split()[2]) for x in text if x.startswith('STEP '+camera+' ')]
        aborted.append(dict(sample_id=key,cameras=[row],last_logged_step=steps[-1] if steps else 0,task=node['id']))
    emit(root/'aborted-inflight.jsonl',aborted)
    baseline=node['cameras']-plan['missing_cameras'][index]
    receipt=dict(status='SAVED',task=node['id'],job=node['target_job'],time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        complete=len(complete),remaining=len(pending),saved_cameras=len(saved),new_cameras=len(saved)-baseline,
        missing_cameras=node['cameras']-len(saved),partial=sum('resume_run' in e for e in pending),verified=verified,rescued=rescued,
        root=str(root),release_after=node['release_after'],aborted_inflight=len(aborted))
    save_json(root/'checkpoint.json',receipt)
    print('WINDOW_CHECKPOINT',index,len(complete),len(pending),'new cameras',receipt['new_cameras'],flush=True)
    return receipt
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('index',type=int);a=p.parse_args();checkpoint(a.index)
