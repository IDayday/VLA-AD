"""Seal committed output, rebuild two lower-priority shards and retain partial camera work."""
import argparse,shutil,subprocess
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from copy import deepcopy
from common import *
from batch_edits import check_episode,freeze
from render_episode import run_episode,verify_camera
from editpack import filtered
import launch

DEPLOY=ROOT/'dlc-run'
DEST=DEPLOY/'resume-20261213'
NEW_GROUP='wm2-phase3-video-resume-20261213'
def no_generation(editor,output,steps,seed):
    for camera in lines(editor):
        verify_camera(output,camera['sample_id'],digest(editor),seed,steps)

def inventory(node):
    folder=Path(node['run'])
    state=read(folder/'pause/state.json')
    if state['status']!='PAUSED_GROUP_EMPTY':raise ValueError('Pause has not completed '+node['id'])
    all_episodes=list(lines(node['manifest']))
    pending=[];done=[];partial=[];rescued=[];cached=[]
    existing={p.stem for p in (folder/'rendered').glob('*.json')}
    for episode in all_episodes:
        key=episode['sample_id'];proof=folder/'episodes'/key/'complete.json'
        available=[r['sample_id'] for r in episode['cameras'] if r['sample_id'] in existing]
        if not proof.is_file() and len(available)==len(episode['cameras']):
            run_episode(episode,folder/'rendered',1212,30,no_generation)
            rescued.append(key)
        if proof.is_file():done.append(episode)
        else:
            ep=deepcopy(episode)
            if available:
                ep['resume_run']=str(folder)
                partial.append(key);cached.extend(available)
            pending.append(ep)
    def verify(ep):check_episode(ep,folder,dict(seed=1212,steps=30));return ep['sample_id']
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,done))
    # Every saved partial camera still has its original group manifest. Verify it
    # independently before granting the next task permission to append this case.
    for episode in pending:
        work=folder/'episodes'/episode['sample_id']
        for row in episode['cameras']:
            key=row['sample_id']
            if key not in existing:continue
            record=read(folder/'rendered'/(key+'.json'))
            origin=next((p for p in work.glob('*.jsonl') if digest(p)==record['manifest_sha256']),None)
            if origin is None:raise ValueError('Missing original camera group '+key)
            verify_camera(folder/'rendered',key,digest(origin),1212,30)
    atomic_path=folder/'pause/continuation.json'
    proposed=dict(sample_ids=partial,checkpoint=str(DEST/'checkpoint.json'),next_group=NEW_GROUP)
    if atomic_path.exists() and read(atomic_path)!=proposed:raise ValueError('Partial output already reserved by a different continuation')
    save_json(atomic_path,proposed)
    return dict(node=node,done=done,pending=pending,partial=partial,cached=cached,rescued=rescued,verified=verified)

def patched_plan(groups,folder,preflight,priority):
    launch.GROUP=NEW_GROUP;launch.PRIORITY=priority
    plan=launch.make(groups,folder,preflight,'resume-20261213')
    for node in plan['nodes']:
        node['worker_argv'][2]='phase3/resume_node'
        args=node['pool_argv'];cut=args.index('--')
        args=args[:cut]
        for file in ['code/phase3/resume_node.py','code/phase3/resume_rank.py','code/phase3/resume_rank.sh']:
            args+=['--code',str(TASK/file)]
        args+=['--require-path','/usr/local/PPU_SDK/envsetup.sh']
        args+=['--',*node['worker_argv']]
        node['pool_argv']=args
    save_json(folder/'active-plan.json',plan)
    return plan

def prepare():
    DEST.mkdir(exist_ok=True)
    initial=read(DEPLOY/'schedule.json')
    original=read(Path(initial['formal_plan']))
    if initial.get('group')==NEW_GROUP:raise ValueError('Already prepared')
    save_json(DEST/'previous-schedule.json',initial)
    save_json(DEST/'previous-plan.json',original)
    inventories=[inventory(n) for n in original['nodes']]
    remaining=[ep for inv in inventories for ep in inv['pending']]
    finished=[ep for inv in inventories for ep in inv['done']]
    current=set(ep['sample_id'] for ep in remaining+finished)
    if len(current)!=4059 or len(remaining)+len(finished)!=4059:raise ValueError('Lost original case coverage')
    checkpoint=dict(status='PAUSED_AND_VERIFIED',original=original,complete=len(finished),remaining=len(remaining),
       committed_cameras=sum(len(e['cameras']) for e in finished)+sum(len(i['cached']) for i in inventories),
       reused_partial_cameras=sum(len(i['cached']) for i in inventories),
       rescued=sum(len(i['rescued']) for i in inventories),by_node=[dict(id=i['node']['id'],run=i['node']['run'],complete=len(i['done']),
         remaining=len(i['pending']),partial=len(i['partial']),cached=len(i['cached']),verified=i['verified']) for i in inventories])
    save_json(DEST/'checkpoint.json',checkpoint)
    emit(DEST/'pending.jsonl',remaining)
    all_origins={e['sample_id']:i['node'] for i in inventories for e in i['done']}
    emit(DEST/'committed.jsonl',finished)
    source=DEPLOY/'revised-inputs'
    filtered(source,DEST/'inputs',{e['sample_id'] for e in remaining})
    # All existing nonterminal tasks are ahead of the continuation, including
    # their already registered dependency stages.
    status=read(DEPLOY/'requeue-before.json')
    others=[r for r in status['tasks'] if not r['id'].startswith('wm2-p3') and r['status'] not in ['COMPLETE','FAILED','INVALID','LOST','CANCELLED']]
    priority=max(r['priority'] for r in others)+1
    caps=[(len(remaining)+1)//2,len(remaining)//2]
    grouped=[[],[]];loads=[0,0]
    for episode in remaining:
        candidates=[i for i in range(2) if len(grouped[i])<caps[i]]
        idx=min(candidates,key=lambda i:(loads[i],len(grouped[i]),i))
        grouped[idx].append(episode)
        reused=set()
        if episode.get('resume_run'):
            old=Path(episode['resume_run'])/'rendered'
            reused={r['sample_id'] for r in episode['cameras'] if (old/(r['sample_id']+'.json')).is_file()}
        loads[idx]+=len(episode['cameras'])-len(reused)
    plan=patched_plan(grouped,DEST/'batch',DEST/'inputs',priority)
    # Retain the already accepted 15-case smoke subset and the two sealed old runs.
    previous_collection=read(DEPLOY/'collect-revised.json')
    sources=[previous_collection['nodes'][0]]
    for idx,i in enumerate(inventories):
        if not i['done']:continue
        manifest=DEST/f'committed-node-{idx:02d}.jsonl';freeze(manifest,i['done'])
        sources.append(dict(i['node'],manifest=str(manifest),sha256=digest(manifest),
           episodes=len(i['done']),cameras=sum(len(e['cameras']) for e in i['done'])))
    sources.extend(plan['nodes'])
    full=dict(plan,preflight=str(source),source_sha256=digest(source/'scenes-for-training.json'),
              nodes=sources,episodes=4074,cameras=5869)
    selected=[e['sample_id'] for n in sources for e in lines(n['manifest'])]
    if len(selected)!=4074 or len(set(selected))!=4074 or sum(n['cameras'] for n in sources)!=5869:raise ValueError('Bad collection coverage')
    save_json(DEST/'collect.json',full)
    next_schedule=dict(initial,group=NEW_GROUP,priority=priority,formal=caps,formal_plan=str(DEST/'batch/active-plan.json'),
      collection=str(DEST/'collect.json'),submitted=False,previous_checkpoint=str(DEST/'checkpoint.json'),
      missing_cameras=loads,old_complete=len(finished),continuation=True)
    save_json(DEST/'schedule.json',next_schedule)
    save_json(DEPLOY/'schedule.json',next_schedule)
    # Freeze two complete scientific-validation cohorts. Both depend on the new
    # render tasks, while their old committed clips are reused without regeneration.
    eligible=[r for n in sources for r in lines(n['manifest'])]
    ids=[set(e['sample_id'] for e in eligible[::2]),set(e['sample_id'] for e in eligible[1::2])]
    qa=[]
    for k,keep in enumerate(ids):
        cohort=[]
        for j,node in enumerate(sources):
            subset=[e for e in lines(node['manifest']) if e['sample_id'] in keep]
            if not subset:continue
            file=DEST/f'qa-{k:02d}-source-{j:02d}.jsonl';freeze(file,subset)
            cohort.append(dict(node,manifest=str(file),sha256=digest(file),episodes=len(subset),
                cameras=sum(len(e['cameras']) for e in subset)))
        file=DEST/f'qa-plan-{k:02d}.json'
        save_json(file,dict(full,nodes=cohort,episodes=len(keep),cameras=sum(n['cameras'] for n in cohort)))
        qa.append(str(file))
    save_json(DEST/'quality-plans.json',qa)
    print('CHECKPOINT',checkpoint['complete'],checkpoint['committed_cameras'],checkpoint['reused_partial_cameras'])
    print('REMAINING',caps,'new_cameras',loads,'priority',priority)
if __name__=='__main__':prepare()

