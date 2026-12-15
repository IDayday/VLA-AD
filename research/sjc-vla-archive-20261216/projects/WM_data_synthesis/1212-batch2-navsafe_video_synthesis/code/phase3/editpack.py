"""Freeze only the eligible world-model portion and keep the new manifests offline."""
import argparse,subprocess,shutil
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from common import *
from camera import sha
from batch_edits import prepare,episodes
from render_node import preflight
from extension_appearance import assets,choose,CROPS
from extension_events import PROPS
from prepare_inputs import reference
from source_spacing import case_spacing
from verify_batch_preview import verify_assets
from event_motion import actor_pose

def call(*args):
    subprocess.run(['bash','code/run.sh',*map(str,args)],cwd=TASK,check=True)

def plans(folder,out,nodes,group):
    args=argparse.Namespace(preflight=folder,output=out,nodes=nodes,group=group,steps=30,seed=1212,
                            cpus=48,memory_gb=384,smoke=False)
    prepare(args)
    return read(out/'plan.json')

def filtered(source,folder,selection):
    folder.mkdir(exist_ok=True,parents=True)
    rows=[r for r in read(source/'scenes-for-training.json') if r['sample_id'] in selection]
    save_json(folder/'scenes-for-training.json',rows)
    emit(folder/'camera-edits.jsonl',(r for r in lines(source/'camera-edits.jsonl') if r['sample_id'].split('--')[0] in selection))
    base=read(source/'anchor-split/anchor-plan.json')
    available={k:v for k,v in base['anchor_cameras'].items() if k in selection}
    anchors=sum(len(set(m.values())) for m in available.values())
    count=sum(1 for _ in lines(folder/'camera-edits.jsonl'))
    save_json(folder/'anchor-split/anchor-plan.json',dict(episodes=len(selection),anchor_cameras=available,
              anchor_camera_edits=anchors,dependent_camera_edits=count-anchors,queue_submitted=False))

def stage(source,out,nodes,workers,previous=None):
    rows=list(lines(source))
    assert len({r['token'] for r in rows})==len(rows)<=4200
    case_spacing(rows)
    original=read(BASE/'appearance-assignments.json')
    old={r['sample_id'] for r in rows if r['stage3_source']=='prior_edit'}
    fresh=[r for r in rows if r['sample_id'] not in old]
    out.mkdir(exist_ok=True,parents=True)
    save_json(out/'new.json',fresh)
    if not fresh:
        emit(out/'new-edits.jsonl',[])
        save_json(out/'new-edits.summary.json',dict(rejected=[],scenes=0,cameras=0))
    elif not (out/'new-edits.summary.json').exists():
        call('prepare_inputs',out/'new.json',out/'new-edits.jsonl','--workers',workers,'--direct-frames')
    summary=read(out/'new-edits.summary.json')
    if summary['rejected']:
        save_json(out/'excluded.json',[r['sample_id'] for r in summary['rejected']])
        raise ValueError('Review failed projections before allocation')
    cameras=defaultdict(list)
    for r in lines(BASE/'camera-edits.jsonl'):
        k=r['sample_id'].split('--')[0]
        if k in old:cameras[k].append(r)
    for r in lines(out/'new-edits.jsonl'):cameras[r['sample_id'].split('--')[0]].append(r)
    bank=assets()
    appearance={}
    ordered=[]
    for case in rows:
        key=case['sample_id']
        assigned={}
        actors={a['id']:a for a in case['actors']}
        if key in old:
            assigned=original[key]
        else:
            for actor in case['actors']:
                assigned[actor['id']]=choose(case,actor,bank,set(),set(assigned.values()))
            for row in cameras[key]:
                for obj in row['objects']:
                    actor=actors[obj['track_id']];choice=assigned[actor['id']]
                    asset=bank[choice]
                    if choice!=actor['ref']:
                        _,description=reference(actor)
                        obj.update(reference_path=asset['path'],reference_sha256=asset['sha256'],variant=choice,
                                   caption=description.replace(bank[actor['ref']]['caption'],asset['caption'],1))
                        if choice in CROPS:obj['reference_crop_xyxy']=CROPS[choice]
                    elif choice in PROPS:obj['variant']=choice
        observed=set()
        for row in cameras[key]:
            for obj in row['objects']:
                ident=obj['track_id'];observed.add(ident)
                if obj['reference_sha256']!=bank[assigned[ident]]['sha256']:raise ValueError('Reference changed')
        if observed!=set(actors):raise ValueError(f'Actor missing in {key}')
        case['proposed_render_views']=[r['sample_id'].split('--')[1] for r in cameras[key]]
        ordered.extend(cameras[key])
        appearance[key]=assigned
    full=out/'combined'
    save_json(full/'scenes-for-training.json',rows)
    save_json(full/'appearance-assignments.json',appearance)
    emit(full/'camera-edits.jsonl',ordered)
    call('audit_visibility',full/'scenes-for-training.json',out/'visibility.json')
    failures=read(out/'visibility.json')['failures']
    if failures:
        save_json(out/'excluded.json',[row['sample_id'] for row in failures])
        raise ValueError('Incomplete visibility')
    call('plan_anchor_views',full/'camera-edits.jsonl',full/'anchor-split')
    jobs=list(episodes(full))
    all_cameras=[cam for row in jobs for cam in row['cameras']]
    preflight(all_cameras)
    with ThreadPoolExecutor(4) as pool:checked=sum(pool.map(verify_assets,all_cameras))
    if previous is not None:
        receipt=read(previous/'inputs-ready.json')
        base=previous/'combined'
        initial=read(base/'scenes-for-training.json')
        if receipt['status']!='OFFLINE_INPUTS_PASS' or receipt['submitted'] or len(initial)!=receipt['episodes']:
            raise ValueError('Previous offline stage not verified')
        if digest(base/'scenes-for-training.json')!=read(previous/'collect.json')['source_sha256']:
            raise ValueError('Preflight snapshot changed')
        if set(appearance)&{r['sample_id'] for r in initial}:raise ValueError('Duplicate rerender')
        rows=initial+rows
        case_spacing(rows)
        if len(rows)>4200 or len(rows)!=len({r['token'] for r in rows}):raise ValueError('Expanded allocation invalid')
        appearance.update(read(base/'appearance-assignments.json'))
        checked+=receipt['masks']
        prior_rows=list(lines(base/'camera-edits.jsonl'))
        if len(prior_rows)!=receipt['cameras']:raise ValueError('Incomplete camera inventory')
        ordered=prior_rows+ordered
        cameras.update({r['sample_id']:[] for r in initial})
        old.update(r['sample_id'] for r in initial if r['stage3_source']=='prior_edit')
        save_json(full/'scenes-for-training.json',rows)
        save_json(full/'appearance-assignments.json',appearance)
        emit(full/'camera-edits.jsonl',ordered)
        for record in [read(out/'visibility.json'),read(previous/'visibility.json')]:
            if record['failures']:raise ValueError('Visibility failure in merge')
        save_json(out/'visibility-merged.json',dict(checked=len(rows),failures=[],
              parts=[str(previous/'visibility.json'),str(out/'visibility.json')]))
        call('plan_anchor_views',full/'camera-edits.jsonl',full/'anchor-split')
        jobs=list(episodes(full))
        if len(jobs)!=len(rows) or any(r['sample_id']!=j['sample_id'] for r,j in zip(rows,jobs)):
            raise ValueError('Merged anchor allocation differs')
        emit(out/'edits.jsonl',rows)
    counts=Counter(r['event']['kind'] for r in rows)
    pairs=list(zip(rows,jobs,strict=True))
    # The first real 16-card trial uses distinct episodes. Split it out of the main list.
    chosen={}
    for r,j in pairs:
        code=r['event']['kind']
        quality=(len(j['cameras'])==2,bool(r['selected'].get('maneuver')),r['stage3_source']=='new_edit',
                 abs(r['selected']['turn_deg'])>30,r['selected']['native_metrics']['pdm_score'])
        if code not in chosen or quality>chosen[code][0]:chosen[code]=(quality,r['sample_id'])
    priority=['I-3','C-2','V-2','I-1','I-2','V-3','V-10','C-7','V-8','C-8','C-4','R-3','R-4','V-6','C-5','R-2']
    smoke_ids={chosen[c][1] for c in priority if c in chosen}
    for c in chosen:
        if len(smoke_ids)>=16:break
        smoke_ids.add(chosen[c][1])
    rest=set(cameras)-smoke_ids
    assert len(smoke_ids)==16 and len(rest)+16==len(rows)
    chunks=[]
    for name,selection,qty in [('smoke',smoke_ids,1),('remaining',rest,nodes)]:
        filtered(full,out/(name+'-inputs'),selection)
        plan=plans(out/(name+'-inputs'),out/name,qty,'phase3-'+out.name+'-'+name)
        assert not plan['submitted'] and plan['episodes']==len(selection)
        chunks+=plan['nodes']
    # Merge only for collection; inputs and labels are rechecked by batch_edits collect.
    dispatched=[]
    for node in chunks:
        if sha(Path(node['manifest']))!=node['sha256']:raise ValueError('Changed shard')
        dispatched.extend(r['sample_id'] for r in lines(node['manifest']))
    if len(dispatched)!=len(rows) or set(dispatched)!=set(cameras):raise ValueError('Dispatch lost episodes')
    combined=dict(status='LOCAL_PREVIEW',submitted=False,smoke=False,seed=1212,steps=30,
        episodes=len(rows),cameras=len(ordered),nodes=chunks,preflight=str(full),source_sha256=sha(full/'scenes-for-training.json'))
    save_json(out/'collect.json',combined)
    save_json(out/'inputs-ready.json',dict(status='OFFLINE_INPUTS_PASS',submitted=False,episodes=len(rows),
              cameras=len(ordered),masks=checked,by_category=counts,retained=len(old),new=len(rows)-len(old),
              references=Counter(x for by_id in appearance.values() for x in by_id.values()),
              smoke=len(smoke_ids),remaining=len(rest),nodes=nodes,collection=str(out/'collect.json')))
    print('READY',len(rows),len(ordered),checked,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--workers',default=3,type=int);p.add_argument('--nodes',type=int,default=3)
    a=p.parse_args()
    stage(a.source,a.output.resolve(),a.nodes,a.workers)
