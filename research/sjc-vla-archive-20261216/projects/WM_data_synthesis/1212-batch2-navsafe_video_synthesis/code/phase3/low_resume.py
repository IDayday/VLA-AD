"""Resume only missing cameras in two ordinary, low-priority public-pool shards."""
import argparse,subprocess,datetime
from collections import defaultdict
from common import *
from render_episode import verify_camera
from batch_edits import freeze
from editpack import filtered
from budget import register
import launch
DEPLOY=ROOT/'dlc-run'
def destination():return Path((DEPLOY/'latest-low-path.txt').read_text().strip())

def prepare():
    dest=destination();initial=read(DEPLOY/'schedule.json')
    if initial.get('active') or initial['status']!='USER_HOLD':raise ValueError('An execution may already be active')
    if (dest/'plan.json').exists():raise ValueError('Plan is already prepared')
    hold=Path(initial['hold_checkpoint']).parent;checkpoint=read(hold/'checkpoint.json')
    rows=list(lines(hold/'pending.jsonl'));priority=read(dest/'intent.json')['priority']
    if len(rows)!=checkpoint['remaining'] or len({e['sample_id'] for e in rows})!=len(rows):raise ValueError('Wrong pending cohort')
    group='wm2-p3-'+dest.name
    save_json(dest/'previous-schedule.json',initial)
    save_json(dest/'checkpoint.json',dict(checkpoint,status='BASELINE_VERIFIED',source_checkpoint=str(hold/'checkpoint.json')))
    partial=defaultdict(list);reused=0
    for e in rows:
        if not e.get('resume_run'):continue
        base=Path(e['resume_run'])
        if read(base/'pause/state.json')['status']!='PAUSED_GROUP_EMPTY':raise ValueError('Source is still running')
        partial[str(base)].append(e['sample_id'])
        for c in e['cameras']:
            record=base/'rendered'/(c['sample_id']+'.json')
            if not record.exists():continue
            proof=read(record);work=base/'episodes'/e['sample_id']
            manifest=next((p for p in work.glob('*.jsonl') if digest(p)==proof['manifest_sha256']),None)
            if manifest is None:raise ValueError('Missing saved-camera input')
            verify_camera(base/'rendered',c['sample_id'],digest(manifest),1212,30);reused+=1
    if reused!=checkpoint['partial_cameras']:raise ValueError('Lost cached partial camera')
    for folder,ids in partial.items():
        path=Path(folder)/'pause/continuation.json'
        if path.exists():
            old=read(path)['sample_ids']
            if any(old.count(k)!=1 for k in ids):raise ValueError('Partial case is not reserved')
        else:save_json(path,dict(sample_ids=ids,next_group=group,checkpoint=str(hold/'checkpoint.json')))
    source=DEPLOY/'revised-inputs';filtered(source,dest/'inputs',{e['sample_id'] for e in rows})
    caps=[(len(rows)+1)//2,len(rows)//2];groups=[[],[]];loads=[0,0]
    for ep in rows:
        missing=len(ep['cameras'])
        if ep.get('resume_run'):
            base=Path(ep['resume_run'])/'rendered';missing-=sum((base/(c['sample_id']+'.json')).is_file() for c in ep['cameras'])
        i=min((j for j in range(2) if len(groups[j])<caps[j]),key=lambda j:(loads[j],len(groups[j]),j))
        groups[i].append(ep);loads[i]+=missing
    if sum(loads)!=checkpoint['missing_cameras']:raise ValueError('Missing camera coverage changed')
    launch.GROUP=group;launch.PRIORITY=priority
    plan=launch.make(groups,dest/'batch',dest/'inputs',dest.name)
    for node in plan['nodes']:
        node['worker_argv'][2]='phase3/resume_node'
        argv=node['pool_argv'];argv=argv[:argv.index('--')]
        for file in ['resume_node.py','resume_rank.py','resume_rank.sh','common.py']:
            argv+=['--code',str(TASK/'code/phase3'/file)]
        argv+=['--require-path','/usr/local/PPU_SDK/envsetup.sh','--',*node['worker_argv']]
        node['pool_argv']=argv
    plan.update(priority=priority,missing_cameras=loads,partial_reused=reused,previous_hold=str(hold),
        time_window_seconds=None,release_nodes_after=False)
    save_json(dest/'plan.json',plan)
    # Preserve every complete old case and append only the two unfinished shards.
    baseline=read(Path(initial['held_completed_plan']))
    full=dict(baseline,nodes=baseline['nodes']+plan['nodes'],episodes=4074,cameras=5869,status='PREPARED')
    all_ids=[e['sample_id'] for n in full['nodes'] for e in lines(n['manifest'])]
    if len(all_ids)!=4074 or len(set(all_ids))!=4074 or sum(n['cameras'] for n in full['nodes'])!=5869:
        raise ValueError('Complete cases and pending cases do not partition the dataset')
    save_json(dest/'collect.json',full)
    # Each CPU cohort can start when its corresponding GPU shard finishes.
    old_rows=[e for n in baseline['nodes'] for e in lines(n['manifest'])]
    qa=[]
    for index in range(2):
        keep={e['sample_id'] for e in old_rows[index::2]};nodes=[]
        for j,node in enumerate(baseline['nodes']):
            selected=[e for e in lines(node['manifest']) if e['sample_id'] in keep]
            if not selected:continue
            file=dest/f'qa-{index:02d}-source-{j:02d}.jsonl';freeze(file,selected)
            nodes.append(dict(node,manifest=str(file),sha256=digest(file),episodes=len(selected),cameras=sum(len(e['cameras']) for e in selected)))
        nodes.append(plan['nodes'][index]);file=dest/f'qa-plan-{index:02d}.json'
        save_json(file,dict(full,nodes=nodes,episodes=sum(n['episodes'] for n in nodes),cameras=sum(n['cameras'] for n in nodes)))
        qa.append(str(file))
    save_json(dest/'quality-plans.json',qa)
    repeats=list(lines(hold/'aborted-inflight.jsonl'))
    if repeats:register(group+'-inflight-retry','reserve',repeats,'用户授权低优先级续跑，重算上轮4.5小时截止时未提交的48路镜头；保留全部已完成视角')
    schedule=dict(initial,group=group,status='LOW_PRIORITY_PREPARED',active=True,resume_authorized=True,
        formal_plan=str(dest/'plan.json'),formal=caps,formal_cameras=[n['cameras'] for n in plan['nodes']],
        missing_cameras=loads,priority=priority,authorized_nodes=[],node_assignment='public_pool_dynamic',
        ids=[n['id'] for n in plan['nodes']],submitted=False,collection=str(dest/'collect.json'),
        previous_checkpoint=str(dest/'checkpoint.json'),previous_hold_checkpoint=str(hold/'checkpoint.json'),
        queue_state='PREPARED',release_nodes_after=False)
    schedule.pop('seconds_per_node',None);schedule.pop('window_plan',None)
    save_json(DEPLOY/'schedule.json',schedule);save_json(dest/'schedule.json',schedule)
    print('PREPARED',caps,'missing_cameras',loads,'priority',priority,'cached',reused,flush=True)

def submit():
    dest=destination();plan=read(dest/'plan.json');pool=Path('/mnt/workspace/compute-pool/pools/main')
    ids=[]
    for n in plan['nodes']:
        receipt=dest/'submissions'/(n['id']+'.json')
        if not receipt.exists():
            if (pool/'tasks'/(n['id']+'.json')).exists():raise ValueError('Inspect ambiguous submission '+n['id'])
            p=subprocess.run(n['pool_argv'],cwd=TASK,text=True,capture_output=True)
            if p.returncode:raise RuntimeError(p.stdout[-500:]+p.stderr[-1000:])
            save_json(receipt,dict(id=n['id'],submitted=True,priority=plan['priority'],time=datetime.datetime.now(datetime.timezone.utc).isoformat(),stdout=p.stdout))
        ids.append(n['id']);print('GPU_SUBMITTED',n['id'],n['episodes'],n['cameras'],flush=True)
    save_json(dest/'submitted.json',dict(group=plan['group'],ids=ids,submitted=True))
    schedule=read(DEPLOY/'schedule.json');schedule.update(status='LOW_PRIORITY_QUEUED',submitted=True,queue_state='SUBMITTED')
    save_json(DEPLOY/'schedule.json',schedule);save_json(dest/'schedule.json',schedule)
    qa_ids=[]
    for i,n in enumerate(plan['nodes']):
        ident=n['id']+'-cpu-qa';receipt=dest/'submissions'/(ident+'.json')
        if not receipt.exists():
            if (pool/'tasks'/(ident+'.json')).exists():raise ValueError('Inspect ambiguous CPU submission')
            argv=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',plan['group'],'--gpus','0',
                '--cpus','16','--mem-gb','128','--priority',str(plan['priority']),'--after',n['id'],
                '--cwd',str(TASK),'--label','mode=production','--require-path','/usr/local/PPU_SDK/envsetup.sh',
                '--stall-seconds','7200','--timeout-seconds','86400']
            for file in ['run.sh','batch_edits.py','build_training.py','verify_index.py','phase3/common.py','phase3/shard_qa_resume.py','phase3/semantic_check.py']:
                argv+=['--code',str(TASK/'code'/file)]
            argv+=['--','bash','code/run.sh','phase3/shard_qa_resume',str(i),'--workers','8']
            p=subprocess.run(argv,cwd=TASK,text=True,capture_output=True)
            if p.returncode:raise RuntimeError(p.stdout[-500:]+p.stderr[-1000:])
            save_json(receipt,dict(id=ident,submitted=True,stdout=p.stdout))
        qa_ids.append(ident)
    save_json(dest/'quality-tasks.json',dict(ids=qa_ids,after=ids,cohort_sizes=[read(p)['episodes'] for p in read(dest/'quality-plans.json')]))
    print('QUEUED_TWO_16_GPU_SHARDS',plan['priority'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit']);a=p.parse_args()
    prepare() if a.action=='prepare' else submit()
