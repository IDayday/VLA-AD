"""Prepare three pinned public tasks without altering any preserved render input."""
import argparse,subprocess,datetime
from collections import defaultdict
from common import *
from editpack import filtered
from budget import register
import launch
DEST=ROOT/'dlc-run/window-20261214'
JOBS=['dlc1lm9slngzahc4','dlc1tdyfbfyzmun6','dlch51tsb9i3j45f']
GROUP='wm2-phase3-window-20261214'
def prepare():
    DEST.mkdir(parents=True,exist_ok=True)
    deploy=ROOT/'dlc-run';initial=read(deploy/'schedule.json');hold=Path(initial['hold_checkpoint']).parent
    if (DEST/'plan.json').exists():raise ValueError('Window already prepared')
    save_json(DEST/'previous-schedule.json',initial)
    pending=list(lines(hold/'pending.jsonl'))
    if len(pending)!=2518 or len({r['sample_id'] for r in pending})!=2518:raise ValueError('Changed pending cohort')
    partial=defaultdict(list)
    for e in pending:
        if e.get('resume_run'):partial[e['resume_run']].append(e['sample_id'])
    for folder,ids in partial.items():
        root=Path(folder)
        if read(root/'pause/state.json')['status']!='PAUSED_GROUP_EMPTY':raise ValueError('Source task still active')
        permit=root/'pause/continuation.json'
        if permit.exists():
            allowed=read(permit)['sample_ids']
            if any(allowed.count(k)!=1 for k in ids):raise ValueError('Partial case not reserved')
        else:save_json(permit,dict(sample_ids=ids,next_group=GROUP,checkpoint=str(hold/'checkpoint.json')))
    filtered(ROOT/'dlc-run/revised-inputs',DEST/'inputs',{e['sample_id'] for e in pending})
    caps=[(len(pending)+2-i)//3 for i in range(3)];groups=[[],[],[]];loads=[0,0,0]
    for e in pending:
        i=min((j for j in range(3) if len(groups[j])<caps[j]),key=lambda j:(loads[j],len(groups[j]),j))
        saved=0
        if e.get('resume_run'):
            old=Path(e['resume_run'])/'rendered';saved=sum((old/(c['sample_id']+'.json')).is_file() for c in e['cameras'])
        groups[i].append(e);loads[i]+=len(e['cameras'])-saved
    launch.GROUP=GROUP;launch.PRIORITY=101
    plan=launch.make(groups,DEST/'batch',DEST/'inputs','window-20261214')
    for node,job in zip(plan['nodes'],JOBS):
        worker=node['worker_argv'];worker[2]='phase3/window_node';worker+=['--target-job',job,'--seconds','16200']
        argv=node['pool_argv'];argv=argv[:argv.index('--')]
        for file in ['window_node.py','resume_node.py','resume_rank.py','resume_rank.sh','common.py']:
            argv+=['--code',str(TASK/'code/phase3'/file)]
        marker='/dev/shm/wm2-p3-window-20261214-'+job
        argv+=['--exclusive','--require-path',marker,'--require-path','/usr/local/PPU_SDK/envsetup.sh']
        node.update(target_job=job,marker=marker,release_after=job!='dlch51tsb9i3j45f',pool_argv=argv+['--',*worker])
    plan.update(seconds=16200,previous_hold=str(hold),release_when_idle='dlcm5crnvab9d4pd',missing_cameras=loads,
        completed_plan=str(hold/'completed-plan.json'),previous_collection=str(hold/'full-plan.json'))
    save_json(DEST/'plan.json',plan)
    repeats=list(lines(hold/'aborted-inflight.jsonl'))
    if repeats:register('window-20261214-inflight-retry','reserve',repeats,'用户授权限时续跑，重新计算上次主动释放节点时未落盘的16路镜头')
    schedule=dict(initial,group=GROUP,status='WINDOW_AUTHORIZED',active=True,resume_authorized=True,
        formal_plan=str(DEST/'plan.json'),formal=caps,formal_cameras=[n['cameras'] for n in plan['nodes']],
        authorized_nodes=JOBS,missing_cameras=loads,ids=[n['id'] for n in plan['nodes']],submitted=False,
        window_plan=str(DEST/'plan.json'),seconds_per_node=16200)
    save_json(deploy/'schedule.json',schedule);save_json(DEST/'schedule.json',schedule)
    print('WINDOW_PREPARED',caps,loads,JOBS,flush=True)
def submit():
    plan=read(DEST/'plan.json');pool=Path('/mnt/workspace/compute-pool/pools/main');receipts=[]
    for n in plan['nodes']:
        file=DEST/'submissions'/(n['id']+'.json')
        if file.exists():receipts.append(read(file));continue
        if (pool/'tasks'/(n['id']+'.json')).exists():raise ValueError('Inspect ambiguous submission '+n['id'])
        r=subprocess.run(n['pool_argv'],cwd=TASK,text=True,capture_output=True)
        if r.returncode:raise RuntimeError(r.stdout[-500:]+r.stderr[-1000:])
        receipt=dict(id=n['id'],target_job=n['target_job'],time=datetime.datetime.now(datetime.timezone.utc).isoformat(),submitted=True,stdout=r.stdout)
        save_json(file,receipt);receipts.append(receipt);print('SUBMITTED',n['id'],n['target_job'],flush=True)
    save_json(DEST/'submitted.json',dict(group=GROUP,receipts=receipts))
    schedule=read(ROOT/'dlc-run/schedule.json');schedule['submitted']=True
    save_json(ROOT/'dlc-run/schedule.json',schedule);save_json(DEST/'schedule.json',schedule)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit']);a=p.parse_args()
    prepare() if a.action=='prepare' else submit()
