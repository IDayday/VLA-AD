"""User-revised two-shard deployment; retain the unused four-shard preview."""
import argparse,subprocess,shutil
from common import *
from batch_edits import episodes
from launch import make,DEPLOY,GROUP,PRIORITY
from budget import register

def prepare():
    inputs=ROOT/'conditioned'
    smoke=read(DEPLOY/'smoke/plan.json')
    rows=list(episodes(inputs/'remaining-inputs'))
    groups=[[],[]];loads=[0,0]
    caps=[2029,2029]
    for row in rows:
        i=min((i for i in range(2) if len(groups[i])<caps[i]),key=lambda i:(loads[i],len(groups[i]),i))
        groups[i].append(row);loads[i]+=len(row['cameras'])
    if [len(g) for g in groups]!=caps:raise ValueError('Wrong count')
    plan=make(groups,DEPLOY/'batch2',inputs/'remaining-inputs','batch2')
    for name in ['schedule','collect']:
        prior=DEPLOY/(name+'.json')
        archive=DEPLOY/(name+'-four-unused.json')
        if prior.exists() and not archive.exists():shutil.copyfile(prior,archive)
    allnodes=smoke['nodes']+plan['nodes']
    ids=[r['sample_id'] for node in allnodes for r in lines(node['manifest'])]
    if len(ids)!=4074 or len(set(ids))!=4074 or sum(n['cameras'] for n in allnodes)!=5869:raise ValueError('Missing or duplicate decisions')
    save_json(DEPLOY/'collect.json',dict(plan,episodes=4074,cameras=5869,nodes=allnodes,
        preflight=str(inputs/'combined'),source_sha256=digest(inputs/'combined/scenes-for-training.json')))
    save_json(DEPLOY/'schedule.json',dict(group=GROUP,priority=PRIORITY,smoke=16,formal=caps,formal_cameras=loads,
        authorized_nodes=['dlcw7ybd7pcjmbu1','dlcvy04jvbvkwf4k'],formal_plan=str(DEPLOY/'batch2/plan.json'),submitted=False))
    print('TWO_SHARDS',caps,loads)

def submit():
    if read(REC/'dlc-smoke-quality.json')['status']!='PASS':raise ValueError('Trial acceptance pending')
    plan_path=Path(read(DEPLOY/'schedule.json')['formal_plan'])
    plan=read(plan_path)
    items=[r for node in plan['nodes'] for r in lines(node['manifest'])]
    register('public-'+plan_path.parent.name,'regular',items,'真实16卡验收通过，以两个约两千条分片正式生成，含必要的冒烟重做')
    results=[]
    for node in plan['nodes']:
        out=plan_path.parent/(node['id']+'.submit.json')
        if out.exists():results.append(read(out));continue
        if (Path('/mnt/workspace/compute-pool/pools/main/tasks')/(node['id']+'.json')).exists():
            raise ValueError('Inspect existing task '+node['id'])
        r=subprocess.run(node['pool_argv'],cwd=TASK,text=True,capture_output=True)
        if r.returncode:raise RuntimeError(r.stdout[-300:]+r.stderr[-600:])
        receipt=dict(id=node['id'],returncode=0,stdout=r.stdout,manifest=node['sha256'],submitted=True)
        save_json(out,receipt);results.append(receipt)
        print('SUBMITTED',node['id'],node['episodes'],node['cameras'],flush=True)
    save_json(plan_path.parent/'submitted.json',dict(group=GROUP,submitted=True,ids=[r['id'] for r in results]))
    schedule=read(DEPLOY/'schedule.json')
    save_json(DEPLOY/'schedule.json',dict(schedule,submitted=True,ids=[r['id'] for r in results]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit']);args=p.parse_args()
    prepare() if args.action=='prepare' else submit()

