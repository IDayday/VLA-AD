"""Prepare and submit four public-pool shards, keeping the 16-card trial disjoint."""
import argparse,subprocess
from collections import defaultdict
from common import *
from batch_edits import episodes,freeze
from render_node import balance
from budget import register

DEPLOY=ROOT/'dlc-run'
GROUP='wm2-phase3-video-20261212'
POOL='/mnt/workspace/compute-pool/bin/pool'
PRIORITY=-100
CODES=['run.sh','render_node.py','render_shard.py','render_episode.py','anchor_reference.py',
       'event_motion.py','prepare_inputs.py','phase3/render_job.py','phase3/launch.py']
def make(episode_groups,folder,preflight,name):
    folder.mkdir(exist_ok=True,parents=True)
    nodes=[]
    for i,group in enumerate(episode_groups):
        manifest=folder/f'node-{i:03d}.jsonl'
        freeze(manifest,group)
        run=folder/f'node-{i:03d}'
        signature=digest(manifest)
        worker=['bash','code/run.sh','phase3/render_job',str(manifest),str(run),'--episodes','--expected-sha256',signature,'--seed','1212','--steps','30']
        ident=f'wm2-p3-{name}-{i:02d}-{signature[:10]}'
        codes=[TASK/'code'/f for f in CODES if not f.startswith('..')]
        codes+=[TASK.parent/'1211-batch1-edge_six_view_synthesis/code'/f for f in ['run_vace.py','camera.py','geometry.py']]
        argv=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus','16','--cpus','80','--mem-gb','1024',
              '--priority',str(PRIORITY),'--label','mode=production','--stall-seconds','2400','--timeout-seconds','172800',
              '--cwd',str(TASK),'--require-path',str(manifest),'--require-path','/mnt/data/nuplan-full/unzip',
              '--require-path','/mnt/data_and_weight/WM_Group/taoweirun_workspace/Weight/Wan2.1-VACE-14B']
        for file in codes:argv+=['--code',str(file.resolve(strict=True))]
        loads=[sum(len(r['cameras']) for r in rank) for rank in balance(group,16)]
        nodes.append(dict(id=ident,manifest=str(manifest),sha256=signature,run=str(run),
           episodes=len(group),cameras=sum(loads),rank_loads=loads,worker_argv=worker,pool_argv=argv+['--',*worker]))
    plan=dict(status='PREPARED',submitted=False,seed=1212,steps=30,episodes=sum(n['episodes'] for n in nodes),
       cameras=sum(n['cameras'] for n in nodes),nodes=nodes,preflight=str(preflight),
       source_sha256=digest(preflight/'scenes-for-training.json'),group=GROUP)
    path=folder/'plan.json'
    if path.exists() and read(path)!=plan:raise ValueError('Frozen launch differs')
    save_json(path,plan)
    return plan

def prepare():
    inputs=ROOT/'conditioned'
    approved=read(REC/'prelaunch.json')
    for path,sig in approved['reviewed_files'].items():
        if digest(TASK/path)!=sig:raise ValueError('Changed preflight '+path)
    smoke=list(episodes(inputs/'smoke-inputs'))
    rows=list(episodes(inputs/'remaining-inputs'))
    all_ids=[r['sample_id'] for r in smoke+rows]
    if len(all_ids)!=4074 or len(set(all_ids))!=4074 or len(smoke)!=16:raise ValueError('Wrong coverage')
    first=make([smoke],DEPLOY/'smoke',inputs/'smoke-inputs','smoke')
    caps=[(len(rows)+3-i)//4 for i in range(4)]
    groups=[[] for _ in range(4)];loads=[0]*4
    for e in rows:
        i=min((i for i in range(4) if len(groups[i])<caps[i]),key=lambda i:(loads[i],len(groups[i]),i))
        groups[i].append(e);loads[i]+=len(e['cameras'])
    rest=make(groups,DEPLOY/'batch',inputs/'remaining-inputs','batch')
    allnodes=first['nodes']+rest['nodes']
    save_json(DEPLOY/'collect.json',dict(rest,episodes=4074,cameras=5869,nodes=allnodes,
        preflight=str(inputs/'combined'),source_sha256=digest(inputs/'combined/scenes-for-training.json')))
    save_json(DEPLOY/'schedule.json',dict(group=GROUP,priority=PRIORITY,authorized_nodes=['dlcw7ybd7pcjmbu1','dlcvy04jvbvkwf4k'],
        smoke=16,formal=[n['episodes'] for n in rest['nodes']],formal_cameras=loads,submitted=False))
    print('PREPARED',len(smoke),[len(g) for g in groups],loads)

def submit(name):
    plan=read(DEPLOY/name/'plan.json')
    if name=='batch' and read(REC/'dlc-smoke-quality.json')['status']!='PASS':
        raise ValueError('Trial visual and technical acceptance pending')
    items=[r for node in plan['nodes'] for r in lines(node['manifest'])]
    register('public-'+name,'regular',items,'真实16卡验证和正式视频生成，保留主视角与依赖相机约束' if name=='smoke' else '首轮真实16卡验收通过，四个约千条分片正式生成')
    state_dir=Path('/mnt/workspace/compute-pool/pools/main')
    results=[]
    for node in plan['nodes']:
        done=DEPLOY/name/(node['id']+'.submit.json')
        if done.exists():
            results.append(read(done));continue
        task=state_dir/'tasks'/(node['id']+'.json')
        if task.exists():raise ValueError('Task exists without local receipt. Inspect before repeating '+node['id'])
        job=subprocess.run(node['pool_argv'],cwd=TASK,text=True,capture_output=True)
        if job.returncode:raise RuntimeError(job.stdout[-300:]+job.stderr[-600:])
        receipt=dict(id=node['id'],returncode=0,stdout=job.stdout,manifest=node['sha256'],submitted=True)
        save_json(done,receipt);results.append(receipt)
        print('SUBMITTED',node['id'],node['episodes'],node['cameras'],flush=True)
    save_json(DEPLOY/name/'submitted.json',dict(group=GROUP,submitted=True,ids=[r['id'] for r in results]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke','batch'])
    a=p.parse_args()
    prepare() if a.action=='prepare' else submit(a.action)

