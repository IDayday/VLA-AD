"""Keep the frozen coarse G2 features and record child pools from the same hidden state."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch


TASK=Path(__file__).resolve().parents[2]
ROOT=TASK/'runtime/edge-front-spatial'
PLAN=TASK/'research/edge-front-spatial-pilot.md'
EXPERT=TASK/'runtime/edge-expert-distill'
SPLIT=TASK/'runtime/edge-target-explore/post-interpolation-enriched/A/census.json'
POLICY=TASK/'runtime/edge-evening/policies/anchor-bc-mean-joint-a33/policy.json'
ARCHIVE=TASK/'runtime/edge-full-controls/source-v1'
RAW=TASK/'runtime/corpus-raw/TRAIN'
CAMERAS={0:'CAM_L0',1:'CAM_F0',2:'CAM_R0'}
CAM_POS=(2,7,10)
PARENTS=18
CHILDREN=4
WIDTH=2048
SEED=271947
N_FIT,N_HELD=2048,512
HEAD_SEEDS=(271949,271950,271951)
TASK_FILE=Path(__file__)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open('rb') as d:
        return file_digest(d,'sha256').hexdigest()


def bind(p):
    return {'path':str(p.relative_to(TASK)),'sha256':digest(p)}


def stable(path,obj):
    binary=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if path.is_file():
        if path.read_bytes()!=binary:
            raise ValueError(f'Signed artifact changed: {path}')
        return
    atomic(path,lambda out:out.write(binary))


def atomic(path,writer):
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile('wb',dir=path.parent,prefix='.'+path.name+'.',delete=False) as output:
        tmp=Path(output.name)
        writer(output)
    tmp.replace(path)


def order(salt,value):
    return sha256(f'{SEED}/{salt}/{value}'.encode()).digest()


def balanced(rows,n,role):
    groups=defaultdict(list)
    for x in rows:
        groups[x['recording']].append(x)
    buckets=[sorted(groups[key],key=lambda x:order(role,x['token'])) for key in sorted(groups,key=lambda k:order('recording',k))]
    sampled=[b[i] for i in range(max(map(len,buckets))) for b in buckets if i<len(b)]
    if len(sampled)<n:
        raise ValueError(f'Only {len(sampled)} raw audited observations for {role}')
    return sampled[:n]


def copies(path):
    return np.load(path,allow_pickle=False,mmap_mode='r')


def prepare():
    frozen=ROOT/'roster.json'
    if frozen.is_file():
        return read(frozen)
    source=EXPERT/'source-roster.json'
    receipt=EXPERT/'roster-verified.json'
    if read(receipt)['roster']!=digest(source) or read(receipt)['teacher_seed']!=20261122:
        raise ValueError('Existing causal teacher source identity changed')
    native=EXPERT/'capture/commands.npz'
    raw_features=EXPERT/'features/complete.json'
    features=read(raw_features)
    teacher=read(EXPERT/'capture/complete.json')
    if teacher['commands']!=digest(native) or teacher['arms'][0]!='G2-native-four-seconds':
        raise ValueError('The study needs original native G2 source commands at .5..4 s')
    for k in ('z','query'):
        if digest(EXPERT/f'features/{k}.npy')!=features['files'][k]:
            raise ValueError('Existing expert features changed')
    state=EXPERT/'features/state.npz'
    if features['state_sha']!=digest(state):
        raise ValueError('Original observed history signature changed')
    files=ARCHIVE/'complete.json'
    a=read(files)
    for k in ('fit-rows.npy','sft-g2-rows.npy'):
        if digest(ARCHIVE/k)!=a['files_sha256'][k]:
            raise ValueError('Original A rows or physical features changed')
    raw_tok=copies(RAW/'token.npy').astype(str)
    raw_sid=copies(RAW/'session.npy').astype(str)
    raw_id=copies(RAW/'index.npy')
    assigned=copies(ARCHIVE/'fit-rows.npy')
    positions={role:set(logs) for role,logs in read(SPLIT)['recording_roles'].items()}
    if positions['fit']&positions['held']:
        raise ValueError('The inherited recording roles must stay disjoint')
    planfile=TASK/'runtime/edge_backbone/sft-g2-formal-priority-plans/TRAIN/plan.json'
    plan=read(planfile)
    if (a['plans']['sft-g2']['sha256']!=digest(planfile) or read(receipt)['upstream_input_plan']!=digest(planfile)
            or plan['checkpoint']['train_steps']!=5268):
        raise ValueError('The original G2 feature plan differs from the native teacher')
    official_navsafe=TASK/'runtime/edge-external/navsafe/freeze.json'
    protected=set(copies(RAW.parent/'TEST/session.npy').astype(str))|{r['source_recording'] for r in read(official_navsafe)['rows']}
    buckets=defaultdict(list)
    with np.load(state,allow_pickle=False) as history,np.load(native,allow_pickle=False) as target:
        keys=target['tokens'].astype(str)
        by_token={k:j for j,k in enumerate(keys)}
        if len(by_token)!=5120 or len(set(keys))!=len(keys) or not np.array_equal(keys,history['tokens'].astype(str)):
            raise ValueError('Original G2 feature and teacher token coverage differs')
        for row in read(source):
            t=row['token']
            p=int(assigned[row['a_index']])
            j=by_token[t]
            log=raw_sid[p]
            if (t!=raw_tok[p] or raw_id[p]!=row['index'] or log in protected
                    or target['a_indices'][j]!=row['a_index'] or history['a_indices'][j]!=row['a_index']):
                raise ValueError(f'Unexpected physical source row for {t}')
            role=next(k for k in positions if log in positions[k])
            buckets[role].append({**row,'recording':log,'role':role,'source_position':p,'teacher_row':j})
    members=balanced(buckets['fit'],N_FIT,'fit')+balanced(buckets['held'],N_HELD,'held')
    selected=sorted(members,key=lambda r:(r['role'],r['raw_path'],r['frame_index']))
    if len({r['token'] for r in selected})!=N_FIT+N_HELD:
        raise ValueError('Duplicate authentic target token')
    report={'utc':datetime.now(timezone.utc).isoformat(),'design':bind(PLAN),'implementation':bind(TASK_FILE),
            'known_expert':bind(native),'expert_features':bind(raw_features),'expert_state':bind(state),
            'candidate_B':bind(POLICY),'role_proof':bind(SPLIT),'base_plan':bind(planfile),
            'source_roster':bind(source),'teacher_seed':20261122,'head_seeds':list(HEAD_SEEDS),
            'ordered_views':CAMERAS,'zero_target_recording_overlap':True,
            'scope':'Only the original 5120 source teacher captures, with source-recording holdout for these new heads',
            'roles':{k:{'rows':sum(r['role']==k for r in selected),'recordings':len(set(r['recording'] for r in selected if r['role']==k))}
                     for k in ('fit','held')},'rows':selected}
    stable(frozen,report)
    return read(frozen)


class SpatialCapture:
    def __init__(self,agent):
        self.agent=agent

    def capture(self,row):
        agent=self.agent
        prepared=agent.prepare(row)
        packed,cameras,offsets=prepared
        if tuple(np.flatnonzero(np.isin(cameras,list(CAMERAS))&(offsets==0)))!=CAM_POS:
            raise ValueError('Pick only the three physical front cameras at exact current timestamp')
        tokens=packed['tokenized_data']
        image_id=agent.model.config.vlm_config.image_token_id
        positions=(tokens['input_ids'][0]==image_id).nonzero().flatten()
        spatial=tokens['image_grid_thw'].cpu().numpy()[:,1:]//agent.merge
        counts=spatial.prod(axis=1)
        blocks=torch.tensor_split(positions,np.cumsum(counts)[:-1].tolist())
        states=[]
        def remember(module,args,output):
            states.append(output.last_hidden_state[0])
        hook=agent.vlm.register_forward_hook(remember)
        try:
            basic=agent.forward(prepared)
        finally:
            hook.remove()
        if len(states)!=1:
            raise ValueError('Require exactly one authentic frozen VLM hidden sequence')
        pools,coarse,counts_out,layout=[],[],[],[]
        with torch.inference_mode():
            for j,image_index in enumerate(CAM_POS):
                h,w=map(int,spatial[image_index])
                hidden=states[0][blocks[image_index]].reshape(h,w,WIDTH).float()
                y_rect=np.array_split(np.arange(h),2)
                x_rect=np.array_split(np.arange(w),3)
                for row in y_rect:
                    for col in x_rect:
                        part=hidden[row[0]:row[-1]+1,col[0]:col[-1]+1]
                        parent=part.mean(dim=(0,1))
                        if len(row)<2 or len(col)<2:
                            raise ValueError('Empty child pooling cells would make the number of locations differ')
                        children=[]
                        sub_counts=[]
                        for sr in np.array_split(row,2):
                            for sc in np.array_split(col,2):
                                sub=hidden[sr[0]:sr[-1]+1,sc[0]:sc[-1]+1]
                                n=len(sr)*len(sc)
                                cell=sub.mean((0,1))
                                children.append(cell)
                                sub_counts.append(n)
                                layout.append([j,int(sr[0]),int(sr[-1]+1),int(sc[0]),int(sc[-1]+1),h,w])
                        cells=torch.stack(children)
                        weight=cells.new_tensor(sub_counts)
                        parity=(weight[:,None]*cells).sum(0)/weight.sum()
                        torch.testing.assert_close(parity,parent,atol=1e-4,rtol=1e-5)
                        pools.extend(children)
                        counts_out.extend(sub_counts)
                        coarse.append(parent)
        def bits(value):
            return torch.stack(value).to(torch.bfloat16).view(torch.uint16).cpu().numpy()
        check=basic['z'].reshape(22,6,WIDTH)[list(CAM_POS)].reshape(PARENTS,WIDTH)
        original=bits(coarse)
        if not np.array_equal(check,original):
            raise ValueError('Split parent cell cannot reproduce existing spatial pooling bitwise')
        if len(pools)!=72 or sum(counts_out)!=int(counts[list(CAM_POS)].sum()):
            raise ValueError('Invalid child output or signed image token counts')
        return basic,bits(pools),np.asarray(layout,dtype=np.uint8),np.asarray(counts_out,dtype=np.uint8),original


def worker(rank,world,smoke):
    from pickle import load
    sys.path.insert(0,str(TASK/'src/edge_backbone'))
    from sft import SFTFeatures
    from sft_contract import sft_identity

    torch.set_num_threads(1)
    if torch.cuda.device_count()!=1:
        raise ValueError('Bind one physical PPU for each causal VLM worker')
    if not smoke and (world!=16 or not os.environ.get('COMPUTE_POOL_TASK')
                      or socket.gethostname()!='dlc1y655hnd6ohva-master-0'):
        raise ValueError('Formal input capture must use the assigned 16-PPU DLC')
    doc=prepare()
    if doc['implementation']!=bind(TASK_FILE):
        raise ValueError('Signed feature variant changed')
    full=doc['rows']
    ids=[0,1,1024,2048] if smoke else range(rank,len(full),world)
    home=ROOT/('engineering' if smoke else 'formal')
    p=home/f'rank-{rank:02d}.npz'
    confirm=p.with_suffix('.json')
    if confirm.exists():
        a=read(confirm)
        if a['capture']!=bind(p) or a['registration']!=bind(ROOT/'roster.json'):
            raise ValueError('A completed worker cannot be replaced by a different frozen computation')
        return
    capture=SpatialCapture(SFTFeatures())
    original_z=copies(EXPERT/'features/z.npy')
    original_q=copies(EXPERT/'features/query.npy')
    results=defaultdict(list)
    at=monotonic()
    for i in ids:
        row=full[i]
        feat,fine,pos,count,coarse=capture.capture(row)
        r=row['teacher_row']
        if not np.array_equal(feat['z'],original_z[r]) or not np.array_equal(feat['query'],original_q[r]):
            raise ValueError('Fresh original 132 regions or frozen query differ on '+row['token'])
        for k,v in [('row',i),('token',row['token']),('fine',fine),('parent',coarse),('layout',pos),('count',count),
                    ('camera',feat['camera']),('offsets',feat['capture_offset_us']),('query',feat['query'])]:
            results[k].append(v)
        if (len(results['row'])%16)==0:
            print(rank,len(results['row']),'wall_s',round(monotonic()-at,1),flush=True)
    atomic(p,lambda sink:np.savez(sink,**{k:np.asarray(v) for k,v in results.items()}))
    stable(confirm,{'capture':bind(p),'registration':bind(ROOT/'roster.json'),'rank':rank,'rows':len(results['row']),
                    'checkpoint':sft_identity()['checkpoint'],'gpu_uuid':str(torch.cuda.get_device_properties(0).uuid),
                    'original_132_and_query_bitwise':len(results['row']),'seconds':monotonic()-at,
                    'feature_engineering_only':smoke})


def launch(smoke):
    prepare()
    ids=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    world=1 if smoke else 16
    if len(set(ids))!=world or '' in ids:
        raise ValueError('Require the exact physical CUDA_VISIBLE_DEVICES assignment')
    home=ROOT/('engineering' if smoke else 'formal')
    home.mkdir(exist_ok=True,parents=True)
    def run(rank):
        argv=[sys.executable,'-Bu',str(TASK_FILE),'worker','--rank',str(rank),'--world',str(world)]
        if smoke:
            argv.append('--smoke')
        cores=sorted(os.sched_getaffinity(0))[rank::world]
        if not cores:
            raise ValueError('A native extraction rank has no assigned CPU core')
        with (home/f'rank-{rank:02d}.log').open('a') as f:
            subprocess.run(['taskset','-c',','.join(map(str,cores)),*argv],cwd=TASK,
                           env={**os.environ,'CUDA_VISIBLE_DEVICES':ids[rank]},stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(world) as pool:
        list(pool.map(run,range(world)))
    docs=[read(home/f'rank-{r:02d}.json') for r in range(world)]
    if len({v['gpu_uuid'] for v in docs})!=world or sum(v['rows'] for v in docs)!=(4 if smoke else N_FIT+N_HELD):
        raise ValueError('Incomplete physically bound geometry capture')
    stable(home/'capture-complete.json',{'world':world,'registration':bind(ROOT/'roster.json'),'shards':docs})
    print('Actual matched VLM source captures:',sum(v['rows'] for v in docs),world,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','launch','worker'))
    cli.add_argument('--rank',type=int,default=0)
    cli.add_argument('--world',type=int,default=1)
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    if args.action=='prepare':
        print(prepare()['roles'],flush=True)
    elif args.action=='launch':
        launch(args.smoke)
    else:
        worker(args.rank,args.world,args.smoke)
