"""Source-only shared-prefix G2 expert samples and the fixed opportunity gate."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np
import torch

from readout import TASK
sys.path[:0] = [str(TASK/'src/edge_evening'),str(TASK/'src/edge_backbone')]
from local_locomotion import chords
from transfer_new import digest, read, unchanged

ROOT=TASK/'runtime/edge-target-explore/expert-four'
REG=TASK/'research/edge-expert-four-sample-gate.md'
CORPUS=TASK/'runtime/corpus-raw/TRAIN'
SOURCE=TASK/'runtime/edge-full-controls/source-v1'
INPUT=TASK/'runtime/edge_backbone/sft-g2-formal-priority-plans/TRAIN'
OFFSET=TASK/'runtime/edge-source-recovery'
PACKAGE=TASK/'delivery/edge-g2-ungated'
QUOTAS={'restart':64,'stays':24,'reverse':24,'normal':48}
ACTORS=('single','sample-1','sample-2','sample-3','sample-4','frozen-ungated')


def source_sort(s):
    return hashlib.sha256(('c4-edge-g2-four-271349:'+s).encode()).hexdigest()


def balanced(ids,sessions,tokens,count):
    logs=defaultdict(list)
    for i in ids: logs[sessions[i]].append(int(i))
    for x in logs.values(): x.sort(key=lambda i:source_sort(tokens[i]))
    order=sorted(logs,key=source_sort)
    result=[]
    for tier in range(max(map(len,logs.values()))):
        for log in order:
            if tier<len(logs[log]):result.append(logs[log][tier])
        if len(result)>=count:return result[:count]
    raise ValueError('Insufficient source coverage for the locked stratum')


def npy(root,key):
    return np.load(root/(key+'.npy'),mmap_mode='r',allow_pickle=False)


def source_plan():
    from sft_contract import WEIGHTS_SHA256

    clean_ids=np.load(SOURCE/'fit-rows.npy'); corpus=npy(CORPUS,'token').astype(str)
    roles=npy(SOURCE,'token').astype(str)[clean_ids]; lookup={k:i for i,k in enumerate(corpus)}
    ids=np.asarray([lookup[k] for k in roles]); aux=npy(CORPUS,'aux')[ids]; gt=npy(CORPUS,'gt')[ids]
    rec=npy(CORPUS,'session').astype(str)[ids]; fore=chords(gt)[0]
    neg=fore<-.02; reverse=(neg[:,:-1]&neg[:,1:]).any(1); low=np.abs(aux[:,16])<.5
    restart=low&(fore[:,:2].sum(1)>.5)&(fore.sum(1)>2)&~reverse
    stays=low&(np.abs(fore).sum(1)<.6)&~reverse
    normal=~low&~reverse&(fore[:,:2].sum(1)>.5)
    kinds={'restart':restart,'stays':stays,'reverse':reverse,'normal':normal}
    selected={roles[i]:{'source_index':int(ids[i]),'recording':str(rec[i]),'kind':k}
              for k,quota in QUOTAS.items() for i in balanced(np.flatnonzero(kinds[k]),rec,roles,quota)}
    info=INPUT/'plan.json'; files=read(info)['chunks']; rows={}
    for c in files:
        f=INPUT/(c['name']+'.json')
        if digest(f)!=c['sha256']:raise ValueError('Changed G2 source manifest block')
        for row in read(f):
            if row['token'] in selected: rows[row['token']]=row
    if set(rows)!=set(selected):raise ValueError('Incomplete original causal observations')
    clean=[{'token':k,**d,'input':rows[k]} for k,d in selected.items()]
    moved=OFFSET/'rosters/fit.json'; shifts=read(moved); off=OFFSET/'captures/fit/complete.json'; receipt=read(off)
    if receipt['rows']!=2048 or digest(moved)!=receipt['roster']:
        raise ValueError('Offset assets do not match their same-time accepted registry')
    logs=np.array([r['recording'] for r in shifts]); key=np.array([r['child'] for r in shifts])
    reverse_shift=chords(npy(off.parent,'gt')[:,1])[0]<-.02
    is_reverse=(reverse_shift[:,:-1]&reverse_shift[:,1:]).any(1)
    ids=balanced(np.flatnonzero(is_reverse),logs,key,16)+balanced(np.flatnonzero(~is_reverse),logs,key,16)
    offset=[{'row':i,**shifts[i]} for i in ids]
    unchanged(ROOT/'roster.json',{'registration':digest(REG),'program':digest(Path(__file__)),'source_plan':digest(info),'source_role':digest(SOURCE/'complete.json'),
                      'source_fit_offsets':digest(off),'clean':clean,'offset':offset,'checkpoint':WEIGHTS_SHA256,'seeds':[20261122,20261124]})


def save(path,**kwargs):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pending')
    with tmp.open('wb') as f:np.savez(f,**kwargs)
    tmp.replace(path)


def sample(agent,row,recheck):
    packed,camera,times=agent.prepare(row)
    if set(packed)!={'tokenized_data','ego_history_xyz','ego_history_rot'} or len(camera)!=22 or max(times)!=0:
        raise ValueError('The expert did not receive the frozen current causal observation')
    def call(k,seed):
        data=agent.driver._helper.to_device({**packed,'tokenized_data':dict(packed['tokenized_data'])},agent.device)
        torch.manual_seed(seed)
        t=time.monotonic()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            xyz,rot,_=agent.model.sample_trajectories_from_data(data,num_traj_sets=1,num_traj_samples=k)
        if xyz.shape!=(1,1,k,64,3):raise ValueError(f'Unexpected native expert horizon {xyz.shape}')
        pos=xyz[0,0,:,4:40:5,:2].float().cpu().numpy(); rr=rot[0,0,:,4:40:5].float().cpu().numpy()
        return np.concatenate((pos,np.arctan2(rr[:,:,1,0],rr[:,:,0,0])[...,None]),axis=-1), time.monotonic()-t
    single,w1=call(1,20261122); many,w4=call(4,20261124)
    if not np.isfinite(many).all() or (recheck and not np.array_equal(many,call(4,20261124)[0])):
        raise ValueError('Four same-observation expert plans were not deterministic with the frozen seed')
    return np.concatenate((single,many)),[w1,w4]


def worker(rank,count,small):
    from sft import SFTFeatures
    from sft_contract import WEIGHTS_SHA256
    if torch.cuda.device_count()!=1 or (not small and ('COMPUTE_POOL_TASK' not in os.environ or socket.gethostname()!='dlc1y655hnd6ohva-master-0')):
        raise ValueError('Expected one allocated physical card per worker on the appropriate source node')
    p=ROOT/'roster.json'; spec=read(p)
    if spec['program']!=digest(Path(__file__)) or spec['registration']!=digest(REG) or spec['checkpoint']!=WEIGHTS_SHA256:
        raise ValueError('Changed four-sample source experiment')
    clean,offset=(spec[k][:2] if small else spec[k] for k in ('clean','offset'))
    torch.set_num_threads(1); m=SFTFeatures(); pairs=[]; honest=[]; times=[]
    for row in clean[rank::count]:
        ps,d=sample(m,row['input'],small); pairs.append(ps); times.append(d)
    for row in offset[rank::count]:
        outputs=[]
        for view in ('clean','moved'):
            ps,d=sample(m,row[view],False); outputs.append(ps); times.append(d)
        honest.append(outputs)
    home=ROOT/('engineering' if small else 'formal'); path=home/f'rank-{rank:02}.npz'
    save(path,clean=np.asarray(pairs),offset=np.asarray(honest),seconds=np.asarray(times))
    unchanged(path.with_suffix('.json'),{'manifest':digest(p),'device':str(torch.cuda.get_device_properties(0).uuid),'payload':digest(path),
               'peak_allocated_bytes':torch.cuda.max_memory_allocated(0)})


def launch(small):
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(','); n=1 if small else 16
    if len(set(visible))!=n:raise ValueError('Unexpected count of physical source cards')
    home=ROOT/('engineering' if small else 'formal'); home.mkdir(parents=True,exist_ok=True); p=ROOT/'roster.json'
    spec=read(p); lock=digest(p)
    def run(i):
        with (home/f'rank-{i:02}.log').open('w') as out:
            subprocess.run([sys.executable,'-uB',__file__,'worker','--rank',str(i),'--count',str(n)]+(['--smoke'] if small else []),
                           stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible[i]),check=True)
    with ThreadPoolExecutor(max_workers=n) as pool:list(pool.map(run,range(n)))
    count=(2,2) if small else (len(spec['clean']),len(spec['offset']))
    clean=np.zeros((count[0],5,8,3),dtype=np.float32); offset=np.zeros((count[1],2,5,8,3),dtype=np.float32)
    devices=[]; peak=[]; timing=[]
    for i in range(n):
        part=home/f'rank-{i:02}.npz'; r=read(part.with_suffix('.json'))
        if r['manifest']!=lock or r['payload']!=digest(part):raise ValueError('Changed source four-sample rank output')
        with np.load(part,allow_pickle=False) as d:
            clean[i::n]=d['clean'];offset[i::n]=d['offset'];timing.append(d['seconds'])
        devices.append(r['device']); peak.append(r['peak_allocated_bytes'])
    if len(set(devices))!=n or not np.isfinite(clean).all() or not np.isfinite(offset).all():
        raise ValueError('Invalid true PPU coverage or action shape')
    file=home/'expert.npz'; save(file,clean=clean,offset=offset,tokens=np.array([r['token'] for r in spec['clean'][:count[0]]]))
    unique=np.max(np.abs(clean[:,1:]-clean[:,1:2]),axis=(1,2,3))>1e-3
    if not unique.any():raise ValueError('The actual source expert samples did not vary')
    elapsed=np.concatenate(timing)
    unchanged(home/'capture.json',{'status':'SHARED_PREFIX_EXPERT_FOUR_ACTUAL_'+('DSW' if small else 'FORMAL_16'),
                  'payload':digest(file),'roster':lock,'devices':devices,'diverse_clean':int(unique.sum()),'clean':count[0],'offset_pairs':count[1],
                  'seconds_median_1_4':np.median(elapsed,axis=0).tolist(),'peak_allocated_bytes':max(peak)})


def baseline():
    from capture import bound_train, past_state

    source=ROOT/'roster.json'; spec=read(source); tokens=[r['token'] for r in spec['clean']]
    home=ROOT/'formal'; raw=home/'expert.npz'; proof=read(home/'capture.json')
    if proof['roster']!=digest(source) or proof['payload']!=digest(raw) or proof['clean']!=160:
        raise ValueError('Missing matched expert source actions')
    tool=spec_from_file_location('expert_panel_fixed_ungated',PACKAGE/'predict.py'); module=module_from_spec(tool);tool.loader.exec_module(module)
    model=module.load_policy(); torch.set_num_threads(4)
    cache,index,_,signature=bound_train('sft-g2','fit'); lookup={t:i for i,t in enumerate(cache.tokens.astype(str))}
    i=np.asarray([lookup[t] for t in tokens]); physical=index[i]; data=cache.gather(i)
    if npy(CORPUS,'token')[physical].astype(str).tolist()!=tokens or physical.tolist()!=[r['source_index'] for r in spec['clean']]:
        raise ValueError('Kinematic source observations changed')
    anchor=model(data['z'],data['query'],torch.from_numpy(past_state(physical))).numpy()
    with np.load(raw,allow_pickle=False) as r:
        if r['tokens'].tolist()!=tokens:raise ValueError('Different source command ordering')
        proposals=np.concatenate((r['clean'],anchor[:,None]),axis=1)
    path=home/'actions.npz';save(path,tokens=np.array(tokens),poses=proposals,candidate_ids=np.tile(np.arange(6),(len(tokens),1)))
    unchanged(home/'actions.json',{'hash':digest(path),'raw':digest(raw),'features':signature,'roster':digest(source),'actor':digest(PACKAGE/'predict.py')})


def native(version):
    home=ROOT/'formal'; p=home/'actions.npz'; lock=read(home/'actions.json')
    if digest(p)!=lock['hash']:raise ValueError('Changed true expert and baseline commands')
    subprocess.run([sys.executable,'-uB',str(TASK/'src/score_candidates.py'),'--split','TRAIN','--protocol',version,
                    '--input',str(p),'--output',str(home/version),'--workers','12','--verify-per-scene','2'],check=True)


def decision():
    home=ROOT/'formal'; p=home/'actions.npz'; specs=read(ROOT/'roster.json'); score={}; met={}
    for v,name in (('v1','score'),('v2','score_no_ec')):
        folder=home/v; complete=folder/'complete.json'; receipt=read(complete)
        if (receipt['scenes'],receipt['candidates_per_scene'],receipt['input_sha256'],receipt['verified'])!=(160,6,digest(p),320) or receipt['files_sha256']['metrics.npy']!=digest(folder/'metrics.npy'):
            raise ValueError('Counterfactual score receipt changed')
        values=npy(folder,'metrics'); names=receipt['metric_names']; ix=[names.index(k) for k in ('no_at_fault_collisions','drivable_area_compliance')]
        met[v]=digest(complete); score[v]=(values[:,:,names.index(name)],(values[:,:,ix]==1).all(-1))
    with np.load(p,allow_pickle=False) as raw: poses=raw['poses']
    fore=chords(poses.reshape(-1,8,3))[0].reshape(160,6,8)
    progresses=(fore[:,:,:2].sum(2)>.5)&(fore.sum(2)>2)
    allowed=progresses.copy()
    for y,safe in score.values():allowed&=safe&(y>=y[:,5,None]-.02)
    panel=specs['clean']; strata=np.array([r['kind'] for r in panel]); recording=np.array([r['recording'] for r in panel]);
    active=(strata=='restart')&~allowed[:,0]&~allowed[:,5]&allowed[:,1:5].any(1)
    counts={k:{'rows':int((strata==k).sum()),'native_action_means':{v:{a:float(100*y[strata==k,i].mean()) for i,a in enumerate(ACTORS)} for v,(y,_) in score.items()},
               'progresses':dict(zip(ACTORS,progresses[strata==k].sum(0).tolist(),strict=True))} for k in QUOTAS}
    shift=OFFSET/'captures/fit'; gt=npy(shift,'gt')[[r['row'] for r in specs['offset']]]
    with np.load(home/'expert.npz',allow_pickle=False) as raw: error=np.linalg.norm(raw['offset'][...,:2]-gt[:,:,None,:,:2],axis=-1).mean(-1)
    offset={'pairs':len(gt),'median_ade_single_clean_moved':np.median(error[:,:,0],axis=0).tolist(),'median_min_four_ade_clean_moved':np.median(error[:,:,1:].min(2),axis=0).tolist(),
            'statistic_scope':'own recorded-trace geometry only'}
    n,g=int(active.sum()),len(set(recording[active])); accepted=n>=10 and g>=8
    result={'status':'SOURCE_OPPORTUNITY_GATE_PASSED' if accepted else 'SOURCE_OPPORTUNITY_GATE_STOPPED','roster':digest(ROOT/'roster.json'),'actions':digest(p),
            'native':met,'source':counts,'captured_offset':offset,'new_restart_safe_opportunities':n,'opportunity_recordings':g,'no_training':True}
    unchanged(home/'opportunity.json',result);print(result['status'],n,g,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('plan','launch','worker','baseline','native','decision'))
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--rank',type=int,default=0);parser.add_argument('--count',type=int,default=1);parser.add_argument('--protocol',choices=('v1','v2'));a=parser.parse_args()
    if a.action=='launch':launch(a.smoke)
    elif a.action=='worker':worker(a.rank,a.count,a.smoke)
    elif a.action=='native':native(a.protocol)
    else:{'plan':source_plan,'baseline':baseline,'decision':decision}[a.action]()
