"""Recover privileged TRAIN quantities behind the native two-trajectory progress comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np

import clean_bank as bank
import clean_bank_score as native
from pack_labels import atomic_json

ROOT=bank.TASK
CACHE=ROOT/'cache/opportunity'
PANEL=CACHE/'pilot-panel.json'
SPLITS=(('fit',96,6144),('val',12,768),('hold',22,1280))
VERSION=('v1.1','v2.2')


def key(value):
    return hashlib.sha256(('opportunity-1202/'+value).encode()).digest()


def prepare():
    tokens=np.load(bank.ROOT/'v2.2-TRAIN-20k/token.npy')
    roster=bank.score.read(bank.DATA)
    session={row['token']:row['session'] for row in (roster['rows'][i] for i in roster['indices']['TRAIN'])}
    with np.load(bank.ROOT/'BANK.npz') as state:
        excluded=set(state['expert_token'])
    grouped={}
    for i,t in enumerate(tokens):
        if t not in excluded:grouped.setdefault(session[t],[]).append(i)
    sessions=sorted(grouped,key=key)
    if len(sessions)!=130:raise ValueError('Unexpected number of TRAIN sources')
    rows=[]
    current=0
    for name,n,count in SPLITS:
        subset=set(sessions[current:current+n])
        current+=n
        pool=[i for s in subset for i in grouped[s]]
        chosen=sorted(pool,key=lambda i:key(tokens[i]))[:count]
        if len(chosen)!=count or len({session[tokens[i]] for i in chosen})!=n:
            raise ValueError(f'Insufficient training observations for {name}')
        rows.extend({'token':str(tokens[i]),'source':session[tokens[i]],'part':name,'bank_row':i} for i in chosen)
    data={'seed':'opportunity-1202','scope':'TRAIN only, excludes medoid-source rows',
          'versions':list(VERSION),'rows':rows,'sources':{str(p):bank.score.digest(p) for p in
             [bank.DATA,bank.ROOT/'BANK.npz',*[bank.ROOT/(v+'-TRAIN-20k')/'complete.json' for v in VERSION],
              ROOT/'notes/opportunity-pilot-contract.md',ROOT/'notes/opportunity-joint-addendum.md']}}
    CACHE.mkdir(parents=True,exist_ok=True)
    if PANEL.exists():
        if bank.score.read(PANEL)!=data:raise ValueError('A bound pilot panel exists with different membership')
    else:bank.score.dump(PANEL,data)
    print(len(rows),bank.score.digest(PANEL),flush=True)


class Capture:
    def __init__(self,scorer):
        self.scorer=scorer

    def __getattr__(self,name):
        return getattr(self.scorer,name)

    def score_proposals(self,states,*args,**kwargs):
        result=self.scorer.score_proposals(states,*args,**kwargs)
        d=self.scorer._progress_raw.copy()
        g=self.scorer._multi_metrics.prod(axis=0).copy()
        if len(states)==65:
            self.d=d
            self.g=g
        elif len(states)==1:
            self.human=np.array([d[0],g[0]],dtype=np.float64)
        else:raise ValueError(f'Unexpected proposal count {len(states)}')
        return result


def init_worker(version):
    global VER,CASES,IDS,LABELS,NAMES,MONITOR
    VER=version
    native.initialize(version,'TRAIN',bank.ROOT/'BANK.npz')
    MONITOR=Capture(bank.score.scorer)
    bank.score.scorer=MONITOR
    CASES=bank.score.population('TRAIN',version)[0]
    folder=bank.ROOT/(version+'-TRAIN-20k')
    IDS=np.load(folder/'candidate_ids.npy',mmap_mode='r')
    LABELS=np.load(folder/'metrics.npy',mmap_mode='r')
    NAMES=bank.score.read(folder/'complete.json')['metrics']


def collect(rows):
    recordings=[]
    for row in rows:
        token=row['token']
        i=row['bank_row']
        log,path=CASES[token]
        cache=bank.score.load_cache(path)
        bank.score.verify_cache_identity(cache,VER,log,token)
        MONITOR.human=np.full(2,np.nan)
        measured=native.vectorized_labels(cache,IDS[i],VER)
        error=float(np.max(np.abs(measured-LABELS[i])))
        if error>1.e-7:raise ValueError(f'Prior independent native labels differ for {token}: {error}')
        d,g=MONITOR.d,MONITOR.g
        if d.shape!=(65,) or g.shape!=(65,):raise ValueError('Wrong native reference and candidates')
        gate_names=['no_at_fault_collisions','drivable_area_compliance']
        if VER=='v2.2':gate_names+=['driving_direction_compliance','traffic_light_compliance']
        G=np.prod(measured[:,[NAMES.index(n) for n in gate_names]],axis=1)
        ref=d[0]*g[0]
        source_length=d[1:]*g[1:] if VER=='v1.1' else d[1:]
        expected=G*(np.minimum(1.,source_length/ref) if ref>5. else np.ones(len(G)))
        actual=G*measured[:,NAMES.index('ego_progress')]
        formula_error=float(np.max(np.abs(actual-expected)))
        if formula_error>1.e-9:raise ValueError(f'Progress identity failed for {token}: {formula_error}')
        w=5/(12 if VER=='v1.1' else 14)
        rest=measured[:,-1]-w*actual
        if np.min(rest)<-1.e-10 or np.max(rest)>1-w+1.e-9:
            raise ValueError('Nonprogress score is outside its native range')
        recordings.append((d[1:],g[1:],G,measured[:,-1],rest,np.array([d[0],g[0],ref]),MONITOR.human.copy(),
                           [formula_error,error]))
    columns=('D','raw_gate','gate','native','rest','reference','human','max_error')
    return {k:np.stack(v).astype(np.float64) for k,v in zip(columns,zip(*recordings),strict=True)}


def save(path,arrays):
    pending=path.with_suffix('.pending.npz')
    np.savez_compressed(pending,**arrays)
    pending.replace(path)


def run(args):
    rows=bank.score.read(PANEL)['rows']
    if args.smoke:
        # Exercise cases from all membership partitions without selecting on outcomes.
        rows=[next(r for r in rows if r['part']==s) for s,_,_ in SPLITS]
    folder=args.out/args.version
    folder.mkdir(parents=True,exist_ok=True)
    root_sha=bank.score.digest(PANEL)
    source_sha=bank.score.digest(Path(__file__).resolve())
    ranked=[rows[i:i+32] for i in range(0,len(rows),32)]
    meta={'panel_sha256':root_sha,'source_sha256':source_sha,'version':args.version,'smoke':args.smoke}
    seal=folder/'seal.json'
    if seal.exists():
        if bank.score.read(seal)!=meta:raise ValueError('Changed raw-label extraction')
    else:bank.score.dump(seal,meta)
    started=time.monotonic()
    work=[]
    for i,block in enumerate(ranked):
        receipt=folder/f'block-{i:04d}.json'
        path=receipt.with_suffix('.npz')
        if receipt.exists():
            prev=bank.score.read(receipt)
            if prev['tokens']!=[r['token'] for r in block] or prev['sha256']!=bank.score.digest(path):
                raise ValueError('Changed completed extraction block')
        else:work.append((i,block))
    if work:
        with ProcessPoolExecutor(max_workers=min(len(work),args.workers),mp_context=mp.get_context('fork'),
                                 initializer=init_worker,initargs=(args.version,)) as pool:
            for (i,block),values in zip(work,pool.map(collect,[r for _,r in work],chunksize=1),strict=True):
                path=folder/f'block-{i:04d}.npz'
                save(path,values)
                bank.score.dump(path.with_suffix('.json'),{'tokens':[r['token'] for r in block],'sha256':bank.score.digest(path)})
                if i%16==0:print(args.version,i+1,len(ranked),round(time.monotonic()-started,1),flush=True)
    all_columns={}
    for i in range(len(ranked)):
        with np.load(folder/f'block-{i:04d}.npz') as block:
            for k in block.files:all_columns.setdefault(k,[]).append(block[k])
    packed={k:np.concatenate(parts) for k,parts in all_columns.items()}
    packed.update(token=np.asarray([r['token'] for r in rows]),session=np.asarray([r['source'] for r in rows]),
                  part=np.asarray([r['part'] for r in rows]),bank_row=np.asarray([r['bank_row'] for r in rows]))
    save(folder/'labels.npz',packed)
    atomic_json(folder/'PASS.json',{'status':'PASS','rows':len(rows),'candidates':64,'version':args.version,
        'max_formula_error':float(packed['max_error'][:,0].max()),'max_previous_label_error':float(packed['max_error'][:,1].max()),
        'sha256':bank.score.digest(folder/'labels.npz'),'seconds_this_attempt':time.monotonic()-started})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','run'])
    p.add_argument('--version',choices=VERSION)
    p.add_argument('--out',type=Path)
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare()
    else:run(a)
