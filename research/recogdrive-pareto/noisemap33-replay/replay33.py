"""Explicitly scheduled inference on a dedicated device. No training entry points."""
import os
import lzma
import pickle
from pathlib import Path
import numpy as np

import cross
from panels import AUDIT, FRESH, output, checkpoint, gaps, old_eligible, fresh_counts, swaps
from semantic import observe
from calls33 import event
from io33 import retry_io


def atomic_np(path, **fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.part')
    def write():
        with tmp.open('wb') as f:
            np.savez_compressed(f, **fields)
        tmp.replace(path)
    retry_io(write)


def paths(panel, kind, arm, epoch):
    return output()/'private'/panel.name/kind/arm/f'epoch{epoch:02}'


def read_np(path):
    def read():
        with np.load(path, allow_pickle=False) as z:
            return {k:z[k] for k in z.files}
    return retry_io(read)


def run_cpu(job):
    """R32 simulator, without replay.run's historical diagnostics."""
    import sim32
    row, plans, requests, need_states, context = job
    raw = lzma.decompress(sim32.replay.retry(lambda: sim32.replay.metric(sim32.rows[row]).read_bytes()))
    stored=Path(context['simulated_path'])
    if stored.exists():
        pack=read_np(stored)
        m,w,full=pack['score'],pack['poses'],pack['world']
        cache=pickle.loads(raw)
    else:
        event(context,scheduled=len(plans),simulation_attempts=len(plans))
        m,w,cache = sim32.replay.sim(raw, plans, False)
        full = np.array(sim32.replay.tr.sim.latest[1:], copy=True) if need_states else np.zeros((0,))
        event(context,scored=len(plans),batch_returns=1)
        atomic_np(stored,score=m,poses=w,world=full)
    ego = cache.ego_state.rear_axle
    actual = sim32.classify(sim32._relative(w,[ego.x,ego.y,ego.heading]))
    y = np.column_stack((m,sim32._passed(m),actual))
    if not need_states:
        return dict(y=y)
    obs = [observe(cache,world,score,cmd) for world,score,cmd in zip(full,m,requests)]
    result = {'obs_'+name:np.array([d[name] for d in obs]) for name in obs[0]}
    # Local, unlabelled human-review material only, never part of publication.
    xy = full[...,:2] - [ego.x,ego.y]
    cs,sn = np.cos(ego.heading),np.sin(ego.heading)
    rot = np.array([[cs,-sn],[sn,cs]])
    xy = xy @ rot
    traces = np.concatenate([xy,np.linalg.norm(full[...,3:5],axis=-1)[...,None]],axis=-1)
    mp = getattr(cache,'drivable_area_map',None)
    outlines=[]
    if mp is not None:
        for j,typ in enumerate(mp.map_types):
            if getattr(typ,'name',None) not in ('LANE','LANE_CONNECTOR'):
                continue
            poly = mp[mp.tokens[j]]
            if hasattr(poly,'exterior'):
                ring=(np.array(poly.exterior.coords)[:,:2]-[ego.x,ego.y]) @ rot
                outlines.extend([ring, np.array([[np.nan,np.nan]])])
    return dict(y=y, tracks=traces, outlines=np.vstack(outlines) if outlines else np.zeros((0,2)), **result)


def decode(panel, kind, arm, epoch, todo):
    """One independent worker, at most one simulation overlapped with inference."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    import torch
    import sim32
    import eval32
    from feed32 import sample_input
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    agent,_ = eval32.restore(checkpoint(arm,epoch))
    folder=paths(panel,kind,arm,epoch)
    last = None
    with ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn'),
                              initializer=sim32.init_cpu) as pool, torch.inference_mode():
        for pos,pairs in todo:
            row=int(panel.rows[pos])
            context=dict(job=f'{kind}-{panel.name}-{arm}-{epoch:02}',position=int(pos),
                         simulated_path=str(folder/f'{pos}.simulated.npz'))
            generated=folder/f'{pos}.plans.npz'
            if generated.exists():
                plans=read_np(generated)['plans']
            else:
                x=sample_input(row)
                attempted,returned=0,[]
                try:
                    for z,key in pairs:
                        attempted+=1
                        returned.append(eval32.solve(agent,x,row,key,z))
                finally:
                    event(context,scheduled=len(pairs),generation_attempts=attempted,generated=len(returned))
                plans=np.stack(returned)
                atomic_np(generated,plans=plans)
            if last:
                path,job=last
                atomic_np(path,**job.result())
            last=(folder/f'{pos}.npz',pool.submit(run_cpu,(row,plans,[p[0] for p in pairs],kind=='semantic',context)))
        if last:
            path,job=last
            atomic_np(path,**job.result())


def materialize(panel, kind, arm, epoch, schedule, engine=decode):
    folder=paths(panel,kind,arm,epoch)
    todo=[(p,keys) for p,keys in schedule.items() if not (folder/f'{p}.npz').exists()]
    if todo:
        engine(panel,kind,arm,epoch,todo)
    return {p:read_np(folder/f'{p}.npz') for p in schedule}


def x_live(panel,arm,epoch,engine=decode):
    routers={a:panel.read(a,epoch) for a in 'EF'}
    todo=gaps(panel,routers,routers[arm])
    items={i:[(z,k) for z in req for k in cross.LIVE] for i,req in enumerate(todo) if req}
    extra=materialize(panel,'live',arm,epoch,items,engine)
    fills={(i,z):extra[i]['y'].reshape(-1,len(cross.LIVE),9)[j]
           for i in items for j,z in enumerate(todo[i])}
    return dict(swaps(panel,routers,arm,fills), supplementary_calls=len(fills)*len(cross.LIVE))


def y_fresh(panel,arm,epoch,engine=decode):
    take=old_eligible(panel)
    schedule={i:[(int(z),FRESH[2*z+j]) for z in np.flatnonzero(use) for j in range(2)]
              for i,use in enumerate(take) if use.any()}
    packs=materialize(panel,'fresh',arm,epoch,schedule,engine)
    draws=np.full_like(panel.old['audit'],np.nan,dtype=float)
    for i,p in packs.items():
        draws[i,take[i]]=p['y'].reshape(-1,2,9)
    if arm=='D0':
        atomic_np(paths(panel,'fresh','D0',0)/'base.npz',draws=draws)
        ref=draws
    else:
        ref=read_np(paths(panel,'fresh','D0',0)/'base.npz')['draws']
    return dict(fresh_counts(panel,arm,epoch,panel.read(arm,epoch),draws,ref),
                supplementary_calls=sum(map(len,schedule.values())))


def evidence(panel, arm, epoch, pos):
    packs=[read_np(paths(panel,'semantic',arm,epoch)/f'{i}.npz') for i in pos]
    return {k[4:]:np.stack([p[k] for p in packs]).reshape(-1,8,2)
            for k in packs[0] if k.startswith('obs_')}


def z_semantic(panel, arm, epoch, engine=decode):
    pos=panel.subset()
    schedule={int(i):[(j//2,k) for j,k in enumerate(AUDIT)] for i in pos}
    packs=materialize(panel,'semantic',arm,epoch,schedule,engine)
    from blind import packets
    packets(panel,arm,epoch,pos,packs)
    before=evidence(panel,'D0',0,pos)
    after=evidence(panel,arm,epoch,pos)
    old=panel.old['audit'][pos]
    cur=panel.read(arm,epoch)['audit'][pos]
    req=np.arange(8)[None,:,None]
    def flags(y):
        return (y[...,7]==1)&(y[...,8]==req)&(y[...,0]>=.90)
    o,n=flags(old),flags(cur)
    known0,known1=before['known']>0,after['known']>0
    ok0,ok1=before['success']>0,after['success']>0
    valid=known0 & known1
    p=(cur[...,7]==1)
    hit=(cur[...,8]==req)
    high=(cur[...,0]>=.90)
    near=after['near_request']>0
    fields=dict(after, old_known=known0, old_success=ok0, both_known=valid,
                only_old_known=known0 & ~known1, only_new_known=known1 & ~known0,
                both_unknown=~known0 & ~known1,
                old_W90=o, current_W90=n, old_W90_lost=o&~n,
                current_match=hit, current_match_known=hit&known1,
                current_match_success=hit&ok1, current_miss_success=~hit&ok1,
                current_miss_known=~hit&known1, current_feasible=p,
                independent_pass_high=ok1&p&high)
    for label,mask in [('all',np.ones_like(o)),('lost',o&~n),('kept',o&n),
                       ('lost_high_pass',o&~hit&p&high),('added',~o&n),
                       ('lost_high_fail',o&high&~p),('lost_score',o&~high)]:
        for cond,m in [('',mask),('_near',mask&near),('_far',mask&~near&(after['margin_known']>0))]:
            prefix=label+cond+'_'
            fields.update({prefix+k:m&b for k,b in {
                'n':np.ones_like(o), 'unknown':~known1,'known':known1,'success':ok1,
                'both_known':valid,'old_confirmed_known':valid&ok0,
                'semantic_kept':valid&ok0&ok1,'semantic_lost':valid&ok0&~ok1,
                'old_unconfirmed':known0&~ok0,'old_unknown':~known0}.items()})
    scene={}
    for k,mask in [('any',ok1),('pass',ok1&p),('high',ok1&p&high)]:
        possible=(mask|~known1) if k=='any' else (mask|(~known1&p&((k=='pass')|high)))
        for name,sl in [('all',slice(None)),('no_stop',slice(1,None))]:
            for bound,a in [('lower',mask),('upper',possible)]:
                # Speed and direction can both describe a track. Keep this metric
                # explicitly request-based; do not call it distinct manoeuvres.
                scene[f'{k}_{name}_two_requests_{bound}']=a[:,sl,:].all(2).sum(1)>=2
    return dict(arm=arm,epoch=epoch,keys=AUDIT,supplementary_calls=len(pos)*16,
                sample_size=len(pos),slot=panel.group(fields,pos),
                scene=panel.group(scene,pos))
