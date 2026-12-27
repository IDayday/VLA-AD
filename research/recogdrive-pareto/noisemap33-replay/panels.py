"""Read completed R32 outputs only. Public files hold additive per-log fields."""
import gzip
import json
import os
from pathlib import Path
import numpy as np

import cross
import loss_events
from io33 import retry_io

NODE = {a: ('a' if a in ('D0', 'B', 'D', 'F') else 'b') for a in ['D0', *'ABCDEF']}
SEED = 'seed901931'
AUDIT = tuple(range(320201, 320217))
FRESH = tuple(range(330201, 330217))


def root(node):
    return (Path(os.environ.get('OUT32_'+node.upper(), '') or
                 Path(os.environ['RUNTIME32']) / node) / SEED)


def output():
    return Path(os.environ['OUT33'])


def scores(panel, arm, epoch, rows=None):
    stem = root(NODE[arm]) / 'evaluation' / panel / arm / f'epoch{epoch:02}'
    def read():
        with np.load(stem / 'scores.npz', allow_pickle=False) as z:
            if rows is None:
                return {k:z[k] for k in z.files}
            by_row = {int(r): i for i,r in enumerate(z['row'])}
            order = [by_row[int(r)] for r in rows]
            return {k:z[k][order] for k in z.files}
    return retry_io(read)


def checkpoint(arm, epoch):
    return root(NODE[arm]) / 'training' / ('B' if arm == 'D0' else arm) / f'epoch{epoch:02}.ckpt'


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.part')
    blob = (json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n').encode()
    def write():
        with temp.open('wb') as f:
            f.write(gzip.compress(blob, mtime=0) if path.suffix=='.gz' else blob)
        temp.replace(path)
    retry_io(write)


class Panel:
    def __init__(self, panel):
        self.name = panel
        self.old = scores(panel, 'D0', 0)
        self.rows = self.old['row'].astype(int)
        self.block = self.old['z'].astype(int)
        design = Path(os.environ['P1']) / 'design'
        self.support = np.load(design/'support.npy',mmap_mode='r')[self.rows].astype(bool)
        # Preserve R32 log numbering on the full design before selecting panels.
        ids = np.unique(np.load(design/'group.npy'), return_inverse=True)[1].reshape(-1)
        self.logs = ids[self.rows]
        self.multi = self.support.sum(1) >= 2
        self.alt_ok = self.multi & self.support[np.arange(len(self.rows)),self.block]
        self.cuts = {'all': np.ones(len(self.rows),bool), 'multi':self.multi,
                     'single':~self.multi, 'witnessed_primary_and_backup':self.alt_ok}

    def subset(self, n=100):
        """Fixed before reading model outcomes. Round-robin over shuffled log queues."""
        rng = np.random.default_rng(330317)
        order = rng.permutation(np.unique(self.logs[self.multi]))
        buckets = [list(rng.permutation(np.flatnonzero(self.multi & (self.logs==log))))
                   for log in order]
        selected = []
        while len(selected)<n and any(buckets):
            for b in buckets:
                if b and len(selected)<n:
                    selected.append(b.pop())
        return np.asarray(selected,dtype=int)

    def read(self, arm, epoch):
        return self.old if arm=='D0' else scores(self.name,arm,epoch,self.rows)

    def group(self, fields, positions=None, masks=None):
        """Reduce scene axis only; preserve request/draw axes and paired log strata."""
        idx = np.arange(len(self.rows)) if positions is None else positions
        labels = self.logs[idx]
        if masks is None:
            masks = {k:v[idx] for k,v in self.cuts.items()}
        result = []
        for log in np.unique(labels):
            same = labels==log
            for tag, pick in masks.items():
                part = same & pick
                if not part.any():
                    continue
                sums = {k:np.sum(v[part], axis=0, dtype=np.float64).tolist()
                        for k,v in fields.items()}
                result.append(dict(log=int(log),stratum=tag,n=int(part.sum()),sums=sums))
        return result


def transitions(panel, arm, epoch, current):
    base, cur = panel.old['audit'], current['audit']
    f = loss_events.events(base, cur)
    for j in range(8):
        actual = cur[...,8]==j
        f[f'actual_{j}'] = actual
        f[f'lost_to_{j}'] = actual & f['W90_lost']
        f[f'lost_high_pass_to_{j}'] = actual & f['W90_s1p1m0']
    return dict(arm=arm,epoch=epoch,keys=AUDIT,slot=panel.group(f),
                scene=panel.group(loss_events.scene_events(base,cur)))


def cells(panel, routers, generator):
    for a, router in routers.items():
        for phase, req in cross.requests(router, panel.block).items():
            vals, origin = cross.cached(generator,req,cross.LIVE)
            yield a,phase,req,vals,origin


def gaps(panel, routers, generator):
    """Per scene, distinct missing commands only; the two routes can coincide."""
    todo = [set() for _ in panel.rows]
    for _,_,req,_,origin in cells(panel,routers,generator):
        for i in np.flatnonzero(origin==0):
            todo[i].add(int(req[i]))
    return [sorted(x) for x in todo]


def swaps(panel, routers, generator_name, fills=None):
    """One generator, both routers. No score-informed routing."""
    g = routers[generator_name]
    choices = {k:cross.requests(v,panel.block) for k,v in routers.items()}
    records = []
    for a,phase,req,y,src in cells(panel,routers,g):
        alt = phase=='alt_live'
        diff = choices['E'][phase]!=choices['F'][phase]
        masks = {**panel.cuts, 'different_request': diff,
                 'different_multi':diff & panel.multi, 'same_request':~diff,
                 'different_witnessed':diff & panel.alt_ok}
        if fills is not None:
            for i in np.flatnonzero(src==0):
                y[i] = fills[int(i),int(req[i])]
        seen = cross.live_events(y,req,panel.block)
        common = dict(native=src==1, from_alt=src==2, originally_missing=src==0,
                      generated=(src==0) & (fills is not None),
                      differs=diff, changed=req!=choices[a]['live'],
                      requested=req[:,None]==np.arange(8))
        pack = dict(router=a,generator=generator_name,phase=phase,
                    source=panel.group(common,masks=masks),
                    live=panel.group(seen,masks=masks))
        if fills is None:
            stats = cross.joint(g['audit'],routers[a]['pi'],req,
                                blocked=panel.block if alt else None)
            pack['joint'] = panel.group(stats,masks=masks)
        records.append(pack)
    return dict(keys=cross.LIVE,forced_keys=AUDIT,cells=records,
                stage='cache_only' if fills is None else 'live_complete',
                missing_distinct_requests=sum(map(len,gaps(panel,routers,g))))


def old_eligible(panel):
    y = panel.old['audit']
    return panel.multi[:,None] & ((y[...,0]>=.90) & (y[...,7]==1) &
                                  (y[...,8]==loss_events.REQUEST)).any(-1)


def fresh_counts(panel, arm, epoch, current, draws, reference):
    old, new = panel.old['audit'], current['audit']
    take = old_eligible(panel)
    # Only W90 is in the prespecified target population for additional draws.
    fields = {k:v & take[...,None] if v.dtype==bool else v*take[...,None] for k,v in loss_events.fresh_events(old,new,draws).items()
              if k.startswith('fresh_W90_')}
    current_hit = (draws[...,0]>=.90)&(draws[...,7]==1)&(draws[...,8]==loss_events.REQUEST)
    base_hit = (reference[...,0]>=.90)&(reference[...,7]==1)&(reference[...,8]==loss_events.REQUEST)
    original = (old[...,0]>=.90)&(old[...,7]==1)&(old[...,8]==loss_events.REQUEST)
    hit = (new[...,0]>=.90)&(new[...,7]==1)&(new[...,8]==loss_events.REQUEST)
    for scope,mask in [('eligible',take),('old_repeat',original.all(-1)),
                       ('any_loss',(original & ~hit).any(-1)),
                       ('blank',take & ~hit.any(-1))]:
        mask = mask & take
        fields[scope+'_n'] = mask
        for label,h in [('D0',base_hit),('current',current_hit)]:
            fields[scope+'_'+label+'_success'] = mask[...,None]&h
            fields[scope+'_'+label+'_any'] = mask&h.any(-1)
            fields[scope+'_'+label+'_both'] = mask&h.all(-1)
        fields[scope+'_D0_only'] = mask & base_hit.any(-1) & ~current_hit.any(-1)
        fields[scope+'_current_only'] = mask & current_hit.any(-1) & ~base_hit.any(-1)
    return dict(arm=arm,epoch=epoch,keys=FRESH,counts=panel.group(fields))
