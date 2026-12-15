"""Extend the simulator-training population without touching either recorded validation partition."""
import hashlib
from pathlib import Path

from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from simscale_panel import PANEL as ORIGINAL

BASE=ROOT/'cache/spatial-synthetic-v1'
PANEL=BASE/'panel.json'


def order(item):
    return hashlib.sha256(('spatial-synthetic-v1/'+item).encode()).digest()


def prepare():
    prior=read(ORIGINAL)['rows'];old=[r for r in prior if r['teacher']=='pdm']
    roles={r['session']:r['part'] for r in prior}
    supplied={(r['round'],r['file']) for r in old}
    used={r['origin'] for r in old}
    new=[]
    for ix in range(5):
        path=ROOT/'cache/simscale-inventory'/f'common-round-{ix}.json'
        doc=read(path)
        if doc['origin_split']!='TRAIN':raise ValueError('Nontraining parent')
        for r in doc['files']:
            if roles[r['session']]!='fit' or (ix,r['name']) in supplied:continue
            uid=hashlib.sha256(f'pdm/{ix}/{r["name"]}'.encode()).hexdigest()[:24]
            new.append({'uid':uid,'origin':r['origin'],'session':r['session'],'log':r['log'],'teacher':'pdm',
                        'round':ix,'file':r['name'],'part':'fit'})
    ranked=sorted(new,key=lambda r:order(r['uid']));first=[];other=[]
    for r in ranked:
        if r['origin'] in used:other.append(r)
        else:first.append(r);used.add(r['origin'])
    fit_old=[r for r in old if r['part']=='fit'];test_old=[r for r in old if r['part']!='fit']
    entries=fit_old+test_old+(first+other)[:49152-len(fit_old)]
    if (len(entries)!=52224 or len(set(r['uid'] for r in entries))!=len(entries) or
        {p:sum(r['part']==p for r in entries) for p in ('fit','val','hold')}!={'fit':49152,'val':1536,'hold':1536}):
        raise ValueError('Unexpected expanded synthetic population')
    val_sessions={r['session'] for r in entries if r['part']!='fit'}
    if any(r['session'] in val_sessions for r in entries if r['part']=='fit'):raise ValueError('Synthetic source leak')
    contract={'scope':'Only original TRAIN-backed PDM synthetic data. No human-retrieval recovery training.',
        'parentage':sha(ORIGINAL),'first_n':len(old),'rows':entries,'fit_unique_parents':len({r['origin'] for r in entries if r['part']=='fit'}),
        'tier_bounds':[[0,12288],[12288,22272],[22272,32256],[32256,42240],[42240,52224]]}
    BASE.mkdir(parents=True,exist_ok=True)
    if PANEL.exists() and read(PANEL)!=contract:raise ValueError('Synthetic expansion roster was changed')
    if not PANEL.exists():atomic_json(PANEL,contract)
    print({k:v for k,v in contract.items() if k not in ('rows','parentage')},flush=True)


if __name__=='__main__':prepare()
