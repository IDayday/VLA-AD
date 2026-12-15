"""Select intact short stretches of original TRAIN before computing new per-command or pair feedback."""
from collections import defaultdict
import hashlib
import numpy as np
from residual_panel import ROOT,read,sha
from pack_labels import atomic_json

BASE=ROOT/'cache/policy-credit-v1'
PANEL=BASE/'panel.json'
SPEC=ROOT/'configs/spatial_vlm-formal-v1/policy-specs.json'


def key(t):
    return hashlib.sha256(('paired-temporal-reward-01/'+t).encode()).digest()


def prepare():
    source=ROOT/'cache/vlm-manifests/TRAIN.json';rows=read(source)['rows']
    archive=ROOT/'cache/recourse_native/train-1024/pairs.npz'
    with np.load(archive) as z:old=set(z['token_prev'])|set(z['token_next'])
    roles={r['source']:r['part'] for r in read(ROOT/'cache/opportunity/pilot-panel.json')['rows']}
    logs=defaultdict(list)
    for r in rows:
        if r['token'] not in old:logs[r['raw_path']].append(r)
    groups=defaultdict(list)
    for _,items in logs.items():
        items.sort(key=lambda r:r['frame_index'])
        blocks=[];block=[]
        for r in items:
            if block and (r['frame_index']!=block[-1]['frame_index']+1 or len(block)==12):
                if len(block)>=2:blocks.append(block)
                block=[]
            block.append(r)
        if len(block)>=2:blocks.append(block)
        for block in blocks:groups[roles[block[0]['session']]].append(block)
    selected=[];nblocks=0
    for part,count in [('fit',16384),('val',2048),('hold',4096)]:
        choices=sorted(groups[part],key=lambda b:key(b[0]['token']))
        first={}
        for block in choices:first.setdefault(block[0]['session'],block[0]['token'])
        required=set(first.values());ordered=[b for b in choices if b[0]['token'] in required]+[b for b in choices if b[0]['token'] not in required]
        left=count
        for b in ordered:
            if not left:break
            part_block=b[:left]
            for r in part_block:selected.append({'token':r['token'],'part':part,'session':r['session'],'log':r['log_name'],
                          'frame_index':r['frame_index'],'block':nblocks})
            nblocks+=1;left-=len(part_block)
        if left:raise ValueError(f'Insufficient recording coverage for {part}')
    if len(selected)!=22528 or len({r['token'] for r in selected})!=len(selected):raise ValueError('Incorrect TRAIN roster')
    spec=read(SPEC);primary=next(v for v in spec['policies'] if v['name']=='spatial_vlm-projected-ensemble')
    result={'scope':'Original TRAIN only, previous 1024-pair pilot endpoint tokens excluded. The 85k base VLA was already frozen.',
            'rows':selected,'segments':nblocks,'manifest':sha(source),'exclude':sha(archive),'model':primary,
            'frozen_specs':sha(SPEC),'harvested_sources':{k:len({r['session'] for r in selected if r['part']==k}) for k in ('fit','val','hold')}}
    BASE.mkdir(parents=True,exist_ok=True)
    if PANEL.exists() and read(PANEL)!=result:raise ValueError('Changed on-policy recording selection')
    if not PANEL.exists():atomic_json(PANEL,result)
    print(len(selected),nblocks,result['harvested_sources'],sha(PANEL))


if __name__=='__main__':prepare()
