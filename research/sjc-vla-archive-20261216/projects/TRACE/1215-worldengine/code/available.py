"""Attach actual official split, rollout length, and pack-to-reconstruction coverage."""
import re,json,hashlib
from catalog import NAV, ROOT

def classify(index):
    source=NAV/'training/default_train_val_test_log_split.yaml'
    text=source.read_text()
    tr,val=text.split('val_logs:')
    train_ids,val_ids=[set(re.findall(r'2021[.0-9]+_veh-\d+_\d+_\d+',s)) for s in (tr,val.split('test_logs:')[0])]
    assert not train_ids&val_ids
    counts=dict(train=0,val=0,test=0)
    for split,rows in index.items():
        cfg=json.loads((ROOT/f'receipts/{split}-configs.json').read_text())
        for token,row in rows.items():
            log=cfg[row['unit']]['log']
            group='test' if split=='navtest' else 'train' if log in train_ids else 'val' if log in val_ids else None
            if not group:raise ValueError('Unknown split for '+log)
            assert row['length']>=12 and len(row['cameras'])==8 and row['name']==log+'-'+token
            row.update(official_split=group,max_steps=row['length']-4)
            counts[group]+=1
    return dict(counts=counts,split_source=source.name,split_sha256=hashlib.sha256(source.read_bytes()).hexdigest())

def packs_for(index):
    packs={}
    for p in sorted((ROOT/'receipts/packs').glob('*.json')):
        pack=json.loads(p.read_text())
        split='navtest_failures' if p.stem=='original--navtest_failures' else 'navtrain'
        ids=[]
        for key,detail in pack['ids'].items():
            if split=='navtest_failures' or (detail['anchor'] in index['navtrain'] and
                                           index['navtrain'][detail['anchor']]['unit']==detail['asset']):
                ids.append(key)
        packs[p.stem]=dict(path=pack['source'],split=split,total=pack['count'],available=len(ids),ids=sorted(ids))
    assert len(packs)==8 and packs['original--navtest_failures']['available']==288
    return packs
