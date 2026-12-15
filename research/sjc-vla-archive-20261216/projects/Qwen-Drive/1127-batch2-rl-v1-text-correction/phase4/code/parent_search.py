"""Apply author-verified local edits to a two-seed parent without altering its other instructions."""
from itertools import product
from pathlib import Path
import json,time
from state import DATA,WORK3,read,write,submit,exclusive
from screen_search import key,acceptance_state

def expand(src):
    p=Path(src['parent']);d=read(p/'decision.json');old=src['parent_text'];failed=str(src['failed_seed'])
    assert d['safe'] and not d['accepted'] and d['above70']>=2 and d['scores'][failed]['score']<.7
    assert d['style']['corrected']==old
    slots=[]
    for edit in src['edits']:
        target=edit['find'];opts=edit['alternatives'];assert target and old.count(target)==1 and edit.get('expected') and 1<=len(opts)<=4
        i=old.index(target);assert all(isinstance(s,str) and s.strip() and s!=target and not any(c in s for c in ('<','>','\n')) for s in opts)
        slots.append((i,i+len(target),opts,edit['expected']))
    slots.sort();assert 1<=len(slots)<=3 and all(slots[i][1]<=slots[i+1][0] for i in range(len(slots)-1))
    result=[]
    for vals in product(*[[None]+sl[2] for sl in slots]):
        changed=sum(v is not None for v in vals)
        if changed==0 or (changed>1 and not src.get('allow_combinations',False)):continue
        out=old;checks=[]
        for (i,j,opts,expected),value in reversed(list(zip(slots,vals))):
            if value is not None:out=out[:i]+value+out[j:];checks.append(dict(start=i,end=j,replacement=value,expected=expected))
        if not 3<len(out.split())<80 or out!=out.strip():continue
        result.append(dict(text=out,key=key(out),edits=checks,construction='repair_the_remaining_noise'))
    result.sort(key=lambda x:(len(x['edits']),abs(len(x['text'])-len(old))))
    return result
def official(t,s,o):
    p=DATA/'parent-proposals'/t/f'{o["key"]}.json'
    write(p,dict(token=t,text=o['text'],method='remaining_seed_edit',parent=s['parent'],evidence=s['evidence'],
                 strategy=' / '.join(v['expected'] for v in o['edits']),edits=o['edits'],target_noise=s['failed_seed']))
    try:return submit(t,p)
    except ValueError as e:
        if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
        return str(e)
def main():
    root=DATA/'screen/parent-edit';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,_=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
        for f in (DATA/'parent-edits').glob('*/*.json'):
            s=read(f);t=s['token'];assert f.parent.name==t
            if t in done:continue
            stamp=key(json.dumps(s,sort_keys=True,ensure_ascii=False));d=root/t/stamp
            if (d/'dispatch.json').exists():continue
            try:opts=expand(s)
            except (AssertionError,KeyError,TypeError,ValueError) as ex:
                write(d/'dispatch.json',{'status':'invalid_edit_card','error':str(ex),'source':str(f)});continue
            if not opts:write(d/'dispatch.json',{'status':'empty'});continue
            direct=opts if len(opts)<=3 else opts[:2];sent=[official(t,s,o) for o in direct]
            left=opts[len(direct):]
            if left:
                write(d/'batch.json',{'token':t,'options':left,'source':str(f),'source_hash':stamp})
                (d/'native-tree').touch();write(DATA/'screen-incoming'/f'parentedit-{time.time_ns()}-{t}.json',str(d))
            write(d/'dispatch.json',{'status':'submitted','direct':sent,'to_screen':len(left),'source':str(f)})
        for f in root.glob('*/*/screen-scores.json'):
            d=f.parent;end=d/'promotion.json'
            if end.exists():continue
            cfg=read(d/'batch.json');s=read(Path(cfg['source']));t=s['token'];r=read(f)['results'];sent=[]
            if t not in done and key(json.dumps(s,sort_keys=True,ensure_ascii=False))==cfg['source_hash']:
                for o in [x for x in cfg['options'] if r[x['key']]['accepted']][:3]:sent.append(official(t,s,o))
            write(end,{'official_requests':sent})
        time.sleep(14)
if __name__=='__main__':
    with exclusive(DATA/'parent-search.lock',wait=True):main()
