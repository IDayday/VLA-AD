"""Explore native on-image driving decisions, including unforced text and short, verified action starters."""
from collections import Counter
from pathlib import Path
import re,time
from state import DATA,WORK3,read,write,submit,exclusive
from screen_search import acceptance_state,key
from visual_search import build
def make(t):
    shared=build(t)
    if not shared:return None
    options=[];facts=shared['fact'];evidence=shared['source_evidence'];seen=set()
    base=DATA/'cards'/f'{t}.json';cd=read(base) if base.exists() else {}
    for src,rows in [(base,cd.get('actions') or [])]:
        if isinstance(rows,list):
            for v in rows:
                if isinstance(v,str):options.append((v,src,cd.get('evidence')))
    for a in shared['branches']:options.append((a['action'],Path(a['source']),a['source_evidence']))
    robust_folder=DATA/'robust-language'/t
    for f in robust_folder.glob('*.json'):
        z=read(f)
        if z.get('text') and z.get('evidence'):options.insert(0,(z['text'],f,z['evidence']))
    veto=DATA/'veto'/f'{t}.json'
    if veto.exists():
        z=read(veto)
        for v in z['options']:options.append((v['act'],veto,z['evidence']))
    combined=' '.join(v[0] for v in options)
    opts=[{'fragment':'','action':combined,'source':str(base),'source_evidence':evidence}]
    for action,p,proof in options:
        if not proof:continue
        # Give the scene model the maneuver category, rather than the teacher sentence or its objects.
        m=re.match(r'^(Slow down|Ease off|Hold back|Come to a stop|Stay stopped|Steer|Brake|Wait|Stop|Yield|Slow|Ease|Hold|Continue|Maintain|Nudge|Follow|Keep|Stay|Creep|Enter|Take|Roll|Move|Pause|Proceed|Turn|Steady|Track|Give|Leave|Delay|Allow|Bring|Reduce|Begin|Start|Coast|Let|Pass|Approach|Guide|Align|Avoid|Straighten|Accelerate)\b',action)
        if not m:continue
        fragment=m.group(0)
        if fragment.lower() in seen:continue
        seen.add(fragment.lower());opts.append(dict(fragment=fragment,action=action,source=str(p),source_evidence=proof))
        if len(opts)>=7:break
    if len(opts)<2:return None
    return dict(token=t,fact=facts,branches=opts,source_evidence=evidence,original_input='unaltered image, ego, navigation and prompt; native assistant preamble')
def promote(p,done):
    end=p/'promotion.json'
    if end.exists():return
    b=read(p/'batch.json');cfg=read(p/'writer.json');t=cfg['token'];res=read(p/'screen-scores.json')['results'];ans=[]
    if t not in done:
        for o in [u for u in b['options'] if res[u['key']]['accepted']][:4]:
            choice=cfg['branches'][o['branch']];f=DATA/'native-action-proposals'/t/f'{o["key"]}.json'
            write(f,{'token':t,'text':o['text'],'method':'native_image_action_search','strategy':'用原场景相机、历史和导航生成分布内校正决策，检验可见约束与实际行动。','parent':str(p),
                     'evidence':choice['source_evidence'],'sampling_action_starter':choice['fragment'],'scene_author_source':choice['source']})
            try:ans.append(submit(t,f))
            except ValueError as e:
                if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
    write(end,{'official_requests':ans,'generated_texts':len(b['options']),'hits':sum(x['accepted'] for x in res.values())})
def main():
    root=DATA/'screen/native-actions';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,l=acceptance_state();done.update(read(DATA/'accepted-pairs.json'));r=read(DATA/'roster.json')
        for f in root.glob('*/screen-scores.json'):promote(f.parent,done)
        jobfiles=list(root.glob('*/writer.json'));budget=read(DATA/'native-action-budget.json')['scenes']
        queued=len(list((DATA/'screen-incoming').glob('nativeaction-*.json')))
        if len(jobfiles)<budget and queued<4:
            num=Counter(r[f.parent.name]['group'] for f in jobfiles);best={}
            for k,v in l['runs'].items():
                t=k.split('/')[0]
                if v['safe'] and t not in done and not (root/t/'writer.json').exists():best[t]=max(v['mean'],best.get(t,0.))
            for t in sorted(best,key=lambda s:(num[r[s]['group']],-best[s],s)):
                p=root/t
                if (p/'skip').exists():continue
                cfg=make(t)
                if not cfg:p.mkdir(exist_ok=True);(p/'skip').touch();continue
                write(p/'writer.json',cfg);write(p/'batch.json',dict(token=t,options=[]));(p/'visual-writer').touch()
                write(DATA/'screen-incoming'/f'nativeaction-{time.time_ns()}-{t}.json',str(p));queued+=1
                if queued>=6 or len(jobfiles)+queued>=budget:break
        time.sleep(15)
if __name__=='__main__':
    with exclusive(DATA/'native-actions.lock',wait=True):main()
