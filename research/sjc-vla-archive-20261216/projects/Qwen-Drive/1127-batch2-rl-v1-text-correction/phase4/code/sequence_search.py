"""Run action-first, concurrent and condition-bound plans from verified driver step descriptions."""
import math,sys,time,json,hashlib
from state import DATA,WORK3,read,write,submit,exclusive
from card_search import lower_initial
from screen_search import key,acceptance_state,submitted,fixed
from guided_candidates import history_statement
from pathlib import Path

def sentences(seq):
    now=seq.get('now',[]);keep=seq.get('maintain',[]);rel=seq.get('release','');fact=seq.get('fact','')
    if not all(isinstance(x,str) for x in [fact,rel]) or not isinstance(now,list) or not isinstance(keep,list):return []
    if not all(isinstance(x,str) and x.strip() for x in now+keep):return []
    def clean(v):return v.strip().rstrip('.')
    out={}
    stems={'Keep':'keeping','Stay':'staying','Leave':'leaving','Hold':'holding','Maintain':'maintaining','Follow':'following','Match':'matching',
           'Track':'tracking','Aim':'aiming','Give':'giving','Steer':'steering','Use':'using','Remain':'remaining','Avoid':'avoiding'}
    def add(i,mode,text):
        text=text.strip()
        if any(s in text for s in ['..','<','>']) or not 6<len(text)<620:return
        out.setdefault(text,dict(key=key(text),text=text,action_option=i,construction=mode))
    for i,n0 in enumerate(now):
        n=clean(n0); r=clean(rel); f=clean(fact)
        for j,m0 in enumerate(keep):
            m=clean(m0)
            if n.strip().lower()==m.strip().lower():continue
            # Source reviewers have verified now and maintain as simultaneous and compatible.
            conj=n+' and '+lower_initial(m)+'.'
            pair=n+'. '+m+'.'
            rev=m+'. '+n+'.'
            add(i,'paired_controls',pair)
            add(i,'concurrent_controls',conj)
            if r:
                add(i,'concurrent_controls_then_release',conj+' '+r+'.')
                add(i,'phased_controls_then_release',pair+' '+r+'.')
                add(i,'spatial_condition_then_action_and_release',rev+' '+r+'.')
            verb,_,rest=m.partition(' ')
            if verb in stems and ' and ' not in rest and ' then ' not in rest:
                short=n+', '+stems[verb]+' '+rest+'.'
                add(i,'primary_with_continuous_constraint',short)
                if r:add(i,'primary_constraint_and_release',short+' '+r+'.')
            if f:
                add(i,'observed_cause_and_concurrent_controls',f+'. '+conj)
                if r:add(i,'observed_cause_controls_and_release',f+'. '+conj+' '+r+'.')
            add(i,'spatial_condition_then_action',rev)
        if r:add(i,'first_action_then_release',n+'. '+r+'.')
    return list(out.values())

def promote(folder,roster,done):
    out=folder/'promotion.json'
    if out.exists() or not (folder/'screen-scores.json').exists():return
    cfg=fixed(folder/'batch.json');t=cfg['token']; text_paths=[]
    actual=read(DATA/'sequences'/f'{t}.json')
    if t not in done and key(json.dumps(actual,ensure_ascii=False,sort_keys=True))==cfg['sequence_sha']:
        scores=fixed(folder/'screen-scores.json')['results']
        order=sorted(cfg['options'],key=lambda o:(not scores[o['key']]['safe'],not scores[o['key']]['accepted'],-scores[o['key']]['above70'],-scores[o['key']]['mean']))
        existing=submitted(t)
        top=[o for o in order if scores[o['key']]['accepted']][:5]
        near=[o for o in order if not scores[o['key']]['accepted'] and scores[o['key']]['safe'] and (scores[o['key']]['mean']>cfg['prior_best']+.005 or scores[o['key']]['above70']>=2)]
        for o in top+near[:1]:
            if o['text'] in existing:continue
            p=DATA/'sequence-proposals'/t/f'{o["key"]}.json'
            write(p,dict(token=t,text=o['text'],strategy=o['construction'],evidence=actual['evidence'],parent=str(folder),method='sequence_screen'))
            try:text_paths.append(submit(t,p));existing.add(o['text'])
            except ValueError as exc:
                if 'duplicate' not in str(exc) and 'target reached' not in str(exc):raise
    write(out,{'official_requests':text_paths})

def run():
    roster=read(DATA/'roster.json');root=DATA/'screen/sequence';root.mkdir(parents=True,exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        roster=read(DATA/'roster.json')
        done,ledger=acceptance_state()
        for f in root.glob('*/*/screen-scores.json'):promote(f.parent,roster,done)
        live=len(list((DATA/'screen-incoming').glob('phase-*.json')))
        formal=len(list((DATA/'incoming').glob('*.json')))
        # Limit the formal and screening streams separately.
        files=list((DATA/'sequences').glob('*.json'))
        # Let each scene enter screening before a single large phrase family consumes multiple batches.
        files.sort(key=lambda f:(len(list((root/f.stem).glob('*/batch.json'))),f.stem))
        for f in files:
            if formal>240 and live>21:break
            seq=read(f);t=f.stem
            if t not in roster or t in done or not seq.get('evidence'):continue
            opts=sentences(seq)
            if not opts:continue
            src=key(json.dumps(seq,ensure_ascii=False,sort_keys=True))
            statefile=root/t/f'complete-{src}'
            if statefile.exists():continue
            existing=submitted(t);existing.update(roster[t]['historical_texts'])
            directfile=DATA/'sequence-direct'/t/f'{src}.json'
            if not directfile.exists() and formal<240:
                direct=next((o for o in opts if o['construction']=='concurrent_controls_then_release' and o['text'] not in existing),None)
                if not direct:direct=next((o for o in opts if o['text'] not in existing),None)
                if direct:
                    write(directfile,dict(token=t,text=direct['text'],strategy=direct['construction'],evidence=seq['evidence'],parent=str(f),method='sequence_direct'))
                    try:submit(t,directfile);existing.add(direct['text']);formal+=1
                    except ValueError as exc:
                        if 'duplicate' not in str(exc) and 'target reached' not in str(exc):raise
            if live>=21:continue
            previous={o['text'] for b in (root/t).glob('*/batch.json') for o in fixed(b)['options']}
            pool=[o for o in opts if o['text'] not in existing|previous]
            if not pool:
                statefile.parent.mkdir(parents=True,exist_ok=True);statefile.touch();continue
            # Interleave distinct primary actions before spending trials on presentation variants.
            groups={}
            for o in pool:groups.setdefault(o['action_option'],[]).append(o)
            bank=[]
            while any(groups.values()):
                for v in groups.values():
                    if v:bank.append(v.pop(0))
            batch=bank[:20]; code=key('|'.join(o['key'] for o in batch));dst=root/t/code
            write(dst/'batch.json',dict(token=t,sequence_sha=src,options=batch,prior_best=roster[t]['best_safe_mean']))
            write(DATA/'screen-incoming'/f'phase-{time.time_ns()}-{t}-{code}.json',str(dst));live+=1
        time.sleep(16)
if __name__=='__main__':
    with exclusive(DATA/'sequence-search.lock',wait=True):run()
