"""Build scene-level acceptance and choose reproducible, style-matched text pairs."""
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median
import re
from criteria import *

def changes(option):
    s=option['style']
    a=re.findall(r"\w+|[^\w\s]",s['original'].lower())
    b=re.findall(r"\w+|[^\w\s]",s['corrected'].lower())
    edit=1-SequenceMatcher(None,a,b,autojunk=False).ratio()
    return (abs(s['sentence_delta']),abs(s['token_delta']),edit,-option['mean'])

def allowed_review_option(candidate, review):
    excluded=review.get('excluded',[]) or []
    if isinstance(excluded,(str,int)):excluded=[excluded]
    directory=Path(candidate['path'])
    names={str(directory),candidate['style']['corrected']}
    if candidate['format']=='v3':
        names.add(directory.name)
        names.add(str(int(directory.name)))
    return not any(str(x) in names for x in excluded)

def select(t,review,history,strict=False):
    path=WORK3/'jobs'/t
    candidates=list(history.get(t,{}).get('options',[]))
    new=0;pending=0; errors=[]
    for p in sorted(path.glob('*/request.json')):
        dpath=p.with_name('decision.json')
        if not dpath.is_file():
            pending+=1
            if p.with_name('error.json').is_file():errors.append(str(p.parent))
            continue
        d=read(dpath)
        candidates.append({'path':str(p.parent),'format':'v3',**d})
        new+=1
    passes=[c for c in candidates if c['accepted'] and allowed_review_option(c,review)]
    pick=min(passes,key=changes) if passes and review['label'] in ('A1','A2') else None
    if pick and strict:
        d=Path(pick['path']); c=case(t); texts=[]; frozen={}
        combined=read(d/'inference.json')['runs'] if pick['format']!='v1' else None
        metrics=(read(d/'scoring.json') if pick['format']=='v3' else read(d/'score.json')['runs'] if pick['format']=='v2' else None)
        for seed in SEEDS:
            k=str(seed);o=original(c,seed)
            s=combined[k] if combined else read(d/f'{seed}.inference.json')
            m=metrics[k]['metrics'] if metrics else read(d/f'{seed}.score.json')['metrics']
            frozen[k]=m
            assert all(o[n]==s[n] for n in ('expert_noise_sha256','processed_input_sha256','turn_ending_token_ids'))
            assert s['assistant_text']!=o['assistant_text'] and s['action_seed']==seed
            assert s['submitted_trajectory']==s['native_trajectory'][4:40:5]
            texts.append((s['assistant_text'],s['closed_assistant_token_ids']))
        assert texts[0]==texts[1]==texts[2]
        check=evaluate(frozen,c['scores']);assert check['accepted'] and abs(check['mean']-pick['mean'])<1e-12
    return pick,candidates,new,pending,errors

def summarize(publish=False):
    history=read(WORK3/'history.json');pop=set(read(WORK3/'population.json')['tokens'])
    rows=[];pairs={}; errors=[]; reference_counts=Counter(); counts=Counter()
    for i in range(1,9):
        assigned=read(WORK3/'assignments'/f'{i}.json')
        for t in assigned:
            path=WORK3/'reviews'/str(i)/f'{t}.json'
            for audit in ('specialist','spot-final'):
                rev=WORK3/'audit'/audit/f'{t}.json'
                if rev.is_file(): path=rev
            followup=WORK3/'followup'/'final'/f'{t}.json'
            if followup.is_file() and (WORK3/'followup/summary.json').is_file():
                path=followup
            if not path.exists():continue
            row=read(path);label=row.get('label')
            if label not in ('A1','A2','B','C','D') or row.get('token')!=t or not row.get('evidence'):
                errors.append((t,'incomplete review'));continue
            pick,candidates,new,pending,errs=select(t,row,history,strict=publish)
            errors+=errs
            old=t in history
            outputs=[c for c in candidates if c.get('format')=='v3']
            best=max([c['mean'] for c in candidates if c['safe']]+[0])
            counts['new_scored']+=new;counts['pending']+=pending
            is_a=label in ('A1','A2')
            if is_a and not pick and not pending and not outputs and not candidates:counts['no_action']+=1
            if is_a and publish and not pick and (not candidates or not row.get('stop_reason')):
                errors.append((t,'A missing tested candidates or individual stop reason'))
            if pick:
                src=case(t)
                pairs[t]={'label':label,'baseline':src['predictions'],'baseline_scores':src['scores'],
                    'chosen':{k:pick[k] for k in ('path','format','mean','scores','style')},'review':str(path),
                    'n_passing':sum(c['accepted'] and allowed_review_option(c,row) for c in candidates),
                    'three_seeds_70':all(v['score']>=.7 for v in pick['scores'].values()),
                    'matched_for_intervention':pick['style']['token_delta']==pick['style']['sentence_delta']==0 and pick['style']['same_anchor']}
            rows.append({'token':t,'group':i,'old':old,'label':label,'accepted':bool(pick),'new_attempts':new,
                         'pending':pending,'evidence':str(path),'best_safe_mean':best})
            if publish:
                e=WORK3/'evidence'/t
                v=read(e/'ready.json')['training_references']
                key=next((k for k,x in v.items() if x['metrics']['score']>=.7 and min(x['metrics'][z] for z in ('no_at_fault_collisions','drivable_area_compliance'))==1),None)
                extra=e/'supplemental-reference.json'
                if key is None and extra.is_file() and read(extra)['selected']:key='local_search'
                reference_counts[key or 'unavailable']+=1
    labels=Counter(r['label'] for r in rows)
    status=dict(covered=len(rows),population=len(pop),labels=labels,accepted=len(pairs),counts=counts,errors=errors)
    if publish:
        assert len(rows)==len(pop)==len({r['token'] for r in rows}) and set(r['token'] for r in rows)==pop
        assert not errors and counts['pending']==counts['no_action']==0,(errors,counts)
        write(WORK3/'accepted-pairs.json',pairs)
        write(WORK3/'acceptance.json',dict(status='accepted',**status,references=reference_counts,rows=rows))
    return status
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true')
    print(summarize(parser.parse_args().publish))
