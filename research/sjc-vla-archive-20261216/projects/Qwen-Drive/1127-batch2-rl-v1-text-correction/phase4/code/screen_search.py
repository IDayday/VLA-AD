"""Select human-grounded natural action texts for speculative scoring and exact replay."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import time
from state import DATA,WORK3,read,write,submit,exclusive,inventory,current_requests,immutable_request
from guided_candidates import proposals

@lru_cache(maxsize=35000)
def fixed(path):return read(path)
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:16]
def valid_card(card):
    return isinstance(card.get('fact'),str) and isinstance(card.get('actions'),list) and card.get('evidence') and card.get('direction')
def acceptance_state():
    ledger=read(DATA/'ledger-state.json')
    audit=ledger.get('audit',{})
    done={s.split('/')[0] for s,d in ledger['runs'].items() if d['accepted'] and audit.get(s,{}).get('verdict')!='exclude'
          and audit.get(s,{}).get('execution_alignment') not in ('opposed','uncertain')}
    return done,ledger

def submitted(t):
    return inventory(t)[2] | {immutable_request(q)['proposal']['text'] for q in current_requests(t)}

def promote(folder,roster,done):
    if (folder/'promotion.json').exists() or not (folder/'screen-scores.json').exists():return
    cfg=read(folder/'batch.json');t=cfg['token'];ret=[];rejected=0
    if t not in done:
        card=read(DATA/'cards'/f'{t}.json'); s=read(folder/'screen-scores.json')['results']
        if valid_card(card) and cfg['fact']==card['fact']:
            current=submitted(t); current.update(roster[t]['historical_texts'])
            ordered=sorted(cfg['options'],key=lambda o:(not s[o['key']]['accepted'],not s[o['key']]['safe'],
                                                       -s[o['key']]['above70'],-s[o['key']]['mean'],abs(len(o['text'].split())-cfg['original_words'])))
            accepted=[o for o in ordered if s[o['key']]['accepted']]
            # The approximation has finite recall. Allow an informative near miss through as well.
            near=[o for o in ordered if not s[o['key']]['accepted'] and s[o['key']]['safe'] and
                  (s[o['key']]['mean']>cfg['parent_best']+.008 or (s[o['key']]['above70']>=2 and cfg['offline_m']<.18))]
            shortlist=accepted[:4]+near[:1]
            for o in shortlist:
                if o['text'] in current or o['action'] not in card['actions']:continue
                v=s[o['key']]
                dest=DATA/'screen-proposals'/t/f'{o["key"]}.json'
                prop={'token':t,'text':o['text'],'parent':str(folder),'evidence':card['evidence'],'strategy':card['direction'],
                      'method':'screen_ranked','construction':o['construction'],'approximate_mean':v['mean'],'approximate_high':v['above70']}
                write(dest,prop)
                try:ret.append(submit(t,dest));current.add(o['text'])
                except ValueError as err:
                    if 'duplicate' not in str(err) and 'target reached' not in str(err):raise
    write(folder/'promotion.json',{'official_requests':ret})

def main():
    roster=read(DATA/'roster.json')
    while True:
        roster=read(DATA/'roster.json')
        finished,ledger=acceptance_state()
        if (DATA/'target-reached').exists() or (DATA/'stop-screen-search').exists():break
        base=DATA/'screen/search';base.mkdir(parents=True,exist_ok=True)
        for q in base.glob('*/*/screen-scores.json'):
            promote(q.parent,roster,finished)
        queued=len(list((DATA/'screen-incoming').glob('search-*.json')))
        if queued<4:
            ranks=[]
            for f in (DATA/'cards').glob('*.json'):
                t=f.stem
                if t not in roster or t in finished:continue
                case_dir=base/t
                batches=list(case_dir.glob('*/batch.json'))
                if any(not p.with_name('screen-scores.json').exists() for p in batches):continue
                guide=DATA/'reference-tests'/f'{t}.json'
                v=fixed(guide).get('closest_tested_passing',{}) if guide.exists() else {}
                amplitude=v.get('mean_xy_displacement_m',8.)
                # Round-robin before exhausting a single case, with local controllability as the tie-breaker.
                ranks.append((len(batches),amplitude,t,batches))
            rank_index=0
            for _,amplitude,t,batches in sorted(ranks):
                if queued>=6:break
                card=read(DATA/'cards'/f'{t}.json')
                if not valid_card(card):continue
                signature=key(json.dumps(card,ensure_ascii=False,sort_keys=True))
                if (base/t/f'complete-{signature}').exists():continue
                requested=submitted(t);requested.update(roster[t]['historical_texts'])
                tested={x['text'] for p in batches for x in fixed(p)['options']}
                e=fixed(WORK3/'evidence'/t/'ready.json')
                original=e['reasoning']
                opts=proposals(card,e,original)
                pool=[x for x in opts if x['text'] not in requested|tested]
                if not pool:
                    (base/t).mkdir(exist_ok=True);(base/t/f'complete-{signature}').touch();continue
                # Cover alternative actions and evidence-driven causal forms in each batch.
                groups={}
                for o in pool:groups.setdefault(o['action_option'],[]).append(o)
                pool=[]
                while any(groups.values()):
                    for group in groups.values():
                        if group:pool.append(group.pop(0))
                batch=pool[:18]
                for x in batch:x.update(key=key(x['text']),action=card['actions'][x['action_option']])
                batch_id=key('|'.join(o['key'] for o in batch))
                fold=base/t/batch_id
                write(fold/'batch.json',{'token':t,'fact':card['fact'],'options':batch,'original_words':len(original.split()),
                      'offline_m':amplitude,'parent_best':roster[t]['best_safe_mean'],'author_card_sha':signature})
                stamp=(fold/'batch.json').stat().st_mtime_ns
                write(DATA/'screen-incoming'/f'search-{stamp:022d}-{t}-{batch_id}.json',str(fold))
                queued+=1
        time.sleep(12)
if __name__=='__main__':
    with exclusive(DATA/'screen-search.lock',wait=True):main()
