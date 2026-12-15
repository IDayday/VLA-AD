"""Search grounded action alternatives from independently authored visual case cards."""
import math
import re
import sys
import time
from pathlib import Path
from state import DATA,WORK3,read,write,submit,exclusive,current_requests,immutable_request
from state import inventory as scene_inventory

def lower_initial(s):
    # Preserve initialisms, proper names and first-person pronouns.
    word=s.split()[0]
    generic={'The','A','An','There','Traffic','Both','Parked','Several','Two','One','Oncoming','Cars','People',
             'Slow','Keep','Steer','Drive','Follow','Hold','Stop','Brake','Wait','Pass','Proceed','Take','Turn','Ease',
             'Maintain','Stay','Continue','Yield','Leave','Delay','Let','Give','Enter','Go','Straighten','Complete',
             'Move','Clear','Reduce','Approach','Allow','Finish','Start','Use','Begin','Avoid','Track','Remain',
             'Center','Decelerate','Accelerate','Match','Make','Carry','Roll','Bring','Watch','Aim','Nudge'}
    return s[:1].lower()+s[1:] if word in generic else s

def models(fact,action):
    fact=fact.strip().rstrip('.');action=action.strip().rstrip('.')
    if not fact or not action or not action[0].isalpha():return []
    # One action per alternative: merging strategies for the same scene can create contradictions.
    return [('action',action+'.'),('evidence_then_action',fact+'. '+action+'.'),
            ('action_because',action+' because '+lower_initial(fact)+'.'),
            ('evidence_so',fact+', so '+lower_initial(action)+'.')]

def valids(card):
    fact=card.get('fact')
    actions=card.get('actions')
    if not isinstance(fact,str) or not isinstance(actions,list) or not card.get('evidence') or not card.get('direction'):return []
    result=[]
    for i,act in enumerate(actions):
        if not isinstance(act,str):continue
        for name,txt in models(fact,act):
            if len(txt)>620 or '<' in txt or '>' in txt:continue
            # A two-sentence causal pair remains grammatical even if the driving plan itself has multiple clauses.
            if name in ('action_because','evidence_so') and (len(re.findall(r'[.!?](?=\s|$)',act))>1 or len(re.findall(r'[.!?](?=\s|$)',fact))>1 or ' because ' in act.lower() or ' because ' in fact.lower() or ';' in fact or act.startswith(('If ','When ','Once ','Before ','After ','As '))):continue
            result.append((i,name,txt))
    return result

def advance():
    roster=read(DATA/'roster.json')
    live=read(DATA/'ledger-state.json') if (DATA/'ledger-state.json').exists() else {'runs':{},'audit':{}}
    audit=live.get('audit',{})
    done={k.split('/')[0] for k,v in live['runs'].items()
          if v['accepted'] and audit.get(k,{}).get('verdict')!='exclude' and audit.get(k,{}).get('execution_alignment') not in ('opposed','uncertain')}
    queue_len=sum(1 for _ in (DATA/'incoming').glob('*.json'))
    room=min(65,max(0,185-queue_len))
    if not room:return
    inventory=[]
    for f in (DATA/'cards').glob('*.json'):
        t=f.stem
        if t in done or t not in roster:continue
        card=read(f)
        if card.get('token')!=t:continue
        prior_dir=WORK3/'jobs'/t
        case_dir=DATA/'jobs'/t
        scored=0;attempted=set(roster[t]['historical_texts']); variants={};active=0
        for file in current_requests(t):
            req=immutable_request(file);attempted.add(req['proposal']['text'])
            dec=live['runs'].get(f'{t}/{file.parent.name}')
            if dec is None:active+=1
            if req['proposal'].get('method')=='case_card':
                scored+=1
                idx=req['proposal'].get('action_option')
                if dec and dec['safe']:variants[idx]=max(variants.get(idx,0), dec['mean'])
        if active>0:continue
        attempted.update(scene_inventory(t)[2])
        choices=[(i,name,txt) for i,name,txt in valids(card) if txt not in attempted]
        if not choices:continue
        # Sample new action categories first, then compare grounded causal or direct constructions.
        order={'action':0,'evidence_then_action':1,'action_because':2,'evidence_so':3}
        choices.sort(key=lambda x:(order[x[1]],-variants.get(x[0],0),x[0]))
        i,mode,txt=choices[0]
        guide=DATA/'reference-tests'/f'{t}.json'
        v=read(guide) if guide.exists() else {}
        delta=v.get('closest_tested_passing',{}).get('mean_xy_displacement_m',20.)
        inventory.append((scored,delta,-roster[t]['best_safe_mean'],t,mode,i,txt,card))
    for _,delta,_,t,mode,idx,txt,card in sorted(inventory,key=lambda r:r[:4])[:room]:
        dest=DATA/'card-proposals'/t/f'{idx}-{mode}.json'
        prop=dict(token=t,text=txt,parent=str(DATA/'cards'/f'{t}.json'),evidence=card['evidence'],
                  strategy=card['direction'],method='case_card',action_option=idx,construction=mode,
                  closest_measured_offline_change_m=delta if delta<20 else None)
        write(dest,prop)
        try:submit(t,dest)
        except ValueError as e:
            if not ('duplicate' in str(e) or 'ceiling' in str(e) or 'target reached' in str(e)):raise

if __name__=='__main__':
    with exclusive(DATA/'card-search.lock',wait=True):
        while not (DATA/'target-reached').exists() and not (DATA/'stop-card-search').exists():
            advance()
            if '--watch' not in sys.argv:break
            time.sleep(14)
