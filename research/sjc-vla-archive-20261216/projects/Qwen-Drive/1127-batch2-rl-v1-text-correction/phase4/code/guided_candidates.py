"""Compose candidate rationales from case-specific verified observations and driver actions."""
import re, math
from difflib import SequenceMatcher
from pathlib import Path
from state import DATA,WORK3,read
from card_search import lower_initial,valids
from shorten import variants

DRIVING=re.compile(r'\b(brak\w*|slow\w*|deceler\w*|acceler\w*|speed|stop\w*|wait|pace|creep|ease off|pull away|move off)\b',re.I)
STEERING=re.compile(r'\b(straight\w*|bend|turn\w*|curv\w*|steer\w*|center\w*|centr\w*|lane|median|curb)\b',re.I)

def history_statement(e,act):
    # All values in this English sentence derive exclusively from the model's visible ego history.
    last=e['ego_velocity'][-1]; past=e['ego_velocity'][0]
    v=math.hypot(*last[:2]); b=math.hypot(*past[:2])
    if DRIVING.search(act):
        if v<.05:return 'The vehicle is stationary'
        if v<.5:return 'The vehicle is nearly stopped'
        if v-b>1 and v>1:return 'The vehicle has been gaining speed'
        if b-v>1 and v>.8:return 'The vehicle has slowed but is still moving'
        if v>=2:return f'The vehicle is moving at about {int(v+.5)} m/s'
        return 'The vehicle is moving slowly'
    h=e['ego_history']; heading=h[-1][2]-h[0][2]; yaw=math.atan2(math.sin(heading),math.cos(heading))
    if STEERING.search(act) and abs(yaw)>.095 and v>1:
        return 'The vehicle has been turning '+('left' if yaw>0 else 'right')
    return None

def proposals(card,e,original_text):
    fact=card['fact'].strip().rstrip('.')
    out={}
    def push(method,idx,text):
        if original_text==text or not 3<len(text)<=580 or any(ch in text for ch in '<>'):return
        if re.search(r'\b(\w+)\s+\1\b',text,re.I) or text in out:return
        out[text]={'text':text,'action_option':idx,'construction':method}
    for i,mode,txt in valids(card):push(mode,i,txt)
    for i,action in enumerate(card['actions']):
        action=action.strip().rstrip('.')
        # Prefer closely related natural driving phrases; never change a turn direction or add an unobserved actor.
        equivalent=[s for s in variants(action) if not re.search(r'\b(the the|side side|ahead ahead)\b',s,re.I)]
        equivalent.sort(key=lambda s:(abs(len(s.split())-len(original_text.split())),-SequenceMatcher(None,s,action).ratio(),s))
        for alt in equivalent[:2]:
            push('near_original_action_wording',i,alt+'.')
            if fact:push('visible_fact_and_action_wording',i,fact+'. '+alt+'.')
        if fact:
            push('action_then_visible_reason',i,action+'. '+fact+'.')
        h=history_statement(e,action)
        if h:
            push('motion_then_action',i,h+'. '+action+'.')
            push('cause_motion_action',i,fact+'. '+h+', so '+lower_initial(action)+'.')
        if ', then ' in action and action.count(', then ')==1:
            first,second=action.split(', then ')
            push('explicit_phases',i,first+'. Then '+second+'.')
            push('visible_reason_explicit_phases',i,fact+'. '+first+'. Then '+second+'.')
    return list(out.values())
