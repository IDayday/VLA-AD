from base import *
from statistics import mean
import re

def evaluate(scores,baseline):
    safety=('no_at_fault_collisions','drivable_area_compliance')
    safe=all(scores[k][f]>=baseline[k][f] for k in baseline for f in safety)
    after=mean(s['score'] for s in scores.values())
    before=mean(s['score'] for s in baseline.values())
    high=sum(s['score']>=.7 for s in scores.values())
    return dict(accepted=safe and after>=.7 and after>before and high>=2,safe=safe,
                mean=after,baseline_mean=before,above70=high,scores=scores)

def sentences(text):
    return len([s for s in re.split(r'(?<=[.!?])\s+',text.strip()) if s])

def style(original_turn,changed):
    prev=original_turn['reasoning']; new=changed['reasoning']
    return {'original':prev,'corrected':new,'sentence_delta':sentences(new)-sentences(prev),
            'token_delta':len(changed['closed_assistant_token_ids'])-len(original_turn['closed_assistant_token_ids']),
            'same_anchor':original_turn['mrope_anchor']==changed['mrope_anchor']}
