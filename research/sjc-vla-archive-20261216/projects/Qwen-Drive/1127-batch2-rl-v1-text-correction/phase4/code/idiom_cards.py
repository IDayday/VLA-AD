"""Look up native-language maneuver constructions under comparable initial pace and navigation."""
from collections import defaultdict
import re
import numpy as np
from state import DATA,WORK3,read,write,original,case
from native_phrases import bin_of
FAMILIES={
    'slow_to_stop':r'^(?:decelerate to stop|stop behind|stop for)',
    'slow_following':r'^(?:slow down to follow|decelerate to follow|decelerate to maintain)',
    'reduce_or_yield':r'^(?:slow down for|decelerate for|yield to)',
    'nudge_left':r'^(?:nudge left|maintain speed and nudge left)',
    'nudge_right':r'^(?:nudge right|maintain speed and nudge right)',
    'hold_pace':r'^maintain speed(?:$| and follow| while)',
    'grow_pace':r'^accelerate gently(?:$| to follow| to proceed)',
    'continue_straight':r'^proceed straight',
    'turn_left':r'^turn left',
    'turn_right':r'^turn right'}
def main():
    native=read(DATA/'native-phrase-priors.json');r=read(DATA/'roster.json');A=read(DATA/'accepted-pairs.json')
    groups={g:[] for g in range(1,9)}
    for t,z in r.items():
        if t in A:continue
        e=read(WORK3/'evidence'/t/'ready.json');v=original(case(t));plan=np.asarray(v['native_trajectory'])
        ds=np.linalg.norm(np.diff(np.vstack((np.zeros((1,2)),plan[:3,:2])),axis=0),axis=1)*10;speed=float(np.median(ds));b=bin_of(speed);nav=str(e['input']['navigation'])
        candidates=[row for row in native['rows'] if row['initial_speed_bin']==b and row['nav'] in (nav,'*') and row['logs']>=5]
        table={}
        for family,reg in FAMILIES.items():
            vals=[i for i in candidates if re.match(reg,i['phrase'])];vals.sort(key=lambda x:(x['nav']!=nav,-x['logs'],-len(x['phrase'].split()),x['phrase']))
            options=[]
            for row in vals:
                if any(o['phrase']==row['phrase'] for o in options):continue
                options.append({k:row[k] for k in ('phrase','n','logs','nav','median_speed_change_mps','median_terminal_mps','fraction_terminal_below_0p2','median_heading_change_deg','example')})
                if len(options)>=2:break
            if options:table[family]=options
        write(DATA/'idiom-guides'/f'{t}.json',dict(token=t,original=e['reasoning'],initial_native_pace_mps=speed,input_ego_mps=float(np.linalg.norm(e['ego_velocity'][-1][:2])),
              nav=nav,families=table,selection_note='TRAIN native phrase associations, not proof of a causal instruction. Use only if its driving meaning is supported by this target.'))
        groups[z['group']].append(t)
    for g,ts in groups.items():
        ts.sort(key=lambda t:-r[t]['best_safe_mean'])
        write(DATA/'idiom-priority'/f'{g}.json',ts)
    print({g:len(v) for g,v in groups.items()},flush=True)
if __name__=='__main__':main()
