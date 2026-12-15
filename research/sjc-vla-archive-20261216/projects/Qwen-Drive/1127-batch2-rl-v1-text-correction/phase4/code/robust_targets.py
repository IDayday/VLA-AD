"""Expose physically distinct successful reference behaviors to the assigned scene reviewers."""
import time
from state import DATA,read,write,exclusive
from screen_search import fixed
def update():
    A=read(DATA/'accepted-pairs.json');r=read(DATA/'roster.json');out={g:[] for g in range(1,9)}
    for f in (DATA/'robust-behavior').glob('*.json'):
        t=f.stem
        if t in A:continue
        z=fixed(f);old=z['original_motion'];choices=[]
        for o in z['strategies']:
            d=o['result'];span=max(p['max_submitted_xy_change_m'] for p in o['probes'].values())
            if span<.05:continue
            choices.append(dict(speed_policy=o['speed_strategy'],target_side_m=o['lateral_target_m'],source_shape=o['source'],
                worst_stressed_PDMS=o['min_score'],tested_shift_m=span,delta_progress4m=round(d['distance4_m']-old['distance4_m'],2),
                delta_last_heading_deg=round((d['heading_deg_1_2_3_4s'][-1]-old['heading_deg_1_2_3_4s'][-1]+180)%360-180,2),result=d))
        if choices:
            dest=DATA/'robust-target'/f.name
            if not dest.exists() or 'source_shape' not in read(dest)['choices'][0]:write(dest,dict(token=t,original=old,choices=choices))
            different=len({x['speed_policy'] for x in choices})
            motion=max(abs(x['delta_progress4m']) for x in choices)
            out[r[t]['group']].append((-different,-min(motion,4),t))
    for g,values in out.items():write(DATA/'robust-priority'/f'{g}.json',[v[2] for v in sorted(values)])
    return sum(map(len,out.values()))
if __name__=='__main__':
    with exclusive(DATA/'robust-targets.lock',wait=True):
        while not (DATA/'target-reached').exists() and not (DATA/'end-robust-targets').exists():
            print(update(),flush=True);time.sleep(90)
