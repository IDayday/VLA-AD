"""Rank nearby real successful original rationales using local path and action compatibility."""
import numpy as np
from pathlib import Path
from state import DATA,WORK3,read,write,case,MAIN_SEED
from reference_feedback import reference_for
from screen_search import acceptance_state
def main():
    roster=read(DATA/'roster.json');done,_=acceptance_state();cert=read(DATA/'accepted-pairs.json')
    out={str(i):[] for i in range(1,9)}
    for t,r in roster.items():
        f=DATA/'native-neighbors'/f'{t}.json'
        if not f.exists() or t in done or t in cert:continue
        source=read(f);opts=source['native_options']
        if not opts:continue
        ev=read(WORK3/'evidence'/t/'ready.json');_,ref=reference_for(ev)
        if ref is None:continue
        base=np.array(ev['trajectories'][str(MAIN_SEED)]['submitted_trajectory'])[1::2,:2];target=np.array(ref['submitted'])[1::2,:2]
        delta=target-base; ranks=[]
        for o in opts:
            response=np.array(o['xy_at_1_2_3_4s'])-base
            n=np.linalg.norm(response)*np.linalg.norm(delta)
            cos=float((delta*response).sum()/n) if n>1e-6 else 0
            dist=np.linalg.norm(target-np.array(o['xy_at_1_2_3_4s']),axis=1).mean()
            ago=abs(o['frame_gap'])
            score=.55*np.exp(-ago/8)+.25*(cos+1)/2+.20*np.exp(-dist/2)
            ranks.append(dict(source=o['token'],text=o['text'],frame_gap=o['frame_gap'],geometry_cosine=round(cos,3),geometry_error_m=round(float(dist),3),rank=round(float(score),3)))
        ranks.sort(key=lambda v:-v['rank'])
        out[str(r['group'])].append({'token':t,'original':source['original'],'options':ranks[:4]})
    for g,rows in out.items():
        rows.sort(key=lambda r:-r['options'][0]['rank'])
        write(DATA/'native-review'/f'{g}.json',rows)
    print({g:len(q) for g,q in out.items()})
if __name__=='__main__':main()
