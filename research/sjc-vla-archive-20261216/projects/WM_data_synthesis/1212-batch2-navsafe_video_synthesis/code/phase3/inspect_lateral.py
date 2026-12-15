from common import *
from planner import *
from geometry import Scene
from collections import defaultdict
from itertools import islice
from functools import lru_cache
import geometry
geometry.road_map=lru_cache(4)(geometry.road_map.__wrapped__)
def main():
    cues=Counter(); reasons=Counter(); samples=[]
    for case in sorted(islice(lines(ROOT/'edits/I-3.jsonl'),110),key=lambda r:r['log']):
        h=Host(Scene(case['log'],case['index']))
        adj=list(adjacent(h))
        cues['n']+=1
        if not adj:continue
        cues['adj']+=1
        line,L=fit_route(h)
        opts=list(lateral_options(h,case,line,L))
        kin=[o for o in opts if check_kinematics(o[1],h)]
        if not kin:continue
        cues['kin']+=1
        env=scenario(h,case);sig=signals(h,case)
        types=set()
        for name,poses,info in kin:
            err,margin=replay(h,case,env,sig,poses,info)
            reason=name.split('_')[0]+'.'+str(err)
            types.add(reason);reasons[reason]+=1
            if not err and len(samples)<6:samples.append((case['sample_id'],name,round(margin,2)))
        cues.update(types)
    print(cues,reasons,samples)
if __name__=='__main__':main()
