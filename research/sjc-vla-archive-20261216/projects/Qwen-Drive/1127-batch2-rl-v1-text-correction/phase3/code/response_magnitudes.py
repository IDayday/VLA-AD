"""Compare paired 4-second trajectory changes across text and across original noise seeds."""
import itertools
import math
from statistics import mean, median
from base import WORK3, SEEDS, read, write

ROOT = WORK3 / 'followup'
KEYS = [str(seed) for seed in SEEDS]

def displacement(first, second):
    assert len(first)==len(second)==41
    return mean(math.hypot(first[i][0]-second[i][0],first[i][1]-second[i][1]) for i in range(5,41,5))

def aggregate(records):
    return {
        'scenes':len(records),
        'median_text_m':median(r['text_m'] for r in records),
        'median_noise_m':median(r['noise_m'] for r in records),
        'noise_exceeds_typical_text':sum(r['noise_m']>r['text_m'] for r in records),
        'noise_exceeds_every_tested_scene_median':sum(r['noise_m']>r['largest_text_m'] for r in records),
    }

def main():
    summary = read(ROOT/'before/acceptance.json')
    follow={r['token'] for f in ('assignments.json','object-assignments.json') if (ROOT/f).exists()
            for g in read(ROOT/f).values() for r in g}
    data={}
    for row in summary['rows']:
        if row['label'] not in ('A1','A2'):continue
        t=row['token']
        evidence=read(WORK3/'evidence'/t/'ready.json')
        baselines={k:evidence['trajectories'][k]['simulated_poses'] for k in KEYS}
        changes=[]
        for p in (WORK3/'jobs'/t).glob('*/scoring.json'):
            if t in follow and 26<=int(p.parent.name)<=32:continue
            sims=read(p)
            changes.append(median(displacement(baselines[k],sims[k]['simulated_poses']) for k in KEYS))
        assert len(changes)==row['new_attempts'],(t,len(changes),row['new_attempts'])
        data[t]=dict(accepted=row['accepted'],prior_texts=len(changes),text_m=median(changes),largest_text_m=max(changes),
                     noise_m=median(displacement(baselines[k],baselines[j]) for k,j in itertools.combinations(KEYS,2)))
    result={k:aggregate([r for r in data.values() if flag is None or r['accepted']==flag])
            for k,flag in [('all',None),('accepted',True),('unresolved',False)]}
    write(ROOT/'response-magnitudes.json',dict(time_points_s=[i/2 for i in range(1,9)],groups=result,by_scene=data))
    print(result)
if __name__=='__main__':main()
