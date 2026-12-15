"""Prioritize ambiguous evidence without using any review label to choose a production action."""
import math
from statistics import median
from collections import Counter
from cohort import WORK, REC, TASK, read, lines, save, digest, stable

MOTION={'C-2','C-5','V-2','C-7','R-2','C-8'}
CROSS={'C-2','C-5','V-2'}
VULNERABLE={'R-1','R-2','R-3','R-4'}


def expected_pose(actor):
    if actor['motion']!='waypoints':
        return 'static'
    x,y,angle=min(actor['waypoints'],key=lambda p:abs(p[0]))[1:4]
    rel=angle-math.atan2(y,x)
    if abs(math.cos(rel))>.72:
        return 'rear' if math.cos(rel)>0 else 'front'
    return 'left' if math.sin(rel)>0 else 'right'


def signals(case,pixels,vision,label):
    actors=[]
    for a,p,v,actor in zip(case['actors'],pixels['actors'],vision['actors'],label['actors'],strict=True):
        assert a['track']==p['track']==v['track']==actor['id']
        primary=[x for x in p['evidence'] if x['primary']]
        changes=[x['fraction'] for x in primary]
        bottom=median(x['bottom'] for x in primary)
        jumps=[math.dist(x['center'],y['center']) for x,y in zip(primary,primary[1:])
               if x['camera']==y['camera'] and x['center'] and y['center']]
        flags=[]
        if sum(x['fraction']>=.14 and x['independent']>=.4 for x in primary)<2:
            flags.append('sparse')
        if bottom<.18:
            flags.append('low_base_change')
        if min(v['temporal'])<.55 or max(jumps,default=0)>.27:
            flags.append('unstable')
        if v['paired'] and median(v['paired'])<.43:
            flags.append('views')
        if v['margin']<-.8:
            flags.append('disagreement')
        if v['margin']<-2 and a['top']!=a['expected']:
            flags.append('mismatch')
        if median(v['similarity_raw'])>.89 and median(changes)<.45:
            flags.append('weak_edit')
        pose=expected_pose(actor)
        front=median(v['frontal'])
        if (a['expected'] in ('bicycle','vehicle') and
                ((pose=='rear' and front>.45) or (pose=='front' and front<-.45))):
            flags.append('orientation')
        actors.append(dict(track=a['track'],pose=pose,flags=flags,front=round(front,3),
            margin=round(v['margin'],3),new_top=v['top'],new_expected=v['expected'],
            min_temporal=round(min(v['temporal']),3),cross=round(median(v['paired']),3) if v['paired'] else None,
            changed=round(median(changes),3),bottom=round(bottom,3),jump=round(max(jumps,default=0),3)))
    return actors


def screen(row,signals):
    flags={f for a in signals for f in a['flags']}
    cat=row['category']
    if 'sparse' in flags and flags & {'weak_edit','mismatch','low_base_change'}:
        return 'ISOLATE','insufficient_visible_change'
    if 'mismatch' in flags and row['stratum']=='HOLD_other':
        return 'ISOLATE','class_conflict'
    if cat in MOTION:
        return 'CHECK','motion'
    if row['stratum']=='HOLD_other':
        return 'CHECK','strong_alert'
    if flags & {'sparse','unstable','views','weak_edit','low_base_change','orientation','mismatch'}:
        return 'CHECK','appearance'
    if cat=='V-8':
        return 'CHECK','symbol'
    if row['stratum'].endswith('barrier_cone'):
        if cat=='I-2' and all(a['margin']>=1.7 and a['min_temporal']>.64 for a in signals):
            return 'RETAIN','construction_supported'
        return 'CHECK','workzone'
    if row['stratum']=='REVIEW_gain_only' and all(a['margin']>=.4 for a in signals):
        return 'RETAIN','recovered_gain'
    if row['status']!='NO_ALERT':
        return 'CHECK','class'
    if 'disagreement' in flags or (cat in VULNERABLE and min(a['margin'] for a in signals)<.65):
        return 'CHECK','weak_class'
    return 'RETAIN','supported'


def build():
    rows=lines(WORK/'cohort.jsonl')
    for name in ('pixels','feat-smoke','feat-out'):
        assert digest(WORK/(name+'.jsonl'))==read(REC/(name+'.json'))['sha256']
    pixels=lines(WORK/'pixels.jsonl')
    features=lines(WORK/'feat-smoke.jsonl')+lines(WORK/'feat-out.jsonl')
    root=TASK/read(REC/'freeze.json')['source']/'quality'
    labels={r['sample_id']:r for shard in ('shard-00','shard-01') for r in read(root/shard/'labels.json')}
    result=[]
    for r,p,v in zip(rows,pixels,features,strict=True):
        k=r['sample_id']
        assert k==p['sample_id']==v['sample_id']
        actors=signals(r,p,v,labels[k])
        grade,reason=screen(r,actors)
        result.append(dict(r,signals=actors,script=grade,reason=reason))
    return result


if __name__=='__main__':
    rows=build()
    print(Counter(x['reason'] for x in rows))
    print(Counter(x['script'] for x in rows))
    save(WORK/'screen.jsonl',rows)
