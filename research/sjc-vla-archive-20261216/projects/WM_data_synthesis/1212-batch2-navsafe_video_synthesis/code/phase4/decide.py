"""Combine independent signals. An abstention never becomes a training approval."""
from collections import Counter
from cohort import WORK, REC, AUDIT, read, lines, save, digest
from screen import CROSS, MOTION

BASE={'NO_ALERT':'RETAIN','HOLD':'ISOLATE','REVIEW':'CHECK'}
CLASS={'vehicle':'vehicle','bicycle':'cyclist','animal':'dog','human':'pedestrian','debris':'obstacle',
       'robot':'robot','construction':'construction','sign':'sign'}
VERDICTS=['RETAIN','CHECK','ISOLATE']


def normalize(text):
    text=text.strip().lower().strip('.')
    if text in ('front','toward','towards','facing camera','cyclist facing camera','toward the camera'):
        return 'front'
    if text in ('back','rear','away','facing away','cyclist facing away'):
        return 'rear'
    return 'unclear'


def decide(row,answer,super_view):
    if row['script']!='CHECK':
        return row['script'],row['reason']
    if not answer:
        return 'CHECK','no_second_read'
    cat=row['category']
    first=row['signals'][0]
    flags={flag for a in row['signals'] for flag in a['flags']}
    expected={CLASS[a['new_expected']] for a in row['signals']}
    obj=answer['object']
    view=answer['view']
    if obj not in expected:
        if row['stratum']=='HOLD_other' and flags & {'disagreement','weak_edit','sparse'}:
            return 'ISOLATE','two_class_conflicts'
        return 'CHECK','object_conflict'
    if cat=='R-2':
        if view=='front' and (super_view=='front' or first['front']>.45):
            return 'ISOLATE','rider_front'
        if view!='rear' or super_view!='rear' or first['front']>.45:
            return 'CHECK','rider_direction'
    if cat in CROSS | {'C-7'}:
        pose=first['pose']
        if (pose,view) in {('front','rear'),('rear','front')} and 'orientation' in flags:
            return 'ISOLATE','vehicle_reversed'
        if pose!=view or 'orientation' in flags:
            return 'CHECK','vehicle_direction'
    if flags & {'sparse','weak_edit','low_base_change','unstable','views','orientation','mismatch'}:
        return 'CHECK','visual_risk'
    if cat in {'V-8','C-8'}:
        return 'CHECK','symbol_or_reverse'
    if row['stratum']=='HOLD_other':
        return 'CHECK','unresolved_strong_alert'
    if cat in MOTION:
        if first['margin']<.3 or first['min_temporal']<.6 or first['changed']<.3:
            return 'CHECK','weak_motion_evidence'
        if len(row['actors'])>1 and any(a['margin']<.8 for a in row['signals'][1:]):
            return 'CHECK','secondary_actor'
        return 'RETAIN','motion_supported'
    if cat=='I-2':
        if obj=='construction' and all(a['margin']>=1 and a['min_temporal']>.63 for a in row['signals']):
            return 'RETAIN','workzone_supported'
        return 'CHECK','workzone_uncertain'
    if len(row['actors'])==1 and first['margin']>-.5 and first['min_temporal']>=.60:
        return 'RETAIN','class_supported'
    return 'CHECK','inconclusive'


def matrix(items,field):
    out={v:Counter() for v in VERDICTS}
    for r in items:
        out[r['manual']][r[field]]+=1
    return out


def track_refinement(r, tracks, original, grade, why):
    # Displacement cannot tell which end of a cyclist or vehicle is visible.
    actors=tracks['actors']
    pairs=[a['pairs'] for a in actors]
    if grade=='RETAIN' and any(len(seq)>=2 and all(
            p['in_target']<.4 or p['error']>.25 for p in seq) for seq in pairs):
        return 'CHECK','poor_tracking'
    if grade!='CHECK' or r['status']!='NO_ALERT' or len(actors)!=1:
        return grade,why
    good=[p for p in pairs[0] if p['in_target']>=.65 and p['error']<=.12]
    if len({p['frame'] for p in good})<2:
        return grade,why
    s=r['signals'][0]
    if r['category']=='V-8':
        hits={v['frame'] for v in tracks['signs'] if min(v['score'])>.5}
        if len(hits)>=2 and s['margin']>1 and s['min_temporal']>.55:
            return 'RETAIN','matched_sign'
        return grade,why
    if why!='no_second_read' or r['category'] in MOTION or set(s['flags'])-{'disagreement'}:
        return grade,why
    lead=original['actors'][0]
    # Use positive evidence at multiple times. A stable change alone can be an occluder.
    if (lead['expected']==lead['top'] and lead['top_frames']>=3 and lead['expected_gain']>1
            and s['margin']> -1.6 and s['min_temporal']>=.68 and s['changed']>=.35 and s['bottom']>=.25):
        return 'RETAIN','tracked_original'
    return grade,why


def load_verified(name):
    path=WORK/(name+'.jsonl')
    assert digest(path)==read(REC/(name+'.json'))['sha256']
    return lines(path)


def compile_decisions():
    screened=load_verified('screen')
    tracking=load_verified('tracks')
    source=WORK.parent.parent/read(REC/'freeze.json')['source']/'quality'
    original={r['sample_id']:r for shard in ('shard-00','shard-01')
              for r in read(source/shard/'semantic.json')['items']}
    qwen=load_verified('focus-smoke')+load_verified('focus-out')
    riders=load_verified('super-out')
    pilot=load_verified('vl-smoke')
    super_views={r['sample_id']:normalize(r['answer']) for r in riders}
    predictions={r['sample_id']:r['description'] for r in qwen}
    lookup={r['sample_id']:r for r in screened}
    assert len(lookup)==4066 and len(predictions)==len(qwen)
    assert set(super_views)=={r['sample_id'] for r in screened if r['category']=='R-2' and r['script']=='CHECK'}
    assert set(predictions)=={r['sample_id'] for r in screened[:96]} | {
        r['sample_id'] for r in screened if r['script']=='CHECK' and (r['reason']=='motion' or r['status']!='NO_ALERT')}
    reference={r['sample_id']:r['verdict'] for path in [AUDIT/'observations.json',REC/'blind.json'] for r in read(path)}
    directional={r['sample_id']:r['direction'] for r in read(AUDIT/'rider-observations.json')}
    assert not reference.keys() & directional.keys()
    manual={'calibration':[],'blind':[]}
    report=[]
    for r,track in zip(screened,tracking,strict=True):
        sid=r['sample_id']
        assert sid==track['sample_id']
        pose=super_views.get(sid)
        vl=predictions.get(sid)
        # The smoke-only comparison rows are assessed under the same routing policy as all other rows.
        use= r['script']=='CHECK' and (r['reason']=='motion' or r['status']!='NO_ALERT')
        provisional,why=decide(r,vl if use else None,pose)
        auto,why=track_refinement(r,track,original[sid],provisional,why)
        opinion=reference.get(sid)
        final=auto
        if opinion=='ISOLATE' or directional.get(sid)=='FRONT':
            final='ISOLATE'
        elif opinion=='CHECK' and auto=='RETAIN':
            final='CHECK'
        elif directional.get(sid)=='UNCLEAR' and auto=='RETAIN':
            final='CHECK'
        row=dict(sample_id=sid,category=r['category'],shard=r['shard'],split=r['split'],
                 old=r['status'],baseline=BASE[r['status']],stratum=r['stratum'],
                 script=r['script'],stage1_reason=r['reason'],qwen=vl,used_qwen=use,
                 super_view=pose,provisional=provisional,automatic=auto,reason=why,manual=opinion,
                 manual_pose=directional.get(sid),final=final)
        if opinion:
            manual[r['split']].append(row)
        report.append(row)
    assert [len(manual[k]) for k in ('calibration','blind')]==[56,16]
    output=REC/'review.jsonl'
    save(output,report)
    by_category={}
    for cat in sorted({r['category'] for r in report}):
        by_category[cat]=Counter(r['final'] for r in report if r['category']==cat)
    for name in VERDICTS:
        save(REC/(name.lower()+'.json'),[r['sample_id'] for r in report if r['final']==name])
    prior={v['sample_id']:v['description'] for v in pilot}
    rider_stats={}
    for method,fn in [('CLIP',lambda k:'front' if lookup[k]['signals'][0]['front']>.45 else 'rear'),
                      ('Qwen-wide',lambda k:prior[k]['view']),('Qwen-focus',lambda k:predictions[k]['view']),
                      ('Super',lambda k:super_views[k])]:
        rider_stats[method]={d:Counter(fn(k) for k,v in directional.items() if v==d) for d in ['FRONT','BACK','UNCLEAR']}
    single=[r for r in manual['calibration'] if len(lookup[r['sample_id']]['actors'])==1]
    agreement={}
    for method,fn in [('original',lambda k:CLASS.get(lookup[k]['actors'][0]['top'])),
                      ('multiscale',lambda k:CLASS.get(lookup[k]['signals'][0]['new_top'])),
                      ('Qwen-wide',lambda k:prior[k]['object']),('Qwen-focus',lambda k:predictions[k]['object'])]:
        agreement[method]={v:sum(fn(r['sample_id'])==CLASS[lookup[r['sample_id']]['signals'][0]['new_expected']]
                                    for r in single if r['manual']==v) for v in VERDICTS}
    agreement['n']=Counter(r['manual'] for r in single)
    summary=dict(n=len(report),sha256=digest(output),stages={key:Counter(r[key] for r in report)
         for key in ('old','script','automatic','final','reason')},qwen=len(qwen),qwen_errors=sum(x is None for x in predictions.values()),
         defects=Counter(v['defect'] for v in predictions.values() if v),super=len(riders),
         super_votes=Counter(super_views.values()),rider_comparison=rider_stats,class_agreement=agreement,
         category=by_category,old_to_new={key:Counter(r['final'] for r in report if r['old']==key) for key in BASE},
         holdout={key:{f:matrix(items,f) for f in ['baseline','script','automatic']} for key,items in manual.items()})
    save(REC/'summary.json',summary)
    print(summary['stages'],summary['holdout'])


if __name__=='__main__':
    compile_decisions()
