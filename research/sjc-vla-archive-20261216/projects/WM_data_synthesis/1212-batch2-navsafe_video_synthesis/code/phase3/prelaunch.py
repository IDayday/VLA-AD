"""Consolidate offline checks, including negative smoke and per-template holdout."""
from common import *
from handoff import verify_qa
from select3 import quality
from collections import defaultdict
from draws import epoch
import numpy as np

def require(value,detail):
    if not value:raise ValueError(detail)

def main():
    release=ROOT/'release'
    final=ROOT/read(release/'preparation.json')['render_folder']
    proof=read(REC/'offline.json')
    for path,expected in proof['digest'].items():require(digest(TASK/path)==expected,path)
    scenes=list(lines(final/'edits.jsonl'))
    selected={r['sample_id'] for r in scenes}
    require(len(selected)==proof['world_model_pending']==len(scenes),'edited scenes')
    require(not any(quality(r) for r in scenes),'quality')
    checks=[ROOT/'render-inputs/visibility.json',ROOT/'formal/visibility.json']
    total=sum(read(p)['checked'] for p in checks)
    require(total==len(scenes) and all(not read(p)['failures'] for p in checks),'visibility')
    save_json(final/'visibility-merged.json',dict(checked=total,failures=[],parts=list(map(str,checks))))
    bad=read(REC/'dsw.json')
    key=bad['sample_id']
    require(bad['status']=='REJECTED_CONTENT' and key not in selected,'incorrect category example reused')
    try:verify_qa(ROOT/'demo',{key})
    except ValueError as err:
        if not str(err).startswith('Visual review required for '):raise
    else:raise ValueError('Wrong-class example escaped review')
    trial=read(ROOT/'semantic-trial/results.json')
    require(len(trial['items'])==7,'missing prior trial')
    checked=read(REC/'mixed-decoder.json')
    require(checked['manifest_sha256']==digest(ROOT/'combined-check/index/manifest.json'),'mixed sample changed')
    require(set(checked['sample_ids'])&selected=={r['id'] for r in read(ROOT/'existing-smoke/paired.json')},'verified edits differ')
    edge_path=ROOT/'existing-smoke/edge.json'
    edge=read(edge_path)
    require(edge['status']=='PASS' and edge['checkpoint']==read(RANK)['checkpoint'] and
        {r['sample_id'] for r in edge['examples']}==set(checked['sample_ids'])&selected,'unmatched gradient audit')
    for example in edge['examples']:
        require(np.isfinite(example['loss']) and len(example['gradient_norms'])>=3 and
            all(np.isfinite(v) and v>0 for v in example['gradient_norms'].values()),'nonfinite training probe')
    retry=read(REC/'dsw-retry.json')
    require(retry['status']=='TARGETS_VISIBLE_IN_REVIEW' and retry['sample_id']==key,'paired visual check')
    verify_qa(ROOT/'workzone',{key})
    require(read(ROOT/'workzone/semantic.json')['counts']=={'NO_ALERT':1},'inconsistent positive check')
    require(all(digest(REC/name)==item['comparison']['sha256'] for item,name in
        [(bad,'works-comparison.mp4'),(retry,'works-retry.mp4')]),'comparison video changed')
    audit=read(REC/'label-audit.json')
    count=audit['overall']
    require(count['n']==proof['jointly_eligible'] and count['edits']==len(scenes),'inconsistent totals')
    require(sum(b['n'] for b in audit['category'].values())==count['n'],'category totals')
    profiles=list(lines(release/'sampling-pool.jsonl'))
    require(len(profiles)==count['n'] and len({s['sample_id'] for s in profiles})==len(profiles),'profiles')
    for k in range(3):
        actual=read(release/f'sampler-{k}.json')
        require(actual['indices']==epoch(profiles,20261121,k),'non-reproducible draws')
    smoke=read(final/'smoke/plan.json')
    keys={r['sample_id'] for node in smoke['nodes'] for r in lines(node['manifest'])}
    require(len(keys)==16 and len(keys-selected)==0 and not smoke['submitted'],'smoke coverage')
    flags=defaultdict(list)
    for r in scenes:
        refs={a['ref'] for a in r['actors']}
        if refs=={'barrier','cone'}:tag='barrier_and_cone'
        elif refs=={'barrier','cone','worker'}:tag='worker_and_roadworks'
        elif refs&{'barrier','cone'}:tag='other_roadworks'
        else:continue
        flags[tag].append(r['sample_id'])
    for label,items in flags.items():items.sort()
    require(keys.intersection(flags['barrier_and_cone']),'Missing paired prop test in first 16')
    save_json(final/'review-priority.json',dict(reason='Test object identity before batch generation. A held-out trial drew a car in place of a barrier.',
              priority_groups=flags,smoke_intersection=sorted(keys.intersection(s for x in flags.values() for s in x))))
    stats=dict(status='OFFLINE_CHECKED_AWAITING_DLC_PERMISSION',prepared=len(scenes),real_index=proof['real_index'],
        tested_decoder=checked['examples'],before_render_qa=True,full_render_authorized=False,
        negative_test=dict(rejected_by_code=True,wrong_class=key),
        known_examples=trial['counts'],priority_counts={k:len(v) for k,v in flags.items()},
        weight_checks='3 simulated epochs',total_cameras=proof['edited_cameras'],optimizer_updates=0,
        backward_passes=len(edge['examples']),frozen_tensor_count=edge['frozen_parameter_tensors'],
        paired_trial=retry['status'],effective_render_folder=str(final),
        held_out=read(release/'overlap.json')['tune_overlap'],smoke_in_regular=16,
        reviewed_files={str(p.relative_to(TASK)):digest(p) for p in [REC/'offline.json',REC/'label-audit.json',REC/'categories.csv',
             REC/'trajectories.html',final/'visibility-merged.json',final/'review-priority.json',release/'draw-coverage.json',
             edge_path,REC/'dsw.json',REC/'dsw-retry.json',final/'inputs-ready.json']})
    save_json(REC/'prelaunch.json',stats)
    print('PRELAUNCH',stats['priority_counts'],stats['tested_decoder'],stats['negative_test'])
if __name__=='__main__':main()
