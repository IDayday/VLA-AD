"""Check coverage against the two real decoder indices and independently replay split counts."""
from collections import Counter
import csv
from pathlib import Path
from statistics import mean

from cohort import WORK, REC, AUDIT, TASK, read, lines, digest, save
from decide import load_verified


def verify():
    freeze=read(REC/'freeze.json')
    assert digest(AUDIT/'summary.json')==freeze['audit_sha256']
    assert digest(WORK/'cohort.jsonl')==freeze['sha256']
    root=TASK/freeze['source']/'quality'
    source=lines(AUDIT/'population.jsonl')
    assert digest(AUDIT/'population.jsonl')==read(AUDIT/'summary.json')['sha256']['population.jsonl']
    excluded={r['sample_id'] for r in source if r['rejected']}
    assert set(freeze['excluded'])==excluded and len(excluded)==8
    by_id={}
    for shard in ('shard-00','shard-01'):
        loader=read(root/shard/'loader.json')
        train=read(root/shard/'train/index/TRAIN.json')
        assert loader['status']=='PASS' and [r[1] for r in train]==loader['ids']
        assert not set(loader['ids'])&by_id.keys()
        by_id.update(dict.fromkeys(loader['ids'],shard))
    assert len(by_id)==4066 and len(set(by_id)|excluded)==len(source)==4074
    audit=read(REC/'summary.json')
    assert digest(REC/'review.jsonl')==audit['sha256']
    reviewed=lines(REC/'review.jsonl')
    screened=load_verified('screen')
    tracks=load_verified('tracks')
    stats=load_verified('pixels')
    assert len(set(x['sample_id'] for x in reviewed))==len(reviewed)==len(by_id)
    decisions={r['sample_id']:r for r in reviewed}
    sets={name:read(REC/(name.lower()+'.json')) for name in ('RETAIN','CHECK','ISOLATE')}
    for name,ids in sets.items():
        assert len(ids)==len(set(ids))
        assert set(ids)=={k for k,v in decisions.items() if v['final']==name}
    assert sum(map(len,sets.values()))==len(by_id)
    assert set().union(*sets.values())==set(by_id)
    blind={x['session'] for x in screened if x['split']=='blind'}
    known={x['session'] for x in screened if x['split'] in ('calibration','direction')}
    assert len(blind)==16 and not blind & known
    assert set(freeze['blind_order'])=={r['sample_id'] for r in read(REC/'blind.json')}
    assert not any(r['final']=='RETAIN' and (r['manual'] in ('CHECK','ISOLATE')
                or r['manual_pose'] in ('UNCLEAR','FRONT')) for r in reviewed)
    for d,s,t,p in zip(reviewed,screened,tracks,stats,strict=True):
        sid=d['sample_id']
        assert sid==s['sample_id']==t['sample_id']==p['sample_id']
        assert d['shard']==by_id[sid]
        assert [v['track'] for v in t['actors']]==[a['track'] for a in s['signals']]
    for metric in ('baseline','script','automatic'):
        for split in ('calibration','blind'):
            for actual in ('RETAIN','CHECK','ISOLATE'):
                checks=Counter(d[metric] for d in reviewed if d['split']==split and d['manual']==actual)
                assert checks==audit['holdout'][split][metric][actual]
    qwen=load_verified('focus-smoke')+load_verified('focus-out')
    super_rows=load_verified('super-out')
    assert len(qwen)==len({r['sample_id'] for r in qwen})==audit['qwen']
    assert len(super_rows)==len({r['sample_id'] for r in super_rows})==audit['super']
    assert {r['sample_id'] for r in super_rows}<={r['sample_id'] for r in qwen}
    agreements={}
    for name,run in [('focus-dsw','focus-smoke'),('qwen-dsw2','vl-smoke'),('vision-dsw','feat-smoke')]:
        jobs={r['sample_id']:r for r in load_verified(run)}
        def fields(r):
            return [a['top'] for a in r['actors']] if 'actors' in r else r['description']
        matches=[fields(read(f))==fields(jobs[f.stem]) for f in (WORK/name).glob('*.json')]
        assert matches and all(matches)
        agreements[name]=len(matches)
    table=REC/'disposition.csv'
    with table.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['样本ID','分片','类别','采集日志','原筛查','脚本','Qwen类别','Qwen朝向','Super朝向',
                         '融合判断','自动原因','目视判断','方向专项','最终分组','装配排除原因'])
        for r in source:
            sid=r['sample_id']
            d=decisions.get(sid,{})
            q=d.get('qwen') if d.get('used_qwen') else None
            writer.writerow([sid,r['shard'],r['category'],r['source_log'],r['status'],d.get('script'),
                (q or {}).get('object'),(q or {}).get('view'),d.get('super_view'),d.get('automatic'),d.get('reason'),
                d.get('manual'),d.get('manual_pose'),d.get('final','ASSEMBLY_REJECT'),r['rejected']])
    with table.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(set(r['样本ID'] for r in rows))==4074
    assert Counter(r['最终分组'] for r in rows)==dict(audit['stages']['final'],ASSEMBLY_REJECT=8)
    receipt=dict(status='COVERAGE_VERIFIED',decisions=len(reviewed),assembly_rejected=len(excluded),split_log_overlap=0,
        used_qwen=sum(r['used_qwen'] for r in reviewed),supplementary_only=len(qwen)-sum(r['used_qwen'] for r in reviewed),
        temporal_pairs=sum(len(a['pairs']) for t in tracks for a in t['actors']),
        checked_cameras=sum(len(p['cameras']) for p in stats),agreements=agreements,
        inference_mean_seconds=dict(qwen=mean(r['seconds'] for r in qwen),super=mean(r['seconds'] for r in super_rows)),
        sha256={f:digest(REC/f) for f in ('disposition.csv','summary.json','review.jsonl','check.json','isolate.json','retain.json')})
    save(REC/'verified.json',receipt)
    print(receipt['status'],receipt['agreements'],receipt['inference_mean_seconds'])


if __name__=='__main__':
    verify()
