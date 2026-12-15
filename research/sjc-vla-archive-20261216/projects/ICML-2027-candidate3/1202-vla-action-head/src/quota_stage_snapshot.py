"""Preserve the exact research state and post-threshold DLC submissions at the user-requested stopping event."""
import argparse
from collections import Counter
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
from progress import POOL,NODE,read
from pack_labels import atomic_json
from residual_panel import ROOT,sha


def main(jobs):
    quota=read(ROOT/'evidence/quota-monitor/state.json')
    if quota['state']!='wind_down':raise ValueError('Only a verified stopping event creates a stage-delivery snapshot')
    if not jobs:raise ValueError('Identify the scientific experiments actually submitted at wind-down')
    now=datetime.now(timezone.utc)
    day=datetime.fromisoformat(quota['detail']['reported_at_utc']).strftime('%Y%m%dT%H%M%SZ')
    dest=ROOT/'delivery'/('quota-'+day);dest.mkdir(parents=True,exist_ok=False)
    copies={'全指标验收.json':ROOT/'results/benchmark-scoreboard/all-benchmarks.json',
            'NAVSIM逐策略.csv':ROOT/'results/benchmark-scoreboard/navsim.csv','额度触发.json':ROOT/'evidence/quota-monitor/state.json',
            '论文及附录.pdf':ROOT/'paper/replanning/build/main.pdf','新增DLC实验.json':ROOT/'evidence/quota-winddown-jobs.json','模型权重清单.json':ROOT/'deploy/spatial-policy.json','论文自查.json':ROOT/'paper/replanning/build/selfcheck.json'}
    for name,path in copies.items():
        shutil.copyfile(path,dest/name)
        if sha(dest/name)!=sha(path):raise ValueError('Snapshot content mismatch')
    receipts={}
    for p in (ROOT/'evidence').glob('*-submission.json'):
        d=read(p);name=d.get('id')
        if not name or name in receipts:continue
        if name in jobs and not d.get('required_paths'):raise ValueError('Extension has no bound-node requirement')
        status=POOL/'results'/(name+'.json')
        if status.exists():
            result=read(status);state=result['status'];where=result.get('node',None)
        else:
            claim=POOL/'claims'/name/'STARTED.json';state='RUNNING' if claim.exists() else 'QUEUED'
            where=read(claim).get('node') if claim.exists() else None
        receipts[name]={'task':name,'state':state,'node':where or '', 'gpus':d.get('resources',{}).get('gpus'),
                        'after':d.get('after',[]),'submitted':d.get('submitted',''),'source':str(p.relative_to(ROOT))}
    if not set(jobs)<=set(receipts):raise ValueError('A reported new DLC experiment lacks its submission')
    with (dest/'DLC队列.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['job','status','node','gpus','submitted','dependencies','receipt'])
        for k,d in sorted(receipts.items()):w.writerow([k,d['state'],d['node'],d['gpus'],d['submitted'],' '.join(d['after']),d['source']])
    audit=read(ROOT/'paper/replanning/build/selfcheck.json')
    if audit['pdf']!=sha(dest/'论文及附录.pdf'):raise ValueError('Submitted PDF is stale')
    reviews={}
    for f in (ROOT/'reviews/ledger').glob('*.json'):
        d=read(f);reviews[f.name]={k:d[k] for k in ('pdf','status','rating','first_read','stage') if k in d}
    current=read(POOL/'nodes'/NODE/'LIVE.json')
    report=ROOT.parent/'doc/work-output/1202-vla-action-head/index.html'
    record={'status':'STAGE_DELIVERY','utc':now.isoformat(),'scope':'quota-triggered interim delivery',
            'official_quota_event':quota,'pdf_sha256':audit['pdf'],'official_report':str(report),'report_sha256':sha(report),
            'node':NODE,'running_when_saved':[j['id'] for j in current.get('tasks',[])],
            'post_trigger_scientific_jobs':{k:receipts[k] for k in jobs},
            'registered_job_states':dict(Counter(item['state'] for item in receipts.values())),
            'private_simulated_reviews':reviews,'files':{k:sha(dest/k) for k in copies}}
    atomic_json(dest/'交付清单.json',record)
    print(str(dest),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',action='append',required=True);main(p.parse_args().job)
