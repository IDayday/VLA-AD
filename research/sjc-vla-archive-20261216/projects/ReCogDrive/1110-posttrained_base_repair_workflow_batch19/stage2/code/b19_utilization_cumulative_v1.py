"""Read-only cumulative occupied-card-time average for the six authorized nodes.

No email, no quota-wide enumeration, no node/queue mutation. Query at30-minute
intervals and preserve the minute-sampled metric and missing-data bounds.
"""
from b19_common import *
import math,concurrent.futures,argparse
sys.path.insert(0,'/mnt/workspace/dlc-gpu-report')
from gpu_report.client import Client
from gpu_report.collect import sanitize_job,fetch_metric,prepare
from gpu_report.model import integrate,utilization,timestamp

def once():
    ids=[x['node'].removesuffix('-master-0') for x in read(ROOT/'resources/NODE_AUTHORIZATION_V1.json')['nodes']]
    assert len(ids)==len(set(ids))==6
    end=math.floor((time.time()-180)/60)*60;begin=end-1800
    out=ROOT/'analysis/gpu_utilization_cumulative'/datetime.datetime.fromtimestamp(end,datetime.timezone.utc).strftime('%Y%m%dT%H%MZ')
    out.mkdir(parents=True,exist_ok=False);(out/'metrics').mkdir()
    client=Client('cn-wulanchabu');jobs=[];rows=[]
    for ident in ids:
        d=client.request('pai-dlc','GetJob',job_id=ident);job=sanitize_job(d.get('Job',d));assert job['JobId']==ident
        jobs.append(job)
    begin=min(timestamp(x['GmtCreateTime']) for x in jobs)
    quotas={x['ResourceId'] for x in jobs};assert len(quotas)==1
    items,unresolved=prepare(jobs,next(iter(quotas)),begin,end)
    assert {x['job']['JobId'] for x in items}==set(ids),(len(items),unresolved)
    for item in items:
        assert item['gpu_count']==16
        points=fetch_metric(client,item,out,'cn-wulanchabu');total=integrate(item['segments'],16,points)
        # integrate returns totals and a missing-state breakdown.
        t=total[0] if isinstance(total,tuple) else total
        rows.append(dict(job=item['job']['JobId'],totals=dict(t),utilization=utilization(t),minute_points=len(points)))
    keys=rows[0]['totals'];combined={k:sum(x['totals'][k] for x in rows) for k in keys}
    summary=dict(status='PASS_OWN_SIX_NODE_CUMULATIVE_OCCUPIED_CARD_TIME_AVERAGES',start=begin,end=end,rows=rows,
        totals=combined,utilization=utilization(combined),metric='JOB_GPU_ACCELERATOR_DUTTY_UTIL',period_seconds=60,
        allocation_not_used_as_utilization=True,query_scope_only_authorized_six_jobs=True,time=stamp(),average_window='each job actual occupied GPU lifecycle through end, queue excluded; six jobs weighted by occupied GPU-seconds',target_mean_percent=80,minimum_acceptable_mean_percent=75,not_an_instantaneous_floor=True,nonresearch_fill_if_any_included_in_platform_duty_not_useful_scientific_work=True)
    save(out/'SUMMARY.json',summary);save(ROOT/'resources/utilization_watch/CUMULATIVE_LATEST.json',summary,replace=True)
    print(json.dumps(dict(kind='B19_OWN_CUMULATIVE_GPU_AVERAGE',summary=str(out/'SUMMARY.json'),result=summary['utilization'])),flush=True)


if __name__=='__main__':once()
