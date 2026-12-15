"""Combine matched job receipts; does not rerun a simulation."""
import json,sys,datetime,statistics,hashlib
from pathlib import Path
T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T/'ops'))
from stats import read
from pool import P
def compare(first,second):
    def with_jpeg(x):return x['renderer']+x['jpeg']
    result=dict(reference_s=first['seconds'],new_s=second['seconds'],
                speedup=first['seconds']/second['seconds'],before_drive=first['drive'],after_drive=second['drive'],
                before_tail=first['seconds']-first['drive'],after_tail=second['seconds']-second['drive'],
                before_render=with_jpeg(first),after_render=with_jpeg(second),
                before_driver=first['driver'],after_driver=second['driver'],
                before_busy=first['util'],after_busy=second['util'],
                before_mib=first['peak_mib'],after_mib=second['peak_mib'])
    return {k:round(v,5) for k,v in result.items()}
job=sys.argv[1]
old=read(T/'checks/acceptance.json')
oldnode=old['mine_fast']
new=read(T/f'tuning/checks/runs-{job}-mine-00-lanes4.json')
node=new['device_proof']
first=next(q for q in read(T/'checks/jobs.json') if q['name']=='mine16-02')
start=read(P/f'claims/{job}/STARTED.json')['time']
result=read(P/f'results/{job}.json')
assert result['status']=='COMPLETE' and new['status']=='PASS'
nowall=(datetime.datetime.fromisoformat(result['time'])-datetime.datetime.fromisoformat(start)).total_seconds()
dsw=[]
for tag in ('01-lanes4','02-lanes8'):
    x=read(T/f'tuning/checks/tuning-runs-combined-{tag}.json')
    assert x['status']=='PASS'
    prev=next(r for r in old['dsw'][1:] if r['lanes']==x['stats']['lanes'])
    dsw.append(dict(lanes=prev['lanes'],**compare(prev,x['stats'])))
assert all(node[k]==oldnode[k] for k in ('lanes','replicas','cards','loads','episodes','plans','retained','scored','jpg','base_jpg','cpu'))
episodes=[read(p) for p in (T/node['name']).glob('*/accepted.json')]
actions=[t for r in episodes for t in r['score_times']]
assert len(actions)==1024
ends=[r['score_ready']+r['aggregation_s'] for r in episodes]
stats=dict(score_median=statistics.median(actions),score_p95=statistics.quantiles(actions,n=20)[-1],aggregation_median=statistics.median(r['aggregation_s'] for r in episodes),
           last_aggregate=max(ends),after_score_s=node['seconds']-max(ends))
value=dict(status='PASS',job=job,priority=read(P/f'tasks/{job}.json')['priority'],node=result['node'],wall={'before':first['seconds'],'after':nowall},launch={'before':oldnode['model_init_s'],'after':node['model_init_s']},
           matched=new['differences'],dsw=dsw,dlc=compare(oldnode,node),tail=stats,new=node)
print(json.dumps({k:v for k,v in value.items() if k!='new'},ensure_ascii=False,indent=1))
(T/f'tuning/checks/{job}.json').write_text(json.dumps(value,indent=1)+'\n')
