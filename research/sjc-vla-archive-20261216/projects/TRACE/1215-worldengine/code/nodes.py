from pathlib import Path
import json,time,datetime
from catalog import ROOT,write
approved={'dlc1cnpg5nenooj4','dlc1kgae4r1bi2iq','dlc1tbxednwlxv82','dlch51tsb9i3j45f','dlcvy04jvbvkwf4k','dlcw7ybd7pcjmbu1'}
base=ROOT.parents[1]/'compute-pool/pools/main'
def live():
    for f in (base/'nodes').glob('*/LIVE.json'):
        if time.time()-f.stat().st_mtime>150:continue
        d=json.loads(f.read_text());h=json.loads((f.parent/'HELLO.json').read_text()); b=json.loads((base/'bindings'/(f.parent.name+'.json')).read_text())
        assert h['instance_id']==b['instance_id']==d['instance_id'] and h['fingerprint']==b['fingerprint'] and h['session']==d['session']
        assert f.parent.name==d['node']==b['node']==h['node']
        if b['status']!='BOUND':continue
        if b['expires_at'] and datetime.datetime.fromisoformat(b['expires_at']).timestamp()<time.time():continue
        yield dict(node=d['node'],job=d['instance_id'],session=h['session'],fingerprint=h['fingerprint'],status=d['status'],time=d['time'],expires=b['expires_at'],tasks=[t['id'] for t in d['tasks']],cpus=h['cpu_count']-b['reserve_cpus']-sum(len(t['allocation']['cpu_ids']) for t in d['tasks']),mem=h['memory_gb']-b['reserve_memory_gb']-sum(t['allocation']['memory_gb'] for t in d['tasks']),mode=h['labels'].get('mode'))
if __name__=='__main__':
    items=list(live())
    for d in items:print(d['node'],d['status'],d['tasks'],d['cpus'],d['mem'],d['mode'])
    assert {r['job'] for r in items}<=approved and len(items)>0
    write(ROOT/'receipts/current-nodes.json',items)
