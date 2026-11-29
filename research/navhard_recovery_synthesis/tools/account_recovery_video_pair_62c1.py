import json
from datetime import datetime
from pathlib import Path

root=Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
run=root/'operations/recovery_video_pair_62c1_20261126'
ledger_path=root/'operations/GPU_LEDGER.json'
ledger=json.loads(ledger_path.read_text())
name='recovery_video_pair_62c1_20261126'
assert not any(x['run']==name for x in ledger['runs'])
started=json.loads((run/'manifest.json').read_text())['started_at']
status=json.loads((run/'status/recovery_video_pair.json').read_text())
assert status['state']=='done' and status['returncode']==0
ended=status['ended_at'];seconds=(datetime.fromisoformat(ended)-datetime.fromisoformat(started)).total_seconds()
assert 0 < seconds < 615
ledger['runs'].append({'run':name,'host':'zhangt-tsinghua-worker-4-worker-0','gpu':0,'gpu_count':1,
 'started':started,'ended':ended,'charged_gpu_seconds':seconds,'samples':52,'summary':str(run/'renders/summary.json'),
 'stage':'exploratory visualization, not training'})
ledger['charged_gpu_hours']=sum(x['charged_gpu_seconds']*x.get('gpu_count',1) for x in ledger['runs'])/3600
ledger['remaining_pilot_gpu_hours']=ledger['pilot_limit_gpu_hours']-ledger['charged_gpu_hours']
ledger_path.write_text(json.dumps(ledger,indent=2)+'\n')
print(json.dumps({'charged_seconds':seconds,'pilot_gpu_hours':ledger['charged_gpu_hours']}))
