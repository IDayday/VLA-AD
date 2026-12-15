from base import *
import statistics
s=WORK/'smoke'
status=read(s/'rank-00.json')
assert status['phase']=='complete' and status['n']==4 and status['failed']==0
assert all(read(REC/'replay64.json')['compare'].values())
rows=read(DATA/'smoke.json')
outputs=[read(s/(r['token']+'.json')) for r in rows]
for r,d in zip(rows,outputs):
    assert r['token']==d['token'] and d['coc']['chain_of_causation'].strip()
    assert d['conditioning']['future_trajectory_steps']==40 and d['conditioning']['history_trajectory_steps']==16
    assert d['seed']==seed(r['token'])+d['generation_attempts']-1
    assert not d['conditioning']['future_camera_frames_consumed']
    assert d['camera_ids']==[0,1,2,3,5,6]
    assert len(d['camera_paths_by_frame'])==4 and all(len(x)==6 for x in d['camera_paths_by_frame'])
    if r['group']=='A':assert d['camera_paths_by_frame']==read(DATA/'a64.json')[r['token']]['camera_paths_by_frame']
    else:assert all('/'+r['token']+'/' in p for f in d['camera_paths_by_frame'] for p in f)
code=[ROOT/'code'/f for f in ['base.py','label4.py','entry.sh','pool_run.py']]
code+=[B/'code'/f for f in ['annotate.py','annotate_prefetch.py','prepare.py','environment.sh']]
S=B/'work/alpamayo2/src/alpamayo2_super'
code+=[S/f for f in ['text_tasks.py','action_space/unicycle_accel_curvature.py','models/utils.py']]
M=Path('/mnt/LLM_weight/alpamayo2')
code+=[M/'config.json',M/'model.safetensors.index.json']
meta=read(B/'work/official-navtrain-autolabel/scope.json')['model']['sha256']
files={str(p):sha(p.read_bytes()) for p in code}
assert all(files[k]==v for k,v in meta.items())
result=dict(status='PASS',original_replayed=True,seconds=[d['seconds'] for d in outputs],n=4,peak_gib=status['peak_gib'],files=files)
dump(REC/'smoke.json',result)
print({k:v for k,v in result.items() if k!='files'})
