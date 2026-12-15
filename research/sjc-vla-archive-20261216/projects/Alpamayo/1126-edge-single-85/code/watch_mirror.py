"""Validate the training-only reflection branch against its independent parent point by point."""
import subprocess
import sys
from checkpoint import TASK,read,save
from watch_visual import until
from round2_pair import compare
N='v011-original-mirror'
P='v009-original-large'
r=TASK/'records'
fit=r/'f004-mirror'
until('mirror fit',[TASK/'work/f004-fit/ACCEPTED.json'],list(fit.glob('edge85*.json')),'f004-live.json')
subprocess.run([sys.executable,'-B',TASK/'code/mirror_archive.py'],check=True)
for stage in ('dev2048','confirm3072'):
    subprocess.run([sys.executable,'-B',TASK/'code/submit_round2.py',N,stage],check=True)
    ds=[r/w/stage for w in (P,N,'v008-original-residual')]
    until('mirror '+stage,[d/f'v{i}.json' for d in ds for i in (1,2)],[f for d in ds for f in d.glob('edge85*.json')],'f004-live.json')
    rows=compare(N,stage,P)
    compare(N,stage,'v008-original-residual','VS_V008.json')
    if min(i['delta'] for i in rows.values())<=0:
        save(r/N/'selection.json',dict(status='held',stage=stage,reason='No improvement over v009 in both protocols.',paired=rows));break
else:
    good=all(q['delta']>=1.5 for stage in ('dev2048','confirm3072') for q in read(r/N/stage/'VS_V008.json')['results'].values())
    save(r/N/'selection.json',dict(status='eligible' if good else 'held',rule='Improvement over parent in each cohort and >=1.5 versus v008 everywhere.'))
