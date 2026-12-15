import subprocess
import sys
from checkpoint import TASK,read,save
from watch_visual import until
from round2_pair import compare
N='v016-visual-axles';P='v010-original-visual';BASE='v009-original-large'
def main():
    rd=TASK/'records'
    until('visual axle fit',[TASK/'work/f008-fit/ACCEPTED.json',rd/P/'smoke.json'],list((rd/'f008-visual-axles').glob('edge85*.json')),'f008-live.json')
    for script in ('extra_front_fit.py','index.py','audit_archives.py'):subprocess.run([sys.executable,'-B',TASK/'code'/script],check=True)
    data={}
    for stage in ('dev2048','confirm3072'):
        for v in (N,P):subprocess.run([sys.executable,'-B',TASK/'code/submit_visual.py',v,stage],check=True)
        dirs=[rd/v/stage for v in (BASE,P,N,'v008-original-residual')]
        until(stage,[d/f'v{i}.json' for d in dirs for i in (1,2)],[f for d in dirs for f in d.glob('edge85*.json')],'f008-live.json')
        parent=compare(N,stage,P);base=compare(N,stage,BASE,'VS_V009.json');compare(N,stage,'v008-original-residual','VS_V008.json')
        data[stage]=dict(front=parent,base=base)
        if min(q['delta'] for q in base.values())<=0:break
    good=len(data)==2 and all(q['delta']>0 for group in data.values() for q in group['base'].values())
    save(rd/N/'selection.json',dict(status='development_improved' if good else 'held',evidence=data))
if __name__=='__main__':main()
