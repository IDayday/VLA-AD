import subprocess
import sys
from checkpoint import TASK,save
from round2_pair import compare
from watch_visual import until
NAME='v014-wide-large';PARENT='v009-original-large'
def main():
    rd=TASK/'records';data={}
    for stage in ('dev2048','confirm3072'):
        subprocess.run([sys.executable,'-B',TASK/'code/submit_wide.py',stage],check=True)
        dirs=[rd/v/stage for v in (NAME,PARENT,'v008-original-residual')]
        jobs=[f for d in dirs+[rd/'wide-source'/stage] for f in d.glob('edge85*.json')]
        until(stage,[d/f'v{i}.json' for d in dirs for i in (1,2)],jobs,'v014-live.json')
        paired=compare(NAME,stage,PARENT);compare(NAME,stage,'v008-original-residual','VS_V008.json');data[stage]=paired
        if min(v['delta'] for v in paired.values())<=0:break
    good=len(data)==2 and all(v['delta']>0 for group in data.values() for v in group.values())
    save(rd/NAME/'selection.json',dict(status='development_improved' if good else 'held',results=data))
if __name__=='__main__':main()
