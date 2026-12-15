"""Run the expanded-view head and apply the same training-side paired evaluation."""
import subprocess
import sys
from checkpoint import TASK,read,save
from round2_pair import compare
from watch_visual import until
N='v015-three-views';PARENT='v010-original-visual';BASE='v009-original-large'
def main():
    rd=TASK/'records';src=rd/'f007-three-views'
    until('three-camera training',[TASK/'work/f007-fit/ACCEPTED.json',TASK/'work/f007-sides/development-projected/ACCEPTED.json',rd/PARENT/'smoke.json'],
        list(src.glob('edge85*.json')),'f007-live.json')
    for script in ('archive_side.py','index.py','audit_archives.py'):
        subprocess.run([sys.executable,'-B',TASK/'code'/script],check=True)
    results={}
    for stage in ('dev2048','confirm3072'):
        subprocess.run([sys.executable,'-B',TASK/'code/submit_side.py',N,stage],check=True)
        # The front-only branch can be held after dev2048. Its confirmation is still needed for the three-view ablation.
        subprocess.run([sys.executable,'-B',TASK/'code/submit_visual.py',PARENT,stage],check=True)
        folders=[rd/v/stage for v in (N,PARENT,BASE,'v008-original-residual')]
        until(stage,[d/f'v{i}.json' for d in folders for i in (1,2)],[f for d in folders for f in d.glob('edge85*.json')],'f007-live.json')
        paired=compare(N,stage,PARENT);vs_base=compare(N,stage,BASE,'VS_V009.json');compare(N,stage,'v008-original-residual','VS_V008.json')
        results[stage]=dict(front=paired,numeric_base=vs_base)
        if min(v['delta'] for v in vs_base.values())<=0:break
    ready=len(results)==2 and all(v['delta']>0 for g in results.values() for v in g['numeric_base'].values())
    save(rd/N/'selection.json',dict(status='development_improved' if ready else 'held',evidence=results))
if __name__=='__main__':main()
