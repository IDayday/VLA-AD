"""Run and validate an individually archived numeric calibration experiment on development data."""
from pathlib import Path
import subprocess
import sys
from checkpoint import TASK, read, save
from round2_pair import compare
from watch_visual import until

def main(path):
    spec=read(path);name=spec['version'];parent=spec['parent'];fit=spec['fit']
    roots=TASK/'records';fd=roots/fit;live=fit+'-live.json'
    until('training '+fit,[TASK/'work'/spec['result_directory']/'ACCEPTED.json'],list(fd.glob('edge85*.json')),live)
    subprocess.run([sys.executable,'-B',TASK/'code/archive_numeric_fit.py',path],check=True)
    results={}
    for stage in ('dev2048','confirm3072'):
        subprocess.run([sys.executable,'-B',TASK/'code/submit_round2.py',name,stage],check=True)
        cohort=[roots/w/stage for w in (parent,name,'v008-original-residual')]
        until(stage,[d/f'v{v}.json' for d in cohort for v in (1,2)],[f for d in cohort for f in d.glob('edge85*.json')],live)
        paired=compare(name,stage,parent)
        anchor=compare(name,stage,'v008-original-residual','VS_V008.json')
        results[stage]=dict(parent=paired,anchor=anchor)
        if min(v['delta'] for v in paired.values())<=0:break
    ok=len(results)==2 and all(v['delta']>0 for group in results.values() for v in group['parent'].values())
    save(roots/name/'selection.json',dict(status='development_improved' if ok else 'held',parent=parent,
         result=results,scope='training-side only; outside round two; full-test deployment requires a new frozen selection'))
if __name__=='__main__':main(Path(sys.argv[1]))
