"""Run matched image-induced control probes and equal-budget controls on held-out TRAIN sessions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

base='runtime/direction_probe-full'
runner=['bash','src/direction_probe_run.sh']

def cmd(stage,values):
    with (Path('logs')/('direction-full-'+stage+'.log')).open('w') as s:subprocess.run([*runner,*values],check=True,stdout=s,stderr=subprocess.STDOUT)

def score(p):
    cmd(p,['score','--input',base,'--output',base+'-'+p,'--protocol',p,'--workers','32'])

if __name__=='__main__':
    cmd('actions',['prepare','--config','config/direction-probe.json','--output',base,'--device','cpu','--threads','1'])
    with ThreadPoolExecutor(2) as ex:list(ex.map(score,['v1','v2']))
    cmd('summary',['summarize','--input',base,'--v1',base+'-v1','--v2',base+'-v2','--output','records/direction_probe-full'])
