"""Couple each verified 16-card wide-camera shard to official scoring on exactly its own plans."""
from pathlib import Path
import shutil
import sys
from checkpoint import TASK,read,save,digest,checked,verify
from final_round2 import submit
SEEDS=[20261121,20261122,20261123]
def main(stage):
    assert stage in ('dev2048','confirm3072')
    name='v014-wide-large';verify(name);p=checked(name)
    r=TASK/'records'/name/stage;inputs=r/'inputs';inputs.mkdir(parents=True,exist_ok=True)
    src=TASK/'records/round2-cohorts'/stage;catalog=read(src/'MANIFEST.json')
    for f in [*catalog['parts'],'MANIFEST.json']:
        if not (inputs/f).exists():shutil.copyfile(src/f,inputs/f);(inputs/f).chmod(0o444)
        assert digest(inputs/f)==digest(src/f)
    sample=TASK/'code/wide_sample.py';score=TASK/'code/score_wide.py';array=[];env={'EDGE85_POLICY':name}
    rawroot=TASK/'records/wide-source'/stage;rawroot.mkdir(parents=True,exist_ok=True)
    for i in range(len(catalog['parts'])):
        part=f'part-{i:02}';f=src/(part+'.json');jid=f'edge85-raw-wide-{stage}-p{i:02}'
        submit(jid,'edge85-wide',rawroot,[sample,stage,str(i)],[sample,f,src/'MANIFEST.json',checked('v000-wide')/'CHECKPOINT.json',TASK/'code/checkpoint.py'],
               16,112,512,12,statuses=[TASK/'records/v000-wide/smoke.json'])
        sid=f'edge85-wide-{name}-{stage}-p{i:02}';array.append(sid)
        submit(sid,'edge85-wide',r,[score,'score',stage,str(i)],[score,inputs/'MANIFEST.json',p/'CHECKPOINT.json',TASK/'code/checkpoint.py'],
               0,16,48,4,env,[TASK/'records'/name/'smoke.json',TASK/'work/wide-source'/stage/part/'ACCEPTED.json'],[jid])
    for v in (1,2):
        submit(f'edge85-wide-{name}-{stage}-a{v}','edge85-wide',r,[score,'aggregate',stage,'--version',str(v)],
               [score,p/'CHECKPOINT.json',inputs/'MANIFEST.json',TASK/'code/checkpoint.py'],0,8,48,4,env,after=array)
if __name__=='__main__':main(sys.argv[1])
