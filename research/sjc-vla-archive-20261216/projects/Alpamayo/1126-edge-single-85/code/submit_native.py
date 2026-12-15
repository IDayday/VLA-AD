from pathlib import Path
import sys
from checkpoint import TASK,read,checked,verify,digest
from final_round2 import submit
from native_cohorts import REC,NAMES

def main(name,stage):
    assert name in NAMES and stage in ('native384','nativefull')
    verify(name);p=checked(name);assert read(p/'policy/config.json')['planner_contract']=='stock-edge-input-only-v1'
    if stage=='nativefull' and name!=NAMES[0]:assert read(REC/'FREEZE.json')['winner']==name
    dest=TASK/'records'/name/stage;dest.mkdir(exist_ok=True);m=REC/'cohorts'/stage
    metadata=read(m/'MANIFEST.json');driver=TASK/'code/native_benchmark.py';sampleids=[]
    sources=[driver,TASK/'code/native_cohorts.py',TASK/'code/checkpoint.py',p/'CHECKPOINT.json',m/'MANIFEST.json',REC/'SELECTION.json']
    prefix=f'edge85-stock-{name}-{stage}';priority=8 if stage=='native384' else 10
    for i in range(len(metadata['parts'])):
        k=f'{i:02}';jid=f'{prefix}-i{k}';sid=f'{prefix}-s{k}';sampleids.append(sid)
        files=[*sources,m/f'loc-{k}.json',m/f'part-{k}.json']
        submit(jid,'edge85-stock',dest,[driver,'infer',name,stage,str(i)],files,16,112,512,priority,statuses=[TASK/'records'/name/'smoke.json'])
        submit(sid,'edge85-stock',dest,[driver,'score',name,stage,str(i)],files,0,16,48,4,after=[jid])
    reduce=[]
    for v in (1,2):
        j=f'{prefix}-a{v}';reduce.append(j)
        submit(j,'edge85-stock',dest,[driver,'aggregate',name,stage,str(v)],sources,0,8,48,4,after=sampleids)
    submit(prefix+'-check','edge85-stock',dest,[driver,'accept',name,stage],sources,0,2,4,4,after=reduce)
if __name__=='__main__':main(*sys.argv[1:])
