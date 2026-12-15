"""Foreground file-based wait for true16 engineering progress, no task changes."""
from cpt_common_v1 import *

def main():
    pool=Path('/mnt/workspace/compute-pool/pools/main')
    ident='b16_cpt_eval_parallel_true16_v1';previous=None
    while True:
        gate=ROOT/'engineering/evaluation_parallel_true16_v1/COMPLETE.json'
        start=pool/'claims'/ident/'STARTED.json';end=pool/'results'/(ident+'.json')
        phases=[]
        for exp in ['S248','S249']:
            for pp in [2,3,4]:
                folder=ROOT/'engineering/evaluation'/f'parallel_true16_{exp}_p{pp}_v1'/exp/'U00001341/TUNE/generation'
                complete=folder/'COMPLETE.json'
                if complete.exists():
                    d=read(complete);phases.append(dict(experiment=exp,processes=pp,scenes=d['scenes'],world=d['world'],status='COMPLETE'))
                elif folder.exists():
                    cases=list((folder/'cases').glob('*/COMPLETE.json'))
                    phases.append(dict(experiment=exp,processes=pp,status='RUNNING',case_block=len(cases)//128))
        state=dict(started=start.exists(),phases=phases,gate=gate.exists())
        if end.exists() and read(end)['status']!='COMPLETE':
            print('CPT_PARALLEL_TRUE16_ATTENTION',str(end),flush=True);return
        if state!=previous:
            print(json.dumps(dict(event='CPT_PARALLEL_TRUE16_STAGE',time=stamp(),**state)),flush=True);previous=state
        if gate.exists():
            assert read(gate)['status']=='PASS_CPT_TRUE16_EVALUATION_CONCURRENCY_AND_STRICT_PARITY'
            print('CPT_PARALLEL_TRUE16_READY_TO_ADOPT_VALIDATED_VERSION',str(gate),flush=True);return
        time.sleep(30)

if __name__=='__main__':main()
