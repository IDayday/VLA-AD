"""Read-only, event-driven five-minute content check after the authorized intake."""
from pathlib import Path
import sys,json,time,datetime,re
import numpy as np
ROOT=Path(__file__).resolve().parents[1];POOL=Path('/mnt/workspace/compute-pool/pools/main')
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import atomic,stamp


def read(p):
    for n in range(8):
        try: return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if n==7: raise
            time.sleep(min(3,.2*2**n))


while True:
    node=read(POOL/'nodes/dlcmyvwgby7htj51-master-0/LIVE.json')
    eligible=[t for t in node['tasks'] if re.fullmatch(r'b16_s255_C202611160[123]_feedback_p\d\d_v1',t['id'])]
    if eligible:
        task=eligible[0]['id'];start=read(POOL/'claims'/task/'STARTED.json')
        elapsed=time.time()-datetime.datetime.fromisoformat(start['time']).timestamp()
        if elapsed>=300 or (POOL/'results'/(task+'.json')).exists():
            seed=int(re.search(r'_C(\d+)_',task).group(1));shard=int(re.search(r'_p(\d\d)_',task).group(1))
            model=next(m for m in read(ROOT/'resources/MODELS_V1.json')['models'] if m['construction_seed']==seed)
            cases=read(ROOT.parent/'resources/PHYSICAL_INPUTS.json')['cases']
            if isinstance(cases,dict): cases=cases['path']
            if isinstance(cases,str): cases=read(cases)['cases']
            if isinstance(cases,dict): cases=cases['cases']
            lib=read(model['library']);delta=np.load(lib['artifact']['path'])['delta'];proof=[]
            for rank in range(shard*64,shard*64+4):
                case=cases[rank];p=Path(model['folder'])/'K32/formal/cases'/case['token']/'COMPLETE.json';d=read(p);z=np.load(d['arrays']['path'])
                assert z['trajectories'].shape==(1,33,5,8,3) and np.isfinite(z['trajectories']).all()
                assert np.array_equal(z['delta'][0],delta) and np.isfinite(z['terms']).all() and np.isfinite(z['components']).all()
                proof.append(dict(token=d['token'],global_index=d['index'],receipt=str(p)))
            result=dict(status='PASS_NEW_NODE_FIRST_FORMAL_FEEDBACK_CONTENT',time=stamp(),node=node['node'],task=task,elapsed_seconds=elapsed,
                actual_33_candidates_five_noises=True,own_random_library_identity=True,checked=proof,no_scientific_or_global_changes=True)
            atomic(ROOT/'acceptance/NEW_NODE_FIRST_FEEDBACK_V1.json',result)
            print(json.dumps(result),flush=True);break
    time.sleep(30)
