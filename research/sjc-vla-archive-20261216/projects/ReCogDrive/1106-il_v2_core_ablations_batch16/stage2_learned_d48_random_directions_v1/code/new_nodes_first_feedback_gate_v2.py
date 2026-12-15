"""Read-only per-node first five-minute real-feedback checks for approved intake."""
from pathlib import Path
import argparse,json,datetime,time,re,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];POOL=Path('/mnt/workspace/compute-pool/pools/main')
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import atomic,stamp
ALLOWED={'dlc116atxnd38aew','dlc15m4c2309jj0m','dlc1840oi3immu3h','dlc1ehrcazodele4','dlc1h9na4r4joe5k'}


def read(p):
    for n in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if n==7:raise
            time.sleep(min(3,.2*2**n))


def main(jobs):
    assert set(jobs)<=ALLOWED
    pending=set(jobs);models=read(ROOT/'resources/MODELS_V1.json')['models'];cases=None
    while pending:
        for job in sorted(pending):
            target=ROOT/'acceptance/node_intake'/job/'FIRST_FORMAL_FEEDBACK_V2.json'
            if target.exists():pending.remove(job);continue
            p=POOL/'nodes'/(job+'-master-0')/'LIVE.json'
            if not p.exists():continue
            node=read(p);assert node['instance_id']==job
            eligible=[t for t in node['tasks'] if re.fullmatch(r'b16_s255_C202611160[123]_feedback_p\d\d_v1',t['id'])]
            if not eligible:continue
            task=eligible[0]['id'];start=read(POOL/'claims'/task/'STARTED.json');assert start['owner']['instance_id']==job
            elapsed=time.time()-datetime.datetime.fromisoformat(start['time']).timestamp()
            if elapsed<300:continue
            seed=int(re.search(r'_C(\d+)_',task).group(1));shard=int(re.search(r'_p(\d\d)_',task).group(1));m=next(m for m in models if m['construction_seed']==seed)
            if cases is None:cases=read(read(ROOT.parent/'resources/PHYSICAL_INPUTS.json')['cases']['path'])['cases']
            lib=read(m['library']);delta=np.load(lib['artifact']['path'])['delta'];proof=[]
            for rank in range(shard*64,shard*64+4):
                case=cases[rank];p=Path(m['folder'])/'K32/formal/cases'/case['token']/'COMPLETE.json';d=read(p);z=np.load(d['arrays']['path'])
                assert d['index']==case['global_index'] and z['trajectories'].shape==(1,33,5,8,3)
                assert np.array_equal(z['delta'][0],delta) and np.isfinite(z['trajectories']).all() and np.isfinite(z['terms']).all() and np.isfinite(z['components']).all()
                proof.append(dict(global_index=d['index'],token=d['token'],receipt=str(p)))
            result=dict(status='PASS_AUTHORIZED_NODE_FIRST_FORMAL_FEEDBACK_CONTENT',time=stamp(),job=job,task=task,elapsed_seconds=elapsed,actual_16_devices_64_workers=64==start['allocation']['devices'].__len__()*4,actual_33_candidates_five_noises=True,own_library_identity=True,checked=proof)
            atomic(target,result);pending.remove(job);print(json.dumps(result),flush=True)
        if pending:time.sleep(30)
    print('ALL_NEW_NODE_FIRST_FEEDBACK_CHECKS_PASSED',sorted(jobs),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('jobs',nargs='+');main(parser.parse_args().jobs)
