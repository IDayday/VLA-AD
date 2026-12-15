"""Five-minute formal-output content review for each newly requested space."""
from pathlib import Path
import datetime,json,time,itertools
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
NEW=ROOT/'stage2_new_controls_v1'
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def read(p):
    for attempt in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if attempt==7:raise
            time.sleep(min(3,.2*2**attempt))

def main():
    graph=read(NEW/'resources/S213_TASK_GRAPH_V1.json')
    meta=read(read(ROOT/'resources/PHYSICAL_INPUTS.json')['cases']['path'])
    receipts=[]
    while len(receipts)<3:
        for m in graph['models']:
            out=ROOT/'resources/progress_reviews'/f'S213_{m["slug"]}_FORMAL_FEEDBACK_V1.json'
            if out.exists():
                if str(out) not in receipts:receipts.append(str(out))
                continue
            starts=[]
            for i in range(16):
                p=POOL/'claims'/f'b16_s213_{m["slug"]}_feedback_p{i:02d}_v1/STARTED.json'
                if p.exists():starts.append(read(p)['time'])
            if not starts:continue
            elapsed=time.time()-min(datetime.datetime.fromisoformat(x).timestamp() for x in starts)
            if elapsed<300:continue
            lib=read(m['library']['path']);unit=np.load(lib['artifact']['path'])['delta']
            base=ROOT/'feedback/NEW'/lib['variant']/'K32/formal/cases'
            paths=list(itertools.islice(base.glob('*/COMPLETE.json'),3))
            if len(paths)<3:
                assert elapsed<900,('No three committed outputs after fifteen minutes',m['slug'])
                continue
            checks=[]
            for p in paths:
                d=read(p);case=meta['cases'][d['index']]
                assert d['token']==case['token'] and d['library']==m['library']
                assert d['K']==32 and d['doses']==[1.]
                with np.load(d['arrays']['path']) as z:
                    assert np.array_equal(z['delta'][0],unit)
                    assert z['trajectories'].shape==(1,33,5,8,3)
                    assert z['states'].dtype==np.float64
                    assert all(np.isfinite(z[k]).all() for k in z.files)
                    assert abs(z['conditional_own'][0,0]-case['base_own']).max()<1e-8
                    assert z['components'].min()>=-1e-8 and z['components'].max()<=1+1e-8
                checks.append(dict(index=d['index'],token=d['token'],physical_delta_exact=True,
                    actual_G_all33_candidates_and_five_noises=True,Base_scores_exact=True,
                    simulation_states_float64=True))
            result=dict(status='PASS_S213_EARLY_FORMAL_FEEDBACK_CONTENT',
                time=datetime.datetime.now(datetime.timezone.utc).isoformat(),dimension=m['dimension'],
                library=m['library'],elapsed_since_first_formal_start=elapsed,checks=checks,
                not_full_population_acceptance=True)
            with out.open('x') as f:json.dump(result,f,indent=2)
            receipts.append(str(out));print(json.dumps(dict(event='S213_FORMAL_CONTENT_REVIEW',**result)),flush=True)
        if len(receipts)<3:time.sleep(60)
    out=NEW/'resources/S213_EARLY_FEEDBACK_SEMANTICS_V1.json'
    with out.open('x') as f:json.dump(dict(status='PASS_S213_ALL_THREE_EARLY_FEEDBACK_CONTENT_REVIEWS',reviews=receipts),f,indent=2)

if __name__=='__main__':main()
