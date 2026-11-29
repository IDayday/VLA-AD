"""Check whether poisoning post-decision world states alters history renders."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

R=Path(__file__).resolve().parents[1]
orig=R/'operations/hugsim_front_leader_observed_6s_render_20261125/results/summary.json'
poison=R/'operations/hugsim_future_poison_20261125/results/summary.json'
spec=R/'operations/hugsim_future_poison_20261125/POISON_SPEC.json'
world=R/'operations/hugsim_front_leader_observed_6s_smooth_v3_20261125/results/summary.json'
bad=R/'operations/hugsim_future_poison_20261125/poisoned_world.json'
output=R/'operations/hugsim_future_poison_20261125/CAUSAL_RENDER_AUDIT.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=json.loads(orig.read_text());b=json.loads(poison.read_text());s=json.loads(spec.read_text())
    assert a['status']=='passed_component_render' and b['status']=='passed_component_render'
    assert s['original_sha256']==sha(world) and s['poisoned_sha256']==sha(bad)
    real=json.loads(world.read_text());altered=json.loads(bad.read_text())
    for branch in ('steady','braking'):
        assert real['states'][branch][:21]==altered['states'][branch][:21]
        assert all(real['states'][branch][i]['ego']!=altered['states'][branch][i]['ego'] for i in range(21,61))
    idx={(x['branch'],x['step'],x['camera']):x for x in a['records']}
    assert len(b['records'])==40
    results=[]
    for item in b['records']:
        key=(item['branch'],item['step'],item['camera']);assert key in idx and item['step']<=20
        other=idx[key]
        with Image.open(item['rgb_path']) as im:x=np.asarray(im.convert('RGB'))
        with Image.open(other['rgb_path']) as im:y=np.asarray(im.convert('RGB'))
        with np.load(item['sensor_path']) as q,np.load(other['sensor_path']) as r:
            depth_equal=bool(np.array_equal(q['rendered_depth'],r['rendered_depth']))
            semantic_equal=bool(np.array_equal(q['rendered_semantic_argmax'],r['rendered_semantic_argmax']))
        results.append({'branch':key[0],'step':key[1],'camera':key[2],
                        'rgb_equal':bool(np.array_equal(x,y)),'depth_equal':depth_equal,'semantic_equal':semantic_equal})
    assert len({(x['branch'],x['step'],x['camera']) for x in results})==40
    passed=all(x['rgb_equal'] and x['depth_equal'] and x['semantic_equal'] for x in results)
    report={'status':'passed' if passed else 'failed','history_frames_checked':len(results),'records':results,
      'test_data_used':False,'training_accepted':False,'poison_spec':str(spec),
      'scope':'future state arrays only; static 3D scene was reconstructed offline and is unchanged; does not verify downstream model, hidden labels, or real-world causality'}
    with output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='records'}))
    if not passed:raise SystemExit(1)

if __name__=='__main__':main()
