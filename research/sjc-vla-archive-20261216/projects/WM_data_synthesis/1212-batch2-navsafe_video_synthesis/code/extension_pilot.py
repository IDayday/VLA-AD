"""One DSW-only local rendering and package test using a new V-6 scene."""
import argparse
from pathlib import Path
import json
from hashlib import sha256
from geometry import save_json
from batch_edits import episodes,freeze,sha
from extension_windows import ROOT

out=ROOT/'pilot'
out.mkdir(parents=True,exist_ok=True)
def choose():
    folder=ROOT/'road'
    for case in json.loads((folder/'geometry/V-6/V-6.json').read_text()):
        if (case['actors'][0]['ref']!='car_2' or case['city_training_visibility']['CAM_F0']<4
            or case['proposed_render_views']!=['CAM_F0'] or case['speed']<4.5):continue
        receipt=folder/'native/pdm'/(case['sample_id']+'.json')
        if not receipt.is_file(): continue
        proof=json.loads(receipt.read_text())
        if proof['status']!='PASS':continue
        assert proof['case_sha256']==sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()
        i=next(i for i,row in enumerate(case['candidates']) if row['name']==proof['selected'])
        winner=case['candidates'][i]
        case.update(selected=dict(winner,native_metrics=proof['metrics'][winner['name']]),poses_local=case['candidate_poses'][i])
        save_json(out/'selection.json',[{k:v for k,v in case.items() if k not in ('candidates','candidate_poses')}])
        print(case['sample_id'],flush=True)
        return
    raise ValueError('No suitable pilot')

def manifest():
    combined=out/'stage/combined'
    path=combined/'camera-edits.jsonl'
    records=[json.loads(line) for line in path.open()]
    assert len(records)==1
    row=records[0]
    obj,=row['objects']
    ref=next(r for r in json.loads(Path('inputs/extension-assets/commons.json').read_text()) if r['id']=='commons_19')
    obj.update(reference_path=ref['path'],reference_sha256=ref['sha256'],
               caption=obj['caption'].replace('orange pickup truck','red compact crossover SUV with a closed rear hatch'),variant=ref['id'])
    assert 'red compact crossover' in obj['caption']
    path.write_text(json.dumps(row)+'\n')
    jobs=out/'episodes.jsonl'
    freeze(jobs,list(episodes(combined)))
    save_json(out/'plan.json',dict(status='DSW_PILOT',steps=18,seed=1212,submitted=False,
              preflight=str(combined),source_sha256=sha(combined/'scenes-for-training.json'),episodes=1,cameras=1,
              nodes=[dict(manifest=str(jobs),run=str(out/'run'),sha256=sha(jobs))]))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['choose','manifest'])
    args=parser.parse_args()
    (choose if args.action=='choose' else manifest)()
