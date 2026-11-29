"""Strict source-to-future asset audit for passing near-lead preflight candidates."""
import json
from pathlib import Path
import torch
from audit_rollout_asset_support import audit
from mine_front_actor_source_windows import PARTS
ROOT=Path(__file__).resolve().parents[1]
def main():
    base=ROOT/'operations/navhard_baseline_selection_20261125'
    pre=json.loads((base/'WORLDENGINE_NEAR_LEAD_EXPANDED_PREFLIGHT.json').read_text());assert pre['test_data_used'] is False
    chosen=[r for r in pre['records'] if not r['reasons']]
    ids={r['scene_id'] for r in chosen};rows={}
    for part in PARTS:
        for row in json.loads((ROOT/'data/worldengine/scenarios'/f'asset_local_part{part}_all/index.json').read_text()):
            if row['scene_id'] in ids:assert row['scene_id'] not in rows;rows[row['scene_id']]=row
    assert set(rows)==ids and rows
    torch.set_num_threads(1);out=[]
    for scene_id in sorted(ids):out.append(audit(rows[scene_id]))
    result={'status':'completed','test_data_used':False,'optimizer_updates':0,'candidate_windows':chosen,
            'records':out,'scope':'Conservative 20-frame original source and reconstructed asset coverage only; no synthetic rollout, pixel/occlusion or safety approval; raw sensor availability restricted to earlier four-history check.'}
    dest=base/'WORLDENGINE_NEAR_LEAD_EXPANDED_TIMELINE.json'
    with dest.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps([{'scene_id':r['scene_id'],'status':r['status'],'problem_kinds':sorted({x['kind'] for x in r.get('problems',[])})} for r in out]))
if __name__=='__main__':main()
