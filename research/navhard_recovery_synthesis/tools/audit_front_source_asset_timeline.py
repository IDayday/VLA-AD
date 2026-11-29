"""Apply existing strict 20-frame source/asset audit to pre-screened sources."""
import json
from pathlib import Path

import torch
from audit_rollout_asset_support import audit

ROOT=Path(__file__).resolve().parents[1]


def main():
    base=ROOT/'operations/navhard_baseline_selection_20261125';triage=json.loads((base/'WORLDENGINE_FRONT_SOURCE_TRIAGE.json').read_text());pre=json.loads((base/'WORLDENGINE_FRONT_SOURCE_PREFLIGHT.json').read_text());assert not triage['test_data_used'] and not pre['test_data_used'];valid={x['scene_id'] for x in pre['records'] if not x['pre_screen_reasons']};assert valid
    allrows={}
    for part in triage['parts']:
        for row in json.loads((ROOT/'data/worldengine/scenarios'/f'asset_local_part{part}_all/index.json').read_text()):
            if row['scene_id'] in valid:
                assert row['scene_id'] not in allrows;allrows[row['scene_id']]=row
    assert set(allrows)==valid;torch.set_num_threads(1);out=[]
    for sid in sorted(valid):
        result=audit(allrows[sid]);out.append(result);print(json.dumps(dict(scene_id=sid,status=result['status'],problem_kinds=sorted({p['kind'] for p in result.get('problems',[])}))),flush=True)
    report=dict(status='completed_strict_timeline_audit',test_data_used=False,optimizer_updates=0,scope='Existing strict 20-frame source/asset availability audit only; no rendering, model, motion response or teacher qualification. Full-horizon rejections are retained; current-history-only review may be separately considered with exact per-frame evidence.',records=out)
    dest=base/'WORLDENGINE_FRONT_STRICT_ASSET_TIMELINE.json';assert not dest.exists();dest.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(total=len(out),strict_passed=sum(x['status']=='temporal_known_actor_screen_passed' for x in out))))


if __name__=='__main__':main()
